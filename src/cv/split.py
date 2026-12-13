"""Zero-leakage connected-component CV splitter and realistic Golden Val builder.

Hardened per EGM audit:
- Single-pass `canonicalize_smiles_pair` (2x faster on 275k structures, guards empty InChIKey "").
- Shared-namespace `UnionFind` over `(orig_ik14, metric_ik14)` closing 2-hop tautomer chains (P1-2).
- Unified `NP_LIBS` definition shared across split, evaluation, and training (P1-10).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from tqdm import tqdm

from src.cv.canonicalize import canonicalize_smiles_pair

NP_LIBS = frozenset(
    {"enveda-np-examples", "riken", "gnps", "massbank", "mona", "spectraverse", "msdial", "masaryk"}
)
NP_GOLDEN_SAMPLE_LIBS = frozenset({"riken", "gnps", "massbank", "mona"})
TEST_ADDUCTS_CANON = frozenset(
    {
        "[M+H]+",
        "[M+NH4]+",
        "[M+H-H2O]+",
        "[M-H2O+H]+",
        "[M+H-2H2O]+",
        "[M-2H2O+H]+",
        "[M+Na]+",
        "[M+K]+",
        "[M-H]-",
        "[M-H2O-H]-",
        "[M+FA-H]-",
        "[M+CH2O2-H]-",
        "[M+Cl]-",
    }
)


class UnionFind:
    """Disjoint-set union in a shared InChIKey14 namespace to close multi-hop tautomer chains."""

    def __init__(self) -> None:
        self.parent: Dict[str, str] = {}

    def find(self, x: str) -> str:
        if x not in self.parent:
            self.parent[x] = x
            return x
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def compute_connected_component_splits(
    unique_df: pd.DataFrame,
    n_folds: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Assign zero-leakage component group_id and stratified fold IDs to unique structures."""
    df = unique_df.copy()

    metric_iks: List[str] = []
    canon_smiles: List[str] = []
    for smi, orig_ik in tqdm(
        zip(df["normalized_smiles"], df["orig_inchikey14"]),
        total=len(df),
        desc="Canonicalizing unique structures (RDKit 2026.03.3)",
    ):
        mik, csmi = canonicalize_smiles_pair(smi)
        metric_iks.append(mik if mik else orig_ik)
        canon_smiles.append(csmi if csmi else smi)

    df["metric_ik14"] = metric_iks
    df["canonical_smiles"] = canon_smiles
    df["ik14_changed"] = df["orig_inchikey14"] != df["metric_ik14"]

    # Shared namespace union-find closes arbitrary 2-hop chains (A -> B, B -> C)
    uf = UnionFind()
    for orig_ik, mik in zip(df["orig_inchikey14"], df["metric_ik14"]):
        uf.union(orig_ik, mik)

    roots = [uf.find(mik) for mik in df["metric_ik14"]]
    root_to_gid = {r: i for i, r in enumerate(sorted(set(roots)))}
    df["group_id"] = [root_to_gid[r] for r in roots]

    comp_stats = (
        df.groupby("group_id", as_index=False)
        .agg(
            n_spectra=("n_spectra", "sum"),
            has_enveda_np=("has_enveda_np", "max"),
            has_np_lib=("has_np_lib", "max"),
        )
        .sort_values("group_id")
        .reset_index(drop=True)
    )

    rng = np.random.default_rng(seed)
    comp_folds = np.full(len(comp_stats), -1, dtype=np.int32)
    strata = (
        comp_stats["has_enveda_np"].astype(int) * 2
        + (~comp_stats["has_enveda_np"] & comp_stats["has_np_lib"]).astype(int)
    )
    for s_val in sorted(strata.unique()):
        idx = np.where(strata.to_numpy() == s_val)[0]
        rng.shuffle(idx)
        for rank_i, pos in enumerate(idx):
            comp_folds[pos] = rank_i % n_folds

    gid_to_fold = dict(zip(comp_stats["group_id"], comp_folds))
    df["fold"] = df["group_id"].map(gid_to_fold).astype(np.int32)
    return df


def select_golden_val(
    split_df: pd.DataFrame,
    target_np_sample: int = 1500,
    mass_min: float = 155.0,
    mass_max: float = 1165.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Mark realistic natural-product Golden Val components (~250 enveda-np + ~1,500 NP libs)."""
    df = split_df.copy()
    rng = np.random.default_rng(seed)

    enveda_np_gids = set(df.loc[df["has_enveda_np"], "group_id"].unique())
    np_eligible = df[
        (~df["group_id"].isin(enveda_np_gids))
        & df["has_np_lib"]
        & df["has_test_adduct"]
        & (df["exact_mass"] >= mass_min)
        & (df["exact_mass"] <= mass_max)
    ]
    np_comp = np_eligible.groupby("group_id", as_index=False).agg(
        exact_mass=("exact_mass", "median"),
        n_spectra=("n_spectra", "sum"),
    )

    log_dist = np.abs(np.log(np.clip(np_comp["exact_mass"].to_numpy(), 100.0, 1500.0)) - np.log(348.0))
    weights = np.exp(-0.5 * (log_dist / 0.65) ** 2)
    weights /= weights.sum()

    n_pick = min(target_np_sample, len(np_comp))
    picked_gids = set(rng.choice(np_comp["group_id"].to_numpy(), size=n_pick, replace=False, p=weights).tolist())

    golden_gids = enveda_np_gids | picked_gids
    df["is_golden_val"] = df["group_id"].isin(golden_gids)
    df["is_enveda_np_val"] = df["group_id"].isin(enveda_np_gids)

    sorted_golden = sorted(golden_gids)
    rng2 = np.random.default_rng(seed + 101)
    perm = rng2.permutation(len(sorted_golden))
    gid_to_sim = {}
    for rank_i, pos in enumerate(perm):
        g = sorted_golden[pos]
        frac = rank_i / max(len(sorted_golden), 1)
        if frac < 0.35:
            gid_to_sim[g] = "class1_sim"
        elif frac < 0.80:
            gid_to_sim[g] = "class2_sim"
        else:
            gid_to_sim[g] = "class3_sim"

    df["golden_sim_class"] = df["group_id"].map(gid_to_sim).fillna("train_only")
    return df


def aggregate_splits_by_metric_ik14(splits_df: pd.DataFrame) -> pd.DataFrame:
    """Losslessly aggregate `cv_splits.parquet` to 1 row per `metric_ik14` (fixes EGM P0-3)."""
    def _merge_libs(series: pd.Series) -> str:
        s: set[str] = set()
        for val in series.dropna():
            for item in str(val).split(","):
                if item:
                    s.add(item)
        return ",".join(sorted(s))

    agg_df = (
        splits_df.groupby("metric_ik14", as_index=False)
        .agg(
            canonical_smiles=("canonical_smiles", "first"),
            molecular_formula=("molecular_formula", "first"),
            exact_mass=("exact_mass", "median"),
            n_spectra=("n_spectra", "sum"),
            libs=("libs", _merge_libs),
            has_enveda_np=("has_enveda_np", "max"),
            has_np_lib=("has_np_lib", "max"),
            has_test_adduct=("has_test_adduct", "max"),
            group_id=("group_id", "first"),
            fold=("fold", "first"),
            is_golden_val=("is_golden_val", "max"),
            is_enveda_np_val=("is_enveda_np_val", "max"),
            golden_sim_class=("golden_sim_class", "first"),
        )
    )
    agg_df["n_libs"] = agg_df["libs"].apply(lambda s: len([x for x in s.split(",") if x]))
    return agg_df


def build_splits_from_train_parquet(
    train_parquet: Path,
    out_parquet: Path,
    summary_json: Path,
    config_path: Path,
) -> pd.DataFrame:
    """Stream train.parquet row groups to aggregate unique structures and build zero-leakage splits."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    pf = pq.ParquetFile(train_parquet)
    cols = ["normalized_smiles", "inchikey14", "ingest_lib", "adduct", "precursor_mz", "molecular_formula"]

    agg: Dict[str, dict] = {}
    total_rows = 0

    for rg in tqdm(range(pf.num_row_groups), desc="Scanning train.parquet row groups"):
        df = pf.read_row_group(rg, columns=cols).to_pandas()
        total_rows += len(df)
        for row in df.itertuples(index=False):
            ik = row.inchikey14
            if not isinstance(ik, str) or not ik:
                continue
            rec = agg.get(ik)
            if rec is None:
                rec = {
                    "orig_inchikey14": ik,
                    "normalized_smiles": row.normalized_smiles,
                    "molecular_formula": row.molecular_formula or "",
                    "n_spectra": 0,
                    "libs": set(),
                    "has_enveda_np": False,
                    "has_np_lib": False,
                    "has_test_adduct": False,
                    "precursor_sum": 0.0,
                }
                agg[ik] = rec
            rec["n_spectra"] += 1
            lib = row.ingest_lib or ""
            rec["libs"].add(lib)
            if lib == "enveda-np-examples":
                rec["has_enveda_np"] = True
            if lib in NP_LIBS:
                rec["has_np_lib"] = True
            if row.adduct in TEST_ADDUCTS_CANON:
                rec["has_test_adduct"] = True
            rec["precursor_sum"] += float(row.precursor_mz)

    rows = []
    for rec in tqdm(agg.values(), desc="Computing exact neutral masses"):
        mol = Chem.MolFromSmiles(rec["normalized_smiles"])
        exact_mass = (
            float(rdMolDescriptors.CalcExactMolWt(mol))
            if mol is not None
            else (rec["precursor_sum"] / max(rec["n_spectra"], 1))
        )
        formula = rdMolDescriptors.CalcMolFormula(mol) if mol is not None else rec["molecular_formula"]
        rows.append(
            {
                "orig_inchikey14": rec["orig_inchikey14"],
                "normalized_smiles": rec["normalized_smiles"],
                "molecular_formula": formula,
                "n_spectra": rec["n_spectra"],
                "libs": ",".join(sorted(rec["libs"])),
                "n_libs": len(rec["libs"]),
                "has_enveda_np": rec["has_enveda_np"],
                "has_np_lib": rec["has_np_lib"],
                "has_test_adduct": rec["has_test_adduct"],
                "exact_mass": exact_mass,
            }
        )

    unique_df = pd.DataFrame(rows)
    split_df = compute_connected_component_splits(unique_df, n_folds=cfg["n_folds"], seed=cfg["seed"])
    gv = cfg["golden_val"]
    split_df = select_golden_val(
        split_df,
        target_np_sample=gv["target_np_sample_molecules"],
        mass_min=gv["mass_min_da"],
        mass_max=gv["mass_max_da"],
        seed=cfg["seed"],
    )

    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    split_df.to_parquet(out_parquet, index=False)

    changed_rate = float(split_df["ik14_changed"].mean())
    n_orig = int(split_df["orig_inchikey14"].nunique())
    n_metric = int(split_df["metric_ik14"].nunique())
    n_groups = int(split_df["group_id"].nunique())
    n_golden_groups = int(split_df.loc[split_df["is_golden_val"], "group_id"].nunique())
    n_enveda_np_groups = int(split_df.loc[split_df["is_enveda_np_val"], "group_id"].nunique())

    summary = {
        "total_train_spectra": total_rows,
        "unique_orig_inchikey14": n_orig,
        "unique_metric_ik14": n_metric,
        "connected_component_groups": n_groups,
        "tautomer_key_change_rate": round(changed_rate, 6),
        "merged_tautomer_twins": n_orig - n_groups,
        "golden_val_groups": n_golden_groups,
        "enveda_np_val_groups": n_enveda_np_groups,
        "fold_group_counts": {int(k): int(v) for k, v in split_df.groupby("fold")["group_id"].nunique().items()},
    }
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    return split_df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_parquet", type=Path, default=Path("data/raw/train.parquet"))
    parser.add_argument("--out_parquet", type=Path, default=Path("data/processed/cv_splits.parquet"))
    parser.add_argument("--summary_json", type=Path, default=Path("state/cv_split_summary.json"))
    parser.add_argument("--config", type=Path, default=Path("configs/cv_split.yaml"))
    args = parser.parse_args()
    build_splits_from_train_parquet(args.train_parquet, args.out_parquet, args.summary_json, args.config)


if __name__ == "__main__":
    main()
