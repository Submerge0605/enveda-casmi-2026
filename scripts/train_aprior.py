"""Train Clean-Room MIT APRIOR (Empirical Adduct-Pattern Functional-Group Prior) strictly on non-golden train.parquet."""
from __future__ import annotations

import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from src.cv.split import aggregate_splits_by_metric_ik14
from src.data.spectrum_utils import AdductConverter
from src.features.adduct_prior import CleanRoomAdductPrior, compute_ionization_features


def main() -> None:
    t0 = time.time()
    conv = AdductConverter()
    splits_raw = pq.read_table("data/processed/cv_splits.parquet").to_pandas()
    mol_df = aggregate_splits_by_metric_ik14(splits_raw)
    orig_to_metric = dict(zip(splits_raw["orig_inchikey14"].astype(str), splits_raw["metric_ik14"].astype(str)))
    golden_set = set(mol_df.loc[mol_df["is_golden_val"], "metric_ik14"].astype(str))
    ik_to_smi = dict(zip(mol_df["metric_ik14"].astype(str), mol_df["canonical_smiles"].astype(str)))

    # Stream train.parquet to aggregate observed adduct flags per unique molecule
    pf = pq.ParquetFile("data/raw/train.parquet")
    mol_flags: dict[str, int] = defaultdict(int)  # bit0=pos, bit1=neg, bit2=salt, bit3=h2o
    add_cache: dict[str, tuple[bool, bool, bool]] = {}  # raw_add -> (is_neg, is_salt, is_h2o)

    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg, columns=["inchikey14", "adduct", "ionization_mode"]).to_pandas()
        iks = df["inchikey14"].astype(str).to_numpy()
        adds = df["adduct"].astype(str).to_numpy()
        modes = df["ionization_mode"].fillna("").astype(str).to_numpy()
        for ik_o, a, m in zip(iks, adds, modes):
            mik = orig_to_metric.get(ik_o)
            if mik is None:
                continue
            info = add_cache.get(a)
            if info is None:
                ca = conv.canonicalize_or_raw(a)
                is_neg = ca.endswith("-")
                is_salt = ca in ("[M+Na]+", "[M+NH4]+", "[M+K]+", "[M+FA-H]-", "[M+Cl]-")
                is_h2o = "H2O" in ca
                info = (is_neg, is_salt, is_h2o)
                add_cache[a] = info
            is_neg_a, is_salt, is_h2o = info
            is_neg = m.lower().startswith("neg") if m else is_neg_a
            f = (2 if is_neg else 1) | (4 if is_salt else 0) | (8 if is_h2o else 0)
            mol_flags[mik] |= f

    # Sample up to 60,000 non-golden molecules for fast regularized logistic regression + hold out golden_set
    rng = np.random.default_rng(42)
    train_iks = [k for k in mol_flags if k not in golden_set and k in ik_to_smi]
    val_iks = [k for k in mol_flags if k in golden_set and k in ik_to_smi]
    if len(train_iks) > 60_000:
        idx = rng.choice(len(train_iks), 60_000, replace=False)
        train_iks = [train_iks[i] for i in idx]

    print(f"[APRIOR] Extracting 26 ionization features for {len(train_iks):,} train + {len(val_iks):,} golden val mols...")
    X_tr = np.stack([compute_ionization_features(ik_to_smi[k]) for k in train_iks], axis=0)
    X_va = np.stack([compute_ionization_features(ik_to_smi[k]) for k in val_iks], axis=0)
    mu = X_tr.mean(axis=0)
    sd = X_tr.std(axis=0)
    sd = np.where(sd > 1e-6, sd, 1.0)
    X_tr_n = np.clip((X_tr - mu) / sd, -6.0, 6.0)
    X_va_n = np.clip((X_va - mu) / sd, -6.0, 6.0)

    target_bits = {"pos_any": 1, "neg_any": 2, "salt_adduct": 4, "water_loss": 8}
    weights, biases, base_rates = {}, {}, {}
    for name, bit in target_bits.items():
        y_tr = np.array([(mol_flags[k] & bit) > 0 for k in train_iks], dtype=np.int32)
        y_va = np.array([(mol_flags[k] & bit) > 0 for k in val_iks], dtype=np.int32)
        clf = LogisticRegression(C=0.5, max_iter=300)
        clf.fit(X_tr_n, y_tr)
        p_va = clf.predict_proba(X_va_n)[:, 1]
        auc = roc_auc_score(y_va, p_va) if len(np.unique(y_va)) == 2 else 0.5
        weights[name] = clf.coef_[0].astype(np.float32)
        biases[name] = float(clf.intercept_[0])
        base_rates[name] = float(y_tr.mean())
        print(f"  target={name:12s} | base_rate={base_rates[name]:.3f} | golden_val_AUC={auc:.4f}")

    model = CleanRoomAdductPrior(mu, sd, weights, biases, base_rates)
    out_path = Path("configs/aprior_cleanroom.json")
    model.save_json(out_path)
    print(f"[APRIOR] Saved pure-JSON weights to {out_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
