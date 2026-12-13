"""Full-dataset EDA & interactive HTML dashboard generator for train.parquet + test.parquet."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pyarrow.parquet as pq


def generate_eda_dashboard(
    train_parquet: Path = Path("data/raw/train.parquet"),
    test_parquet: Path = Path("data/raw/test.parquet"),
    splits_parquet: Path = Path("data/processed/cv_splits.parquet"),
    out_html: Path = Path("artifacts/eda_dashboard.html"),
    out_json: Path = Path("state/eda_summary.json"),
) -> dict:
    pf = pq.ParquetFile(train_parquet)
    lib_counts = Counter()
    adduct_counts = Counter()
    mode_counts = Counter()
    ppm_samples = []
    peak_counts = []

    cols = ["ingest_lib", "adduct", "ionization_mode", "precursor_error_ppm", "num_peaks"]
    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg, columns=cols).to_pandas()
        lib_counts.update(df["ingest_lib"].fillna("null").tolist())
        adduct_counts.update(df["adduct"].fillna("null").tolist())
        mode_counts.update(df["ionization_mode"].fillna("null").tolist())
        ppm_vals = df["precursor_error_ppm"].dropna().to_numpy()
        if len(ppm_vals) > 0:
            step = max(1, len(ppm_vals) // 4000)
            ppm_samples.append(ppm_vals[::step])
        pk_vals = df["num_peaks"].dropna().to_numpy()
        if len(pk_vals) > 0:
            step = max(1, len(pk_vals) // 4000)
            peak_counts.append(pk_vals[::step])

    ppm_all = np.concatenate(ppm_samples) if ppm_samples else np.array([])
    ppm_clipped = ppm_all[(ppm_all >= -30) & (ppm_all <= 30)]
    pk_all = np.concatenate(peak_counts) if peak_counts else np.array([])

    splits = pd.read_parquet(splits_parquet)
    test_df = pd.read_parquet(test_parquet)

    summary = {
        "train_total_spectra": int(sum(lib_counts.values())),
        "train_libs": dict(lib_counts.most_common()),
        "train_top12_adducts": dict(adduct_counts.most_common(12)),
        "train_modes": dict(mode_counts),
        "test_dummy_rows": int(len(test_df)),
        "test_dummy_molecules": int(test_df["molecule_id"].nunique()),
        "test_dummy_adducts": test_df["adduct"].value_counts().to_dict(),
        "unique_orig_ik14": int(splits["orig_inchikey14"].nunique()),
        "unique_metric_ik14": int(splits["metric_ik14"].nunique()),
        "connected_groups": int(splits["group_id"].nunique()),
        "tautomer_changed_pct": round(float(splits["ik14_changed"].mean() * 100.0), 3),
        "golden_val_groups": int(splits.loc[splits["is_golden_val"], "group_id"].nunique()),
        "enveda_np_groups": int(splits.loc[splits["is_enveda_np_val"], "group_id"].nunique()),
        "enveda180_mass_median": round(float(splits.loc[splits["libs"] == "enveda-180", "exact_mass"].median()), 2),
        "np_mass_median": round(float(splits.loc[splits["has_np_lib"], "exact_mass"].median()), 2),
        "enveda_np_mass_median": round(float(splits.loc[splits["has_enveda_np"], "exact_mass"].median()), 2),
    }

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "Train Spectra by Source Library (Domain Shift)",
            "Neutral Exact Mass: enveda-180 vs Natural Products vs enveda-np-examples",
            "Precursor Error (ppm, clipped [-30, 30])",
            "Top 10 Adducts in Train vs Visible Test",
        ),
    )

    # Panel 1: Library bar chart
    libs_sorted = lib_counts.most_common()
    fig.add_trace(
        go.Bar(
            x=[k for k, _ in libs_sorted],
            y=[v for _, v in libs_sorted],
            marker_color=["#E05A47" if k == "enveda-180" else "#2A9D8F" for k, _ in libs_sorted],
            name="Spectra Count",
        ),
        row=1,
        col=1,
    )

    # Panel 2: Mass distribution shift
    e180_m = splits.loc[splits["libs"] == "enveda-180", "exact_mass"].clip(100, 1200)
    np_m = splits.loc[splits["has_np_lib"], "exact_mass"].clip(100, 1200)
    enp_m = splits.loc[splits["has_enveda_np"], "exact_mass"].clip(100, 1200)
    fig.add_trace(go.Histogram(x=e180_m, histnorm="probability density", name="enveda-180 (synthetic)", opacity=0.55, nbinsx=60), row=1, col=2)
    fig.add_trace(go.Histogram(x=np_m, histnorm="probability density", name="NP libs (riken/gnps/mb/mona)", opacity=0.55, nbinsx=60), row=1, col=2)
    fig.add_trace(go.Histogram(x=enp_m, histnorm="probability density", name="enveda-np-examples (timsTOF NP)", opacity=0.65, nbinsx=40), row=1, col=2)

    # Panel 3: Precursor ppm error
    fig.add_trace(go.Histogram(x=ppm_clipped, nbinsx=80, name="ppm error", marker_color="#264653"), row=2, col=1)

    # Panel 4: Adduct distribution
    top_adds = [k for k, _ in adduct_counts.most_common(10)]
    tr_tot = max(sum(adduct_counts.values()), 1)
    te_cnts = test_df["adduct"].value_counts().to_dict()
    te_tot = max(len(test_df), 1)
    fig.add_trace(go.Bar(x=top_adds, y=[adduct_counts[a] / tr_tot * 100 for a in top_adds], name="Train %"), row=2, col=2)
    fig.add_trace(go.Bar(x=top_adds, y=[te_cnts.get(a, 0) / te_tot * 100 for a in top_adds], name="Visible Test %"), row=2, col=2)

    fig.update_layout(
        height=850,
        width=1250,
        title_text=(
            f"Enveda CASMI 2026 Full EDA | {summary['train_total_spectra']:,} Spectra | "
            f"{summary['connected_groups']:,} Zero-Leakage Groups | Tautomer Key Shift: {summary['tautomer_changed_pct']}%"
        ),
        barmode="overlay",
        template="plotly_white",
    )

    out_html.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out_html))
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    generate_eda_dashboard()
