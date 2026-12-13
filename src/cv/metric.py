"""Official-aligned CASMI MRR@25 evaluation engine with stratified and counterfactual diagnostics."""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.cv.canonicalize import canonicalize_smiles_to_ik14, heavy_atom_composition


class ParticipantVisibleError(Exception):
    pass


def score_submission(
    solution: pd.DataFrame,
    submission: pd.DataFrame,
    row_id_column_name: str = "molecule_id",
    max_rank: int = 25,
) -> float:
    """Exact mirror of Kaggle's `casmi-mean-reciprocal-rank` score() function."""
    if not isinstance(max_rank, (int, np.integer)) or max_rank < 1:
        raise ValueError(f"max_rank must be a positive integer, got {max_rank!r}")
    required = [row_id_column_name, "smiles"]
    if not all(c in submission.columns for c in required):
        raise ParticipantVisibleError(f"Missing columns: {required}")
    if len(submission) == 0:
        raise ParticipantVisibleError("Submission is empty")
    if submission[required].isna().any().any():
        raise ParticipantVisibleError("NaN in required columns")
    if "smiles" not in solution.columns:
        raise ParticipantVisibleError("Solution missing smiles column")
    if submission[row_id_column_name].duplicated().any():
        raise ParticipantVisibleError(f"Each {row_id_column_name} must appear exactly once")

    guesses_by_molecule: Dict[str, List[str]] = {}
    for mol_id, raw_guesses in zip(submission[row_id_column_name], submission["smiles"]):
        parsed = [c.strip() for c in str(raw_guesses).split(";")]
        parsed = [c for c in parsed if c]
        if not parsed:
            raise ParticipantVisibleError(f"No guesses for {row_id_column_name} {mol_id}")
        if len(parsed) > max_rank:
            raise ParticipantVisibleError(
                f"At most {max_rank} semicolon-separated guesses per {row_id_column_name}, "
                f"got {len(parsed)} for {mol_id}"
            )
        guesses_by_molecule[mol_id] = parsed

    gate_keys = {s: heavy_atom_composition(s) for guesses in guesses_by_molecule.values() for s in guesses}

    scores = []
    for _, row in solution.iterrows():
        mol_id = row[row_id_column_name]
        accept_smiles = row["smiles"] if isinstance(row["smiles"], str) else ""
        candidates = [s for s in accept_smiles.split(",") if s]
        accept_ik14s = {k for k in map(canonicalize_smiles_to_ik14, candidates) if k}
        accept_keys = {k for k in map(heavy_atom_composition, candidates) if k}
        if not accept_ik14s or not accept_keys:
            raise ValueError(f"Solution SMILES for {mol_id} could not be parsed: {accept_smiles!r}")

        rr = 0.0
        for rank, guess in enumerate(guesses_by_molecule.get(mol_id, []), 1):
            if gate_keys[guess] not in accept_keys:
                continue
            if canonicalize_smiles_to_ik14(guess) in accept_ik14s:
                rr = 1.0 / rank
                break
        scores.append(rr)

    return float(np.mean(scores))


def evaluate_predictions_detailed(
    ground_truth_ik14: Dict[str, str],
    predictions: Dict[str, Sequence[str]],
    max_rank: int = 25,
) -> Dict[str, float]:
    """Compute MRR@25 plus Recall@1, Recall@5, Recall@25, and rank diagnostics on pre-canonicalized keys."""
    rrs = []
    hit1 = 0
    hit5 = 0
    hit25 = 0

    for mol_id, gt_ik in ground_truth_ik14.items():
        preds = predictions.get(mol_id, [])[:max_rank]
        rr = 0.0
        for rank, smi in enumerate(preds, 1):
            ik = canonicalize_smiles_to_ik14(smi)
            if ik is not None and ik == gt_ik:
                rr = 1.0 / rank
                if rank == 1:
                    hit1 += 1
                if rank <= 5:
                    hit5 += 1
                hit25 += 1
                break
        rrs.append(rr)

    n = max(len(rrs), 1)
    return {
        "n_molecules": float(len(rrs)),
        "mrr25": float(np.mean(rrs)) if rrs else 0.0,
        "recall1": hit1 / n,
        "recall5": hit5 / n,
        "recall25": hit25 / n,
    }
