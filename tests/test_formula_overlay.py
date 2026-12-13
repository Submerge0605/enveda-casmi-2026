"""Unit tests for v17 Guarded Formula-Consensus Overlay."""

from src.models.formula_overlay import apply_formula_consensus_overlay


def test_formula_overlay_protects_exact_lock_and_boosts_consensus_subranks() -> None:
    rows = [
        {"metric_ik14": "A" * 14, "formula": "C10H12O2", "final_score": 5.0, "exact_cos": 0.96, "exact_match": 12},
        {"metric_ik14": "B" * 14, "formula": "C11H14O", "final_score": 4.9, "exact_cos": 0.10, "exact_match": 2},
        {"metric_ik14": "C" * 14, "formula": "C11H14O", "final_score": 4.8, "exact_cos": 0.05, "exact_match": 1},
    ]
    out, stats = apply_formula_consensus_overlay({"m_exact": rows}, w_form=0.25)
    assert stats["exact_locked"] == 1
    assert out["m_exact"][0]["metric_ik14"] == "A" * 14


def test_formula_overlay_protects_rank1_against_marginal_swap_and_reorders_subranks() -> None:
    # Rank-1 has clear lead (0.60 > r1_guard_margin=0.35), so protected even if minority formula;
    # among Ranks 2-4, majority formula C15H20O4 should overtake slightly higher minority C14H18O5!
    rows = [
        {"metric_ik14": "R1" + "A" * 12, "formula": "C14H18O5", "final_score": 3.00, "exact_cos": 0.0, "exact_n_matched": 0},
        {"metric_ik14": "R2" + "B" * 12, "formula": "C13H16O6", "final_score": 2.38, "exact_cos": 0.0, "exact_n_matched": 0},
        {"metric_ik14": "R3" + "C" * 12, "formula": "C15H20O4", "final_score": 2.35, "exact_cos": 0.0, "exact_n_matched": 0},
        {"metric_ik14": "R4" + "D" * 12, "formula": "C15H20O4", "final_score": 2.32, "exact_cos": 0.0, "exact_n_matched": 0},
        {"metric_ik14": "R5" + "E" * 12, "formula": "C15H20O4", "final_score": 2.28, "exact_cos": 0.0, "exact_n_matched": 0},
    ]
    out, stats = apply_formula_consensus_overlay({"m1": rows}, w_form=0.20, protect_rank1=True)
    assert out["m1"][0]["metric_ik14"].startswith("R1")
    assert out["m1"][1]["metric_ik14"].startswith("R3")
    assert stats["rank1_changed"] == 0
    assert stats["subrank_changed"] == 1


def test_formula_overlay_blocks_vt0_from_taking_rank1() -> None:
    rows = [
        {"metric_ik14": "R1" + "A" * 12, "formula": "C14H18O5", "final_score": 2.50, "exact_cos": 0.0, "exact_n_matched": 0},
        {"metric_ik14": "R2" + "B" * 12, "formula": "C15H20O4", "final_score": 2.48, "exact_cos": 0.0, "exact_n_matched": 0, "source": "vt0_class3"},
        {"metric_ik14": "R3" + "C" * 12, "formula": "C15H20O4", "final_score": 2.40, "exact_cos": 0.0, "exact_n_matched": 0},
        {"metric_ik14": "R4" + "D" * 12, "formula": "C15H20O4", "final_score": 2.35, "exact_cos": 0.0, "exact_n_matched": 0},
    ]
    out, stats = apply_formula_consensus_overlay({"m_vt": rows}, w_form=0.25, protect_rank1=True)
    assert out["m_vt"][0]["metric_ik14"].startswith("R1")
    assert stats["rank1_changed"] == 0
