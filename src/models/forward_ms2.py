"""Conditional Forward MS/MS Fragmentation Verifier (SMILES + adduct + CE -> predicted MS2 spectrum).

Provides orthogonal forward-physics evidence for reranking Top-50 to Top-100 same-formula isomers,
avoiding inverse popularity bias highlighted in Discussion #744343 and arXiv:2611.28096v1.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResFiLMBlock(nn.Module):
    """Residual MLP block conditioned on adduct & collision energy via FiLM modulation."""

    def __init__(self, hidden_dim: int, cond_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.film = nn.Linear(cond_dim, hidden_dim * 2)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        h = self.norm1(x)
        h = h * (1.0 + gamma) + beta
        h = F.gelu(self.fc1(h))
        h = self.drop(h)
        h = self.fc2(F.gelu(self.norm2(h)))
        return x + h


class ConditionalForwardMS2Verifier(nn.Module):
    """Predicts bidirectional (m/z + neutral-loss) binned MS2 spectrum given molecule + adduct + CE.

    Uses both direct fragment m/z prediction and precursor-anchored reverse neutral-loss prediction
    (bidirectional trick from NEIMS / MassFormer / ICEBERG literature) so high-mass fragments stay
    accurately aligned across molecular sizes.
    """

    def __init__(
        self,
        fp_bits: int = 2048,
        desc_dim: int = 25,
        n_adducts: int = 32,
        hidden_dim: int = 1024,
        n_blocks: int = 6,
        mz_min: float = 30.0,
        mz_max: float = 1200.0,
        bin_width: float = 0.2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.mz_min = mz_min
        self.mz_max = mz_max
        self.bin_width = bin_width
        self.n_bins = int(round((mz_max - mz_min) / bin_width))

        cond_dim = 128
        self.adduct_emb = nn.Embedding(n_adducts, 64)
        self.cond_mlp = nn.Sequential(
            nn.Linear(64 + 5, cond_dim),
            nn.LayerNorm(cond_dim),
            nn.GELU(),
            nn.Linear(cond_dim, cond_dim),
        )
        self.in_proj = nn.Sequential(
            nn.Linear(fp_bits + desc_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList([ResFiLMBlock(hidden_dim, cond_dim, dropout=dropout) for _ in range(n_blocks)])
        self.out_norm = nn.LayerNorm(hidden_dim)

        # Direct m/z head + reverse neutral-loss head + gating head
        self.fwd_head = nn.Linear(hidden_dim, self.n_bins)
        self.rev_head = nn.Linear(hidden_dim, self.n_bins)
        self.gate_head = nn.Linear(hidden_dim, self.n_bins)

    def forward(
        self,
        fp: torch.Tensor,  # [B, fp_bits]
        desc: torch.Tensor,  # [B, desc_dim]
        adduct_id: torch.Tensor,  # [B]
        precursor_mz: torch.Tensor,  # [B]
        ce_stats: torch.Tensor,  # [B, 4]
    ) -> torch.Tensor:
        add_e = self.adduct_emb(adduct_id.clamp(0, self.adduct_emb.num_embeddings - 1))
        pre_norm = (precursor_mz / 1000.0).unsqueeze(-1)
        cond = self.cond_mlp(torch.cat([add_e, pre_norm, ce_stats], dim=-1))

        h = self.in_proj(torch.cat([fp, desc], dim=-1))
        for blk in self.blocks:
            h = blk(h, cond)
        h = self.out_norm(h)

        fwd = F.softplus(self.fwd_head(h))
        rev_raw = F.softplus(self.rev_head(h))
        gate = torch.sigmoid(self.gate_head(h))

        # Shift reverse neutral-loss predictions onto precursor_mz - loss_bin
        bsz = fp.shape[0]
        pre_bin = torch.round((precursor_mz - self.mz_min) / self.bin_width).long()  # [B]
        bin_idx = torch.arange(self.n_bins, device=fp.device).unsqueeze(0)  # [1, N]
        nl_idx = pre_bin.unsqueeze(1) - bin_idx  # [B, N]
        valid = (nl_idx >= 0) & (nl_idx < self.n_bins)
        safe_idx = nl_idx.clamp(0, self.n_bins - 1)
        rev_aligned = torch.gather(rev_raw, 1, safe_idx) * valid.float()

        # Mask bins strictly above precursor_mz + 2 Da
        max_valid_bin = torch.round((precursor_mz + 2.0 - self.mz_min) / self.bin_width).long().unsqueeze(1)
        phys_mask = (bin_idx <= max_valid_bin).float()

        pred = (gate * fwd + (1.0 - gate) * rev_aligned) * phys_mask
        return F.normalize(pred.float(), dim=-1, eps=1e-8)

    def compute_loss(
        self,
        pred_spec: torch.Tensor,  # [B, n_bins] L2 normalized
        target_spec: torch.Tensor,  # [B, n_bins] L2 normalized (sqrt-intensity)
    ) -> Dict[str, torch.Tensor]:
        cos = torch.sum(pred_spec * target_spec, dim=-1)
        loss_cos = (1.0 - cos).mean()
        # Small L1 sparsity term keeps predicted peaks sharp
        loss_l1 = pred_spec.abs().mean()
        return {
            "loss": loss_cos + 0.05 * loss_l1,
            "mean_cosine": cos.mean().detach(),
        }


def bin_spectrum_sqrt(
    mzs: np.ndarray,
    rel_ints: np.ndarray,
    mz_min: float = 30.0,
    mz_max: float = 1200.0,
    bin_width: float = 0.2,
) -> np.ndarray:
    """Convert peak list into L2-normalized sqrt-intensity dense vector matching Forward Verifier bins."""
    n_bins = int(round((mz_max - mz_min) / bin_width))
    vec = np.zeros(n_bins, dtype=np.float32)
    if len(mzs) == 0:
        return vec
    idx = np.round((mzs - mz_min) / bin_width).astype(np.int64)
    valid = (idx >= 0) & (idx < n_bins) & (rel_ints > 0)
    idx = idx[valid]
    vals = np.sqrt(rel_ints[valid]).astype(np.float32)
    np.maximum.at(vec, idx, vals)
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    return vec
