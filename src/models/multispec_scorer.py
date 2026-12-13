"""Multi-Spectrum Set-Aware Contrastive Scorer for Enveda CASMI 2026.

Hardened per EGM audit (P1-8, P2-1):
- Replaces double-sqrt on already-sqrt intensities with `log1p(100 * int_feat)`.
- Computes cross-spectrum pooling softmax and InfoNCE logits strictly in float32.
- Zeroes out padded attention weights when a molecule has all-False `spec_mask`.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiScaleFourierEncoder(nn.Module):
    """High-resolution sinusoidal encoding for continuous m/z and neutral-loss values (0.005 to 2000 Da)."""

    def __init__(self, out_dim: int, min_period: float = 0.005, max_period: float = 2000.0) -> None:
        super().__init__()
        assert out_dim % 2 == 0
        half = out_dim // 2
        freqs = torch.exp(
            torch.linspace(math.log(2 * math.pi / max_period), math.log(2 * math.pi / min_period), half)
        )
        self.register_buffer("freqs", freqs, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        angles = x.float() * self.freqs
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1).to(x.dtype)


class SingleSpectrumEncoder(nn.Module):
    """Transformer encoder mapping one MS/MS spectrum (peaks + precursor + adduct + CE) to a vector."""

    def __init__(
        self,
        d_model: int = 512,
        n_heads: int = 8,
        n_layers: int = 6,
        n_adducts: int = 32,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.mz_enc = MultiScaleFourierEncoder(d_model // 2)
        self.nl_enc = MultiScaleFourierEncoder(d_model // 2)
        self.peak_proj = nn.Sequential(
            nn.Linear(d_model + 3, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.adduct_emb = nn.Embedding(n_adducts, d_model // 2)
        self.precursor_enc = MultiScaleFourierEncoder(d_model // 2)
        self.meta_proj = nn.Sequential(
            nn.Linear(d_model + 4, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=n_layers, enable_nested_tensor=False
        )
        self.out_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        peak_mzs: torch.Tensor,
        peak_ints: torch.Tensor,
        peak_mask: torch.Tensor,
        precursor_mz: torch.Tensor,
        adduct_id: torch.Tensor,
        ce_stats: torch.Tensor,
    ) -> torch.Tensor:
        bsz = peak_mzs.shape[0]
        pre_exp = precursor_mz.unsqueeze(-1)
        nl = torch.clamp(pre_exp - peak_mzs, min=0.0)

        mz_feat = self.mz_enc(peak_mzs.unsqueeze(-1))
        nl_feat = self.nl_enc(nl.unsqueeze(-1))
        rel_mz = (peak_mzs / torch.clamp(pre_exp, min=1.0)).unsqueeze(-1)
        int_feat = torch.clamp(peak_ints, min=0.0).unsqueeze(-1)
        log_int = torch.log1p(int_feat * 100.0) / 5.0

        peak_tokens = self.peak_proj(torch.cat([mz_feat, nl_feat, int_feat, log_int, rel_mz], dim=-1))

        pre_feat = self.precursor_enc(pre_exp)
        add_feat = self.adduct_emb(adduct_id.clamp(0, self.adduct_emb.num_embeddings - 1))
        cls_token = self.meta_proj(torch.cat([pre_feat, add_feat, ce_stats], dim=-1)).unsqueeze(1)

        tokens = torch.cat([cls_token, peak_tokens], dim=1)
        cls_valid = torch.ones((bsz, 1), dtype=torch.bool, device=peak_mask.device)
        key_padding_mask = ~torch.cat([cls_valid, peak_mask], dim=1)

        encoded = self.transformer(tokens, src_key_padding_mask=key_padding_mask)
        return self.out_norm(encoded[:, 0, :])


class StructureEncoder(nn.Module):
    """Residual MLP projecting Morgan fingerprints + stereo-free descriptors into shared retrieval space."""

    def __init__(
        self,
        fp_bits: int = 2048,
        desc_dim: int = 25,
        hidden_dim: int = 1024,
        embed_dim: int = 512,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(fp_bits + desc_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.block1 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.block2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.out_proj = nn.Linear(hidden_dim, embed_dim)

    def forward(self, fp: torch.Tensor, desc: torch.Tensor) -> torch.Tensor:
        x = self.in_proj(torch.cat([fp, desc], dim=-1))
        x = F.gelu(x + self.block1(x))
        x = F.gelu(x + self.block2(x))
        return F.normalize(self.out_proj(x).float(), dim=-1, eps=1e-8)


class MultiSpecContrastiveScorer(nn.Module):
    """Aggregates K spectra per molecule_id and aligns them against candidate molecular structures."""

    def __init__(
        self,
        d_model: int = 512,
        n_heads: int = 8,
        n_layers: int = 6,
        fp_bits: int = 2048,
        desc_dim: int = 25,
        embed_dim: int = 512,
        n_adducts: int = 32,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.spec_encoder = SingleSpectrumEncoder(
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            n_adducts=n_adducts,
            dropout=dropout,
        )
        self.mol_pool_attn = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1),
        )
        self.spec_to_embed = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, embed_dim),
        )
        self.aux_fp_head = nn.Linear(embed_dim, fp_bits)
        self.struct_encoder = StructureEncoder(
            fp_bits=fp_bits,
            desc_dim=desc_dim,
            hidden_dim=1024,
            embed_dim=embed_dim,
            dropout=dropout,
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))

    def encode_molecule_spectra(
        self,
        peak_mzs: torch.Tensor,
        peak_ints: torch.Tensor,
        peak_mask: torch.Tensor,
        precursor_mz: torch.Tensor,
        adduct_id: torch.Tensor,
        ce_stats: torch.Tensor,
        spec_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, n_spec, n_peaks = peak_mzs.shape
        flat_vec = self.spec_encoder(
            peak_mzs.reshape(bsz * n_spec, n_peaks),
            peak_ints.reshape(bsz * n_spec, n_peaks),
            peak_mask.reshape(bsz * n_spec, n_peaks),
            precursor_mz.reshape(bsz * n_spec),
            adduct_id.reshape(bsz * n_spec),
            ce_stats.reshape(bsz * n_spec, 4),
        ).reshape(bsz, n_spec, -1)

        # Float32 attention pooling + explicit zeroing if spec_mask is all False (fixes EGM P1-8)
        attn_logits = self.mol_pool_attn(flat_vec).squeeze(-1).float()
        attn_logits = attn_logits.masked_fill(~spec_mask, -1e9)
        attn_weights = F.softmax(attn_logits, dim=-1) * spec_mask.float()
        attn_weights = attn_weights / (attn_weights.sum(dim=-1, keepdim=True) + 1e-8)
        pooled = torch.sum(flat_vec.float() * attn_weights.unsqueeze(-1), dim=1).to(flat_vec.dtype)

        z_raw = self.spec_to_embed(pooled)
        z_spec = F.normalize(z_raw.float(), dim=-1, eps=1e-8)
        aux_fp_logits = self.aux_fp_head(z_raw).float()
        return z_spec, aux_fp_logits

    def encode_structure(self, fp: torch.Tensor, desc: torch.Tensor) -> torch.Tensor:
        return self.struct_encoder(fp, desc)

    def compute_loss(
        self,
        z_spec: torch.Tensor,
        aux_fp_logits: torch.Tensor,
        pos_fp: torch.Tensor,
        pos_desc: torch.Tensor,
        hard_neg_fp: Optional[torch.Tensor] = None,
        hard_neg_desc: Optional[torch.Tensor] = None,
        hard_neg_mask: Optional[torch.Tensor] = None,
        aux_fp_weight: float = 0.15,
    ) -> Dict[str, torch.Tensor]:
        # Compute contrastive logits strictly in float32 for precision under bf16 autocast
        z_spec_f = z_spec.float()
        scale = self.logit_scale.float().exp().clamp(max=50.0)
        z_pos = self.encode_structure(pos_fp, pos_desc).float()

        in_batch_logits = scale * (z_spec_f @ z_pos.t())
        bsz = z_spec_f.shape[0]
        labels = torch.arange(bsz, device=z_spec_f.device)

        if hard_neg_fp is not None and hard_neg_desc is not None:
            h = hard_neg_fp.shape[1]
            z_hneg = self.encode_structure(
                hard_neg_fp.reshape(bsz * h, -1),
                hard_neg_desc.reshape(bsz * h, -1),
            ).float().reshape(bsz, h, -1)
            hard_logits = scale * torch.einsum("be,bhe->bh", z_spec_f, z_hneg)
            if hard_neg_mask is not None:
                hard_logits = hard_logits.masked_fill(~hard_neg_mask, -1e9)
            all_logits = torch.cat([in_batch_logits, hard_logits], dim=1)
            loss_s2m = F.cross_entropy(all_logits, labels)
        else:
            loss_s2m = F.cross_entropy(in_batch_logits, labels)

        loss_m2s = F.cross_entropy(in_batch_logits.t(), labels)
        loss_contrast = 0.5 * (loss_s2m + loss_m2s)
        loss_aux_fp = F.binary_cross_entropy_with_logits(aux_fp_logits.float(), (pos_fp > 0).float())
        total = loss_contrast + aux_fp_weight * loss_aux_fp

        return {
            "loss": total,
            "loss_contrast": loss_contrast.detach(),
            "loss_aux_fp": loss_aux_fp.detach(),
        }
