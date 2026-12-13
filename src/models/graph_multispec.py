"""2D Molecular Graph Multi-Spectrum Contrastive Scorer for Enveda CASMI 2026.

100% clean-room, zero PyG dependency. Pairs our Multi-Spectrum Peak-Attention
Transformer (`SingleSpectrumEncoder` + float32 cross-spectrum attention pooling)
with a 6-layer pure-PyTorch 2D Molecular Graph GINE-MPNN Structure Encoder
(explicit 38-dim atom features + 10-dim bond/ring/cleavage features + LayerNorm(25)
stereo-free descriptors). Trained with symmetric InfoNCE + same-formula hard-isomer
negative mining for orthogonal positional-isomer discrimination.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.graph_forward_ms2 import EDGE_FEAT_DIM, NODE_FEAT_DIM
from src.models.multispec_scorer import SingleSpectrumEncoder


class GINELayer(nn.Module):
    """Pure-PyTorch edge-aware Graph Isomorphism Network layer (unconditioned structure encoder)."""

    def __init__(self, hidden_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(1))
        self.edge_proj = nn.Linear(hidden_dim, hidden_dim)
        self.msg_norm = nn.LayerNorm(hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        h: torch.Tensor,  # [N_tot, D]
        edge_index: torch.Tensor,  # [2, E_tot]
        edge_h: torch.Tensor,  # [E_tot, D]
    ) -> torch.Tensor:
        agg = torch.zeros_like(h)
        if edge_index.numel() > 0:
            src = edge_index[0]
            dst = edge_index[1]
            msg = F.gelu(h[src] + self.edge_proj(edge_h))
            agg.index_add_(0, dst, msg)
        combined = self.msg_norm((1.0 + self.eps) * h + agg)
        return self.out_norm(h + self.drop(self.mlp(combined)))


class GraphStructureEncoder(nn.Module):
    """Encodes a batch of 2D molecular graphs + 25 stereo-free descriptors into L2-normalized embeddings."""

    def __init__(
        self,
        node_dim: int = NODE_FEAT_DIM,
        edge_dim: int = EDGE_FEAT_DIM,
        desc_dim: int = 25,
        gnn_dim: int = 320,
        n_gnn_layers: int = 6,
        embed_dim: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.gnn_dim = gnn_dim
        self.node_in = nn.Sequential(nn.Linear(node_dim, gnn_dim), nn.LayerNorm(gnn_dim), nn.GELU())
        self.edge_in = nn.Sequential(nn.Linear(edge_dim, gnn_dim), nn.LayerNorm(gnn_dim), nn.GELU())
        self.layers = nn.ModuleList([GINELayer(gnn_dim, dropout=dropout) for _ in range(n_gnn_layers)])
        self.pool_gate = nn.Sequential(nn.Linear(gnn_dim, gnn_dim // 2), nn.GELU(), nn.Linear(gnn_dim // 2, 1))
        self.desc_norm = nn.LayerNorm(desc_dim)
        self.out_mlp = nn.Sequential(
            nn.Linear(gnn_dim * 2 + desc_dim, gnn_dim * 2),
            nn.LayerNorm(gnn_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(gnn_dim * 2, embed_dim),
        )

    def forward(
        self,
        node_x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        batch: torch.Tensor,
        desc: torch.Tensor,
    ) -> torch.Tensor:
        bsz = desc.shape[0]
        h = self.node_in(node_x)
        eh = self.edge_in(edge_attr) if edge_attr.numel() > 0 else edge_attr.new_zeros((0, self.gnn_dim))
        for layer in self.layers:
            h = layer(h, edge_index, eh)

        # Float32 gated attention + mean graph pooling
        h_f = h.float()
        gate_raw = self.pool_gate(h).squeeze(-1).float().clamp(-15.0, 15.0)
        gate_exp = torch.exp(gate_raw)
        denom = torch.zeros(bsz, device=h.device, dtype=torch.float32)
        denom.index_add_(0, batch, gate_exp)
        alpha = gate_exp / (denom[batch] + 1e-8)

        attn_pool = torch.zeros((bsz, self.gnn_dim), device=h.device, dtype=torch.float32)
        attn_pool.index_add_(0, batch, h_f * alpha.unsqueeze(-1))

        counts = torch.zeros(bsz, device=h.device, dtype=torch.float32)
        counts.index_add_(0, batch, torch.ones_like(alpha))
        mean_pool = torch.zeros((bsz, self.gnn_dim), device=h.device, dtype=torch.float32)
        mean_pool.index_add_(0, batch, h_f)
        mean_pool = mean_pool / counts.clamp(min=1.0).unsqueeze(-1)

        d_norm = self.desc_norm(desc.float())
        z = self.out_mlp(torch.cat([attn_pool, mean_pool, d_norm], dim=-1).to(h.dtype))
        return F.normalize(z.float(), dim=-1, eps=1e-8)


class GraphMultiSpecContrastiveScorer(nn.Module):
    """Multi-Spectrum Peak-Attention Transformer <-> 2D Molecular Graph GINE-MPNN Contrastive Scorer."""

    def __init__(
        self,
        d_model: int = 384,
        n_heads: int = 8,
        n_layers: int = 4,
        gnn_dim: int = 320,
        n_gnn_layers: int = 6,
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
        self.struct_encoder = GraphStructureEncoder(
            desc_dim=desc_dim,
            gnn_dim=gnn_dim,
            n_gnn_layers=n_gnn_layers,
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
    ) -> torch.Tensor:
        bsz, n_spec, n_peaks = peak_mzs.shape
        flat_vec = self.spec_encoder(
            peak_mzs.reshape(bsz * n_spec, n_peaks),
            peak_ints.reshape(bsz * n_spec, n_peaks),
            peak_mask.reshape(bsz * n_spec, n_peaks),
            precursor_mz.reshape(bsz * n_spec),
            adduct_id.reshape(bsz * n_spec),
            ce_stats.reshape(bsz * n_spec, 4),
        ).reshape(bsz, n_spec, -1)

        attn_logits = self.mol_pool_attn(flat_vec).squeeze(-1).float()
        attn_logits = attn_logits.masked_fill(~spec_mask, -1e9)
        attn_weights = F.softmax(attn_logits, dim=-1) * spec_mask.float()
        attn_weights = attn_weights / (attn_weights.sum(dim=-1, keepdim=True) + 1e-8)
        pooled = torch.sum(flat_vec.float() * attn_weights.unsqueeze(-1), dim=1).to(flat_vec.dtype)
        z_raw = self.spec_to_embed(pooled)
        return F.normalize(z_raw.float(), dim=-1, eps=1e-8)

    def encode_graph_structures(
        self,
        node_x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        batch: torch.Tensor,
        desc: torch.Tensor,
    ) -> torch.Tensor:
        return self.struct_encoder(node_x, edge_index, edge_attr, batch, desc)

    def compute_loss(
        self,
        z_spec: torch.Tensor,
        z_pos: torch.Tensor,
        z_hard: Optional[torch.Tensor] = None,  # [B, H, E]
        hard_mask: Optional[torch.Tensor] = None,  # [B, H] bool
    ) -> Dict[str, torch.Tensor]:
        z_s = z_spec.float()
        z_p = z_pos.float()
        scale = self.logit_scale.float().exp().clamp(max=50.0)
        bsz = z_s.shape[0]
        labels = torch.arange(bsz, device=z_s.device)

        logits_in = scale * (z_s @ z_p.t())
        loss_m2s = F.cross_entropy(logits_in.t(), labels)

        if z_hard is not None and hard_mask is not None and hard_mask.any():
            hard_logits = scale * torch.einsum("be,bhe->bh", z_s, z_hard.float())
            hard_logits = hard_logits.masked_fill(~hard_mask, -1e4)
            all_logits = torch.cat([logits_in, hard_logits], dim=1)
            loss_s2m = F.cross_entropy(all_logits, labels)
        else:
            loss_s2m = F.cross_entropy(logits_in, labels)

        loss = 0.55 * loss_s2m + 0.45 * loss_m2s
        with torch.no_grad():
            top1 = (logits_in.argmax(dim=-1) == labels).float().mean()
        return {"loss": loss, "loss_s2m": loss_s2m, "loss_m2s": loss_m2s, "in_batch_top1": top1}
