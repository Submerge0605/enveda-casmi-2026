"""Pure-PyTorch 2D Molecular Graph (Conditioned GINE-MPNN) Forward MS/MS Verifier.

100% clean-room, zero PyG dependency. Encodes explicit 2D chemical bond topology
(atom types, hybridization, ring sizes, formal charges, bond orders, conjugation,
ring-cleavage candidates) with adduct- and collision-energy-conditioned FiLM message
passing, predicting bidirectional (m/z + reverse neutral-loss) 0.10 Da MS2 spectra.

Provides genuine architectural orthogonality against fingerprint-based models
(FPNet, MultiSpec, Morgan-ForwardMS2) for distinguishing positional isomers.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem

ATOM_LIST = (6, 7, 8, 16, 15, 9, 17, 35, 53, 5, 14)  # C, N, O, S, P, F, Cl, Br, I, B, Si
ATOM_TO_IDX = {z: i for i, z in enumerate(ATOM_LIST)}
HYB_LIST = (
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
)
HYB_TO_IDX = {h: i for i, h in enumerate(HYB_LIST)}
BOND_LIST = (
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
)
BOND_TO_IDX = {b: i for i, b in enumerate(BOND_LIST)}

NODE_FEAT_DIM = 38
EDGE_FEAT_DIM = 10


def mol_to_graph_arrays(mol: Optional[Chem.Mol]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert an RDKit Mol into compact (node_x [N,38], edge_index [2,E], edge_attr [E,10]) float32/int32 arrays."""
    if mol is None or mol.GetNumAtoms() == 0:
        x = np.zeros((1, NODE_FEAT_DIM), dtype=np.float32)
        ei = np.zeros((2, 0), dtype=np.int32)
        ea = np.zeros((0, EDGE_FEAT_DIM), dtype=np.float32)
        return x, ei, ea

    n_atoms = mol.GetNumAtoms()
    ring_info = mol.GetRingInfo()
    atom_rings = ring_info.AtomRings()
    bond_rings = ring_info.BondRings()
    atom_ring_sizes = [set() for _ in range(n_atoms)]
    for r in atom_rings:
        sz = len(r)
        for a_idx in r:
            atom_ring_sizes[a_idx].add(sz)

    n_bonds = mol.GetNumBonds()
    bond_ring_sizes = [set() for _ in range(n_bonds)]
    for r in bond_rings:
        sz = len(r)
        for b_idx in r:
            bond_ring_sizes[b_idx].add(sz)

    x = np.zeros((n_atoms, NODE_FEAT_DIM), dtype=np.float32)
    for i, atom in enumerate(mol.GetAtoms()):
        # 0..11: atomic number one-hot (11 + other)
        z = atom.GetAtomicNum()
        x[i, ATOM_TO_IDX.get(z, len(ATOM_LIST))] = 1.0
        # 12..17: degree 0..5+
        deg = min(int(atom.GetTotalDegree()), 5)
        x[i, 12 + deg] = 1.0
        # 18..22: formal charge clamped to [-2..+2]
        fc = max(-2, min(2, int(atom.GetFormalCharge())))
        x[i, 18 + (fc + 2)] = 1.0
        # 23..28: hybridization (5 + other)
        x[i, 23 + HYB_TO_IDX.get(atom.GetHybridization(), len(HYB_LIST))] = 1.0
        # 29..33: total Hs 0..4+
        hs = min(int(atom.GetTotalNumHs()), 4)
        x[i, 29 + hs] = 1.0
        # 34..37: aromatic, in_ring, ring_3_4, ring_5_6
        x[i, 34] = 1.0 if atom.GetIsAromatic() else 0.0
        rs = atom_ring_sizes[i]
        x[i, 35] = 1.0 if rs else 0.0
        x[i, 36] = 1.0 if (3 in rs or 4 in rs) else 0.0
        x[i, 37] = 1.0 if (5 in rs or 6 in rs) else 0.0

    src_list: List[int] = []
    dst_list: List[int] = []
    ea_list: List[np.ndarray] = []
    for b_idx, bond in enumerate(mol.GetBonds()):
        u = bond.GetBeginAtomIdx()
        v = bond.GetEndAtomIdx()
        feat = np.zeros(EDGE_FEAT_DIM, dtype=np.float32)
        bt_i = BOND_TO_IDX.get(bond.GetBondType(), 0)
        feat[bt_i] = 1.0
        feat[4] = 1.0 if bond.GetIsConjugated() else 0.0
        brs = bond_ring_sizes[b_idx]
        in_ring = bool(brs)
        feat[5] = 1.0 if in_ring else 0.0
        feat[6] = 1.0 if (3 in brs or 4 in brs) else 0.0
        feat[7] = 1.0 if 5 in brs else 0.0
        feat[8] = 1.0 if 6 in brs else 0.0
        # Cleavable single non-ring heavy-heavy bond indicator
        feat[9] = 1.0 if (bt_i == 0 and not in_ring and not bond.GetIsConjugated()) else 0.0

        src_list.append(u)
        dst_list.append(v)
        ea_list.append(feat)
        src_list.append(v)
        dst_list.append(u)
        ea_list.append(feat)

    if src_list:
        ei = np.asarray([src_list, dst_list], dtype=np.int32)
        ea = np.stack(ea_list, axis=0).astype(np.float32)
    else:
        ei = np.zeros((2, 0), dtype=np.int32)
        ea = np.zeros((0, EDGE_FEAT_DIM), dtype=np.float32)
    return x, ei, ea


def collate_graphs(
    graphs: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack a list of (node_x, edge_index, edge_attr) into disjoint-union PyTorch tensors."""
    xs = []
    eis = []
    eas = []
    batch_idx = []
    offset = 0
    for g_i, (x, ei, ea) in enumerate(graphs):
        n = x.shape[0]
        xs.append(x)
        batch_idx.append(np.full(n, g_i, dtype=np.int64))
        if ei.shape[1] > 0:
            eis.append(ei.astype(np.int64) + offset)
            eas.append(ea)
        offset += n

    node_x = torch.from_numpy(np.concatenate(xs, axis=0))
    batch = torch.from_numpy(np.concatenate(batch_idx, axis=0))
    if eis:
        edge_index = torch.from_numpy(np.concatenate(eis, axis=1))
        edge_attr = torch.from_numpy(np.concatenate(eas, axis=0))
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, EDGE_FEAT_DIM), dtype=torch.float32)
    return node_x, edge_index, edge_attr, batch


class ConditionedGINELayer(nn.Module):
    """Edge-aware Graph Isomorphism Network layer modulated by adduct+CE FiLM conditioning."""

    def __init__(self, hidden_dim: int, cond_dim: int, dropout: float = 0.1) -> None:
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
        self.film = nn.Linear(cond_dim, hidden_dim * 2)
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        h: torch.Tensor,  # [N_tot, D]
        edge_index: torch.Tensor,  # [2, E_tot]
        edge_h: torch.Tensor,  # [E_tot, D]
        node_cond: torch.Tensor,  # [N_tot, cond_dim]
    ) -> torch.Tensor:
        agg = torch.zeros_like(h)
        if edge_index.numel() > 0:
            src = edge_index[0]
            dst = edge_index[1]
            msg = F.gelu(h[src] + self.edge_proj(edge_h))
            agg.index_add_(0, dst, msg)

        combined = self.msg_norm((1.0 + self.eps) * h + agg)
        gamma, beta = self.film(node_cond).chunk(2, dim=-1)
        modulated = combined * (1.0 + gamma) + beta
        upd = self.drop(self.mlp(modulated))
        return self.out_norm(h + upd)


class GraphForwardMS2Verifier(nn.Module):
    """2D Molecular Graph MPNN -> Bidirectional 0.10 Da MS2 Spectrum Verifier."""

    def __init__(
        self,
        node_dim: int = NODE_FEAT_DIM,
        edge_dim: int = EDGE_FEAT_DIM,
        desc_dim: int = 25,
        n_adducts: int = 32,
        gnn_dim: int = 384,
        n_gnn_layers: int = 5,
        head_dim: int = 768,
        mz_min: float = 30.0,
        mz_max: float = 1200.0,
        bin_width: float = 0.10,
        dropout: float = 0.1,
        use_desc_norm: bool = False,
    ) -> None:
        super().__init__()
        self.mz_min = mz_min
        self.mz_max = mz_max
        self.bin_width = bin_width
        self.n_bins = int(round((mz_max - mz_min) / bin_width))
        self.gnn_dim = gnn_dim
        self.head_dim = head_dim
        self.use_desc_norm = use_desc_norm
        if use_desc_norm:
            self.desc_norm = nn.LayerNorm(desc_dim)

        cond_dim = 128
        self.adduct_emb = nn.Embedding(n_adducts, 64)
        self.cond_mlp = nn.Sequential(
            nn.Linear(64 + 5, cond_dim),
            nn.LayerNorm(cond_dim),
            nn.GELU(),
            nn.Linear(cond_dim, cond_dim),
        )

        self.node_in = nn.Sequential(nn.Linear(node_dim, gnn_dim), nn.LayerNorm(gnn_dim), nn.GELU())
        self.edge_in = nn.Sequential(nn.Linear(edge_dim, gnn_dim), nn.LayerNorm(gnn_dim), nn.GELU())
        self.layers = nn.ModuleList([ConditionedGINELayer(gnn_dim, cond_dim, dropout=dropout) for _ in range(n_gnn_layers)])

        # Multi-head gated attention pooling over atoms (spots protonation/cleavage centers)
        self.pool_gate = nn.Sequential(nn.Linear(gnn_dim + cond_dim, gnn_dim // 2), nn.GELU(), nn.Linear(gnn_dim // 2, 1))

        readout_dim = gnn_dim * 2 + desc_dim + cond_dim
        self.head_proj = nn.Sequential(
            nn.Linear(readout_dim, head_dim),
            nn.LayerNorm(head_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_dim, head_dim),
            nn.LayerNorm(head_dim),
            nn.GELU(),
        )
        self.fwd_head = nn.Linear(head_dim, self.n_bins)
        self.rev_head = nn.Linear(head_dim, self.n_bins)
        self.gate_head = nn.Linear(head_dim, self.n_bins)

    def forward(
        self,
        node_x: torch.Tensor,  # [N_tot, node_dim]
        edge_index: torch.Tensor,  # [2, E_tot]
        edge_attr: torch.Tensor,  # [E_tot, edge_dim]
        batch: torch.Tensor,  # [N_tot] in [0..B-1]
        desc: torch.Tensor,  # [B, desc_dim]
        adduct_id: torch.Tensor,  # [B]
        precursor_mz: torch.Tensor,  # [B]
        ce_stats: torch.Tensor,  # [B, 4]
    ) -> torch.Tensor:
        bsz = desc.shape[0]
        add_e = self.adduct_emb(adduct_id.clamp(0, self.adduct_emb.num_embeddings - 1))
        pre_norm = (precursor_mz / 1000.0).unsqueeze(-1)
        cond = self.cond_mlp(torch.cat([add_e, pre_norm, ce_stats], dim=-1))  # [B, cond_dim]
        node_cond = cond[batch]  # [N_tot, cond_dim]

        h = self.node_in(node_x)
        eh = self.edge_in(edge_attr) if edge_attr.numel() > 0 else torch.zeros((0, self.gnn_dim), device=node_x.device, dtype=h.dtype)

        # Jumping-knowledge residual sum across GINE layers
        h_sum = h
        for layer in self.layers:
            h = layer(h, edge_index, eh, node_cond)
            h_sum = h_sum + h
        h_final = h_sum / float(len(self.layers) + 1)

        # Segment mean pool
        mean_pool = torch.zeros((bsz, self.gnn_dim), device=h_final.device, dtype=h_final.dtype)
        mean_pool.index_add_(0, batch, h_final)
        counts = torch.zeros(bsz, device=h_final.device, dtype=h_final.dtype)
        counts.index_add_(0, batch, torch.ones(batch.shape[0], device=h_final.device, dtype=h_final.dtype))
        mean_pool = mean_pool / counts.clamp_min(1.0).unsqueeze(-1)

        # Softmax attention pool per graph (numerically stable via per-graph exp shift)
        att_logits = self.pool_gate(torch.cat([h_final, node_cond], dim=-1)).squeeze(-1).float()  # [N_tot]
        att_logits = att_logits.clamp(-15.0, 15.0)
        att_exp = torch.exp(att_logits)
        att_den = torch.zeros(bsz, device=h_final.device, dtype=torch.float32)
        att_den.index_add_(0, batch, att_exp)
        att_w = (att_exp / att_den[batch].clamp_min(1e-8)).to(h_final.dtype).unsqueeze(-1)
        att_pool = torch.zeros((bsz, self.gnn_dim), device=h_final.device, dtype=h_final.dtype)
        att_pool.index_add_(0, batch, h_final * att_w)

        desc_in = self.desc_norm(desc.to(h_final.dtype)) if self.use_desc_norm else desc.to(h_final.dtype)
        g_feat = self.head_proj(torch.cat([mean_pool, att_pool, desc_in, cond.to(h_final.dtype)], dim=-1))

        fwd = F.softplus(self.fwd_head(g_feat))
        rev_raw = F.softplus(self.rev_head(g_feat))
        gate = torch.sigmoid(self.gate_head(g_feat))

        pre_bin = torch.round((precursor_mz - self.mz_min) / self.bin_width).long()
        bin_idx = torch.arange(self.n_bins, device=g_feat.device).unsqueeze(0)
        nl_idx = pre_bin.unsqueeze(1) - bin_idx
        valid = (nl_idx >= 0) & (nl_idx < self.n_bins)
        rev_aligned = torch.gather(rev_raw, 1, nl_idx.clamp(0, self.n_bins - 1)) * valid.float()

        max_valid_bin = torch.round((precursor_mz + 2.0 - self.mz_min) / self.bin_width).long().unsqueeze(1)
        phys_mask = (bin_idx <= max_valid_bin).float()

        pred = (gate * fwd + (1.0 - gate) * rev_aligned) * phys_mask
        return F.normalize(pred.float(), dim=-1, eps=1e-8)

    def compute_loss(
        self,
        pred_spec: torch.Tensor,
        target_spec: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        cos = torch.sum(pred_spec * target_spec, dim=-1)
        loss_cos = (1.0 - cos).mean()
        loss_l1 = pred_spec.abs().mean()
        return {
            "loss": loss_cos + 0.05 * loss_l1,
            "mean_cosine": cos.mean().detach(),
        }
