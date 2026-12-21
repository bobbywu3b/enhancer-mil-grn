"""PyTorch Attention-MIL and Mean-Pool MIL models over candidate cis-regulatory peaks."""
from __future__ import annotations

import torch
import torch.nn as nn


class EnhancerAttentionMIL(nn.Module):
    """Gated Attention Multiple-Instance Learning (Ilse et al., ICML 2018) over ATAC peaks.

    For each (TF, target_gene) bag of M candidate cis-regulatory peaks within +/-250 kb:
      1. Encodes each peak feature vector x_k -> h_k.
      2. Computes gated attention weights alpha_k over valid peaks (masked softmax).
      3. Pools peak embeddings z_bag = sum_k alpha_k * h_k.
      4. Concatenates z_bag with (TF, gene) pair-level context features and predicts:
         - edge_logit: probability that the TF causally regulates the target gene
         - sign_logit: probability that the regulation is activating (+1) vs repressing (-1)
    """

    def __init__(
        self,
        peak_dim: int,
        pair_dim: int,
        hidden_dim: int = 64,
        attn_dim: int = 32,
        dropout: float = 0.2,
        pooling: str = "gated_attention",
    ) -> None:
        super().__init__()
        if pooling not in {"gated_attention", "mean", "max"}:
            raise ValueError(f"Unsupported pooling: {pooling}")
        self.pooling = pooling

        self.peak_encoder = nn.Sequential(
            nn.Linear(peak_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        # Gated attention branch (Ilse et al., 2018)
        self.attn_V = nn.Linear(hidden_dim, attn_dim)
        self.attn_U = nn.Linear(hidden_dim, attn_dim)
        self.attn_w = nn.Linear(attn_dim, 1)

        self.pair_encoder = nn.Sequential(
            nn.Linear(pair_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        fused_dim = hidden_dim + (hidden_dim // 2)
        self.head_shared = nn.Sequential(
            nn.Linear(fused_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.edge_head = nn.Linear(hidden_dim, 1)
        self.sign_head = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        peak_x: torch.Tensor,
        peak_mask: torch.Tensor,
        pair_x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            peak_x:    (B, M, peak_dim) padded peak features
            peak_mask: (B, M) boolean mask (True = valid peak, False = padding)
            pair_x:    (B, pair_dim) pair-level context features

        Returns:
            edge_logit: (B,)
            sign_logit: (B,)
            attn_weights: (B, M) normalized peak weights (0 on padding)
        """
        h = self.peak_encoder(peak_x)  # (B, M, H)
        valid_counts = peak_mask.sum(dim=1, keepdim=True).clamp(min=1)  # (B, 1)

        if self.pooling == "gated_attention":
            gated = torch.tanh(self.attn_V(h)) * torch.sigmoid(self.attn_U(h))
            scores = self.attn_w(gated).squeeze(-1)  # (B, M)
            scores = scores.masked_fill(~peak_mask, -1e9)
            attn = torch.softmax(scores, dim=-1)
            # Zero out rows that had 0 valid peaks (safety guard)
            has_any = peak_mask.any(dim=1, keepdim=True)
            attn = torch.where(has_any, attn, torch.zeros_like(attn))
            z_bag = torch.bmm(attn.unsqueeze(1), h).squeeze(1)  # (B, H)
        elif self.pooling == "mean":
            attn = peak_mask.float() / valid_counts.float()
            z_bag = torch.bmm(attn.unsqueeze(1), h).squeeze(1)
        else:  # max
            h_masked = h.masked_fill(~peak_mask.unsqueeze(-1), -1e9)
            z_bag = h_masked.max(dim=1).values
            has_any = peak_mask.any(dim=1, keepdim=True)
            z_bag = torch.where(has_any, z_bag, torch.zeros_like(z_bag))
            attn = peak_mask.float() / valid_counts.float()

        z_pair = self.pair_encoder(pair_x)
        fused = self.head_shared(torch.cat([z_bag, z_pair], dim=-1))
        edge_logit = self.edge_head(fused).squeeze(-1)
        sign_logit = self.sign_head(fused).squeeze(-1)
        return edge_logit, sign_logit, attn
