"""
SymmetryExplainableGNN.py
=========================
Main GLIDE model: a graph neural network encoder coupled with two
Lie-generator explanation heads (factual and counterfactual).

Architecture overview
---------------------
                    ┌──────────────────────────────┐
  Graph data  ──►   │  GCNEncoder / GINEncoder      │  ──►  z  (latent)
                    └──────────────────────────────┘
                              │
                    ┌─────────┴──────────┐
                    │      coef_net       │  ──►  t  (generator coefficients)
                    └─────────┬──────────┘
                              │
              ┌───────────────┴───────────────┐
              │ fact_gens (LieGeneratorLayer)  │   mode='factual'
              │   z' = exp(∑ t_i A_i^f) · z   │
              └───────────────────────────────┘
              ┌───────────────────────────────┐
              │  cf_gens (LieGeneratorLayer)   │   mode='counterfactual'
              │  z_cf = exp(∑ t_i A_i^c) · z  │
              └───────────────────────────────┘
                              │
                    ┌─────────┴──────────┐
                    │     classifier      │  ──►  logits
                    └────────────────────┘

Encoder selection is controlled by the DATASET environment variable:
  - 'NCI1'     → GINEncoder (5 layers, hidden=64,  pool=add)
  - 'PROTEINS' → GINEncoder (4 layers, hidden=128, pool=mean)
  - default    → GCNEncoder (3 layers, hidden=64)
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GINConv, global_mean_pool, global_add_pool

from LieGenerator import LieGeneratorLayer


# ============================================================
# Dataset → encoder hyper-parameter registry
# ============================================================

# Maps dataset name → GINEncoder construction kwargs.
# Datasets not listed here fall back to the GCNEncoder default.
_ENCODER_CONFIGS = {
    'NCI1': dict(
        encoder='gin',
        n_layers=5,
        hidden_dim=64,
        pool='add',
        dropout=0.0,
    ),
    'PROTEINS': dict(
        encoder='gin',
        n_layers=4,
        hidden_dim=128,
        pool='mean',
        dropout=0.2,
    ),
    # Add new datasets here, e.g.:
    # 'MUTAG': dict(encoder='gin', n_layers=3, hidden_dim=64, pool='add', dropout=0.0),
}


# ============================================================
# GIN Encoder (used for NCI1, PROTEINS, etc.)
# ============================================================

class GINEncoder(nn.Module):
    """
    Graph Isomorphism Network (GIN) encoder with Jumping Knowledge readout.

    Uses JK-sum: the graph-level representation is formed by pooling at
    every layer and projecting the concatenation to latent_dim.  This
    captures multi-scale structural information and significantly outperforms
    a single-scale readout on NCI1 and PROTEINS.

    Parameters
    ----------
    input_dim  : int  – node-feature dimension
    hidden_dim : int  – width of intermediate GIN layers
    latent_dim : int  – output embedding dimension
    n_layers   : int  – number of GIN message-passing layers
    pool       : str  – 'add' (global_add_pool) or 'mean' (global_mean_pool)
    dropout    : float – dropout rate applied after each layer
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        latent_dim: int,
        n_layers: int   = 5,
        pool: str       = 'add',
        dropout: float  = 0.0,
    ):
        super().__init__()

        self.dropout = dropout

        # Build n_layers GIN convolutions with BatchNorm
        self.convs = nn.ModuleList()
        self.bns   = nn.ModuleList()

        # Layer dimensions: input → hidden → … → hidden → latent
        dims = [input_dim] + [hidden_dim] * (n_layers - 1) + [latent_dim]

        for i in range(n_layers):
            # Each GIN layer uses a 2-layer MLP with BN + ReLU in between
            mlp = nn.Sequential(
                nn.Linear(dims[i], dims[i + 1]),
                nn.BatchNorm1d(dims[i + 1]),
                nn.ReLU(),
                nn.Linear(dims[i + 1], dims[i + 1]),
            )
            self.convs.append(GINConv(mlp, train_eps=True))   # learnable ε
            self.bns.append(nn.BatchNorm1d(dims[i + 1]))

        # Graph-level pooling function
        self.pool_fn = global_add_pool if pool == 'add' else global_mean_pool

        # JK-sum projection: concatenation of all layer pool outputs → latent_dim
        # Each layer i outputs dims[i+1]-dimensional graph vectors, sum = jk_input_dim
        jk_input_dim = sum(dims[1:])
        self.jk_proj = nn.Linear(jk_input_dim, latent_dim)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        x          : (num_nodes, input_dim)  – node features
        edge_index : (2, num_edges)          – COO edge list
        batch      : (num_nodes,)            – batch assignment vector

        Returns
        -------
        torch.Tensor of shape (batch_size, latent_dim)
        """
        pooled = []   # graph-level representations from each layer

        for conv, bn in zip(self.convs, self.bns):
            x = bn(conv(x, edge_index))                                  # GIN + BN
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
            pooled.append(self.pool_fn(x, batch))   # (B, dim_i) — pool this layer

        # JK-sum: concatenate all layer poolings, then project
        return self.jk_proj(torch.cat(pooled, dim=1))   # (B, latent_dim)


# ============================================================
# GCN Encoder (default for BA_2Motifs and unlisted datasets)
# ============================================================

class GCNEncoder(nn.Module):
    """
    Three-layer GCN encoder with residual connection and global mean pooling.

    Architecture:
        h1 = ReLU(BN(GCN1(x)))
        h2 = ReLU(BN(GCN2(h1)))
        h3 = ReLU(BN(GCN3(h2)))
        h  = Dropout(h1 + h3)           ← skip connection: layer 1 → layer 3
        z  = Linear(GlobalMeanPool(h))

    Parameters
    ----------
    input_dim  : int   – node-feature dimension
    hidden_dim : int   – width of all GCN layers
    latent_dim : int   – output embedding dimension
    dropout    : float – dropout rate
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        latent_dim: int,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.conv1 = GCNConv(input_dim,  hidden_dim)
        self.bn1   = nn.BatchNorm1d(hidden_dim)

        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.bn2   = nn.BatchNorm1d(hidden_dim)

        self.conv3 = GCNConv(hidden_dim, hidden_dim)
        self.bn3   = nn.BatchNorm1d(hidden_dim)

        self.dropout = nn.Dropout(dropout)

        # Project the pooled hidden representation to the latent space
        self.proj = nn.Linear(hidden_dim, latent_dim)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        x          : (num_nodes, input_dim)
        edge_index : (2, num_edges)
        batch      : (num_nodes,)

        Returns
        -------
        torch.Tensor of shape (batch_size, latent_dim)
        """
        h1 = F.relu(self.bn1(self.conv1(x,  edge_index)))   # layer 1
        h2 = F.relu(self.bn2(self.conv2(h1, edge_index)))   # layer 2
        h3 = F.relu(self.bn3(self.conv3(h2, edge_index)))   # layer 3

        # Skip connection h1 + h3 — enriches the representation with
        # both local (layer-1) and global (layer-3) structural info
        h = self.dropout(h1 + h3)

        # Global mean pooling: (num_nodes, d) → (batch_size, d)
        return self.proj(global_mean_pool(h, batch))


# ============================================================
# SymmetryExplainableGNN — Main GLIDE Model
# ============================================================

class SymmetryExplainableGNN(nn.Module):
    """
    Symmetry-Explainable Graph Neural Network (GLIDE).

    Combines a graph encoder with two Lie-algebra explanation heads:
      - fact_gens  : factual head  — orbit stays within the same class
      - cf_gens    : counterfactual head — trajectory crosses the boundary

    The coefficient network (coef_net) maps a (latent, target-class) pair
    to the per-generator scalar coefficients t that parameterise how far
    along each generator direction the group action travels.

    Parameters
    ----------
    in_channels  : int   – input node-feature dimension
    hidden_dim   : int   – encoder hidden width (used by GCNEncoder)
    latent_dim   : int   – graph embedding dimension d
    num_classes  : int   – number of output classes
    dropout      : float – dropout rate (used by GCNEncoder)
    """

    def __init__(
        self,
        in_channels: int,
        hidden_dim: int  = 64,
        latent_dim: int  = 32,
        num_classes: int = 2,
        dropout: float   = 0.1,
    ):
        super().__init__()

        self.num_classes = num_classes

        # ------------------------------------------------------------------
        # Encoder selection: determined by DATASET environment variable.
        # Falls back to GCNEncoder for datasets not in _ENCODER_CONFIGS.
        # ------------------------------------------------------------------
        dataset = os.environ.get("DATASET", "BA_2Motifs")
        cfg     = _ENCODER_CONFIGS.get(dataset, None)

        if cfg is not None and cfg['encoder'] == 'gin':
            # Use the GIN encoder for datasets with explicit config
            self.encoder = GINEncoder(
                input_dim  = in_channels,
                hidden_dim = cfg['hidden_dim'],
                latent_dim = latent_dim,
                n_layers   = cfg['n_layers'],
                pool       = cfg['pool'],
                dropout    = cfg['dropout'],
            )
        else:
            # Default: GCN encoder (used for BA_2Motifs and others)
            self.encoder = GCNEncoder(
                input_dim  = in_channels,
                hidden_dim = hidden_dim,
                latent_dim = latent_dim,
                dropout    = dropout,
            )

        # ------------------------------------------------------------------
        # Linear classifier: maps latent embedding → class logits
        # ------------------------------------------------------------------
        self.classifier = nn.Linear(latent_dim, num_classes)

        # ------------------------------------------------------------------
        # Lie generator heads (second-order, low-rank factorisation)
        #
        # fact_gens : factual generators  — A_i^f   (class-preserving directions)
        # cf_gens   : counterfactual generators — A_i^c (class-flipping directions)
        #
        # Both heads use 4 generators (k=4); the coefficient network selects
        # and weights them per sample.
        # ------------------------------------------------------------------
        self.fact_gens = LieGeneratorLayer(latent_dim, num_generators=4)
        self.cf_gens   = LieGeneratorLayer(latent_dim, num_generators=4)

        # ------------------------------------------------------------------
        # Coefficient network: maps (z, one-hot target class) → t ∈ R^k
        #
        # The input dimension is latent_dim + num_classes.
        # The output t gives the scalar weights for each generator:
        #   z' = exp( sum_i  t_i * A_i ) · z
        # ------------------------------------------------------------------
        self.coef_net = nn.Sequential(
            nn.Linear(latent_dim + num_classes, 64),
            nn.ReLU(),
            nn.Linear(64, 4),   # 4 = num_generators (must match both heads)
        )

    # ------------------------------------------------------------------
    # Encoder helper
    # ------------------------------------------------------------------

    def encode(self, data) -> torch.Tensor:
        """
        Encode a batched graph into latent embeddings.

        Parameters
        ----------
        data : torch_geometric.data.Batch

        Returns
        -------
        torch.Tensor of shape (batch_size, latent_dim)
        """
        return self.encoder(data.x, data.edge_index, data.batch)

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def forward(self, data, mode: str = 'standard', target_y=None):
        """
        Forward pass supporting three operational modes.

        Parameters
        ----------
        data      : torch_geometric.data.Batch – input graph batch
        mode      : str
            'standard'       – plain classification (no explanation head)
            'factual'        – apply factual Lie-generator orbit
            'counterfactual' – apply counterfactual Lie-generator trajectory
        target_y  : torch.Tensor or None
            (batch_size,) target class indices.  If None and mode ≠ 'standard',
            the ground-truth batch.y is used as the target.

        Returns
        -------
        mode='standard':
            logits  (batch_size, num_classes)

        mode='factual' or 'counterfactual':
            logits   (batch_size, num_classes) – classifier output on z'
            z        (batch_size, latent_dim)  – original embedding
            z_prime  (batch_size, latent_dim)  – transformed embedding
            gens     (num_generators, d, d)    – generator matrices used
        """
        # Encode the graph into a latent representation
        z = self.encode(data)

        # --- Standard classification (no explanation transformation) ---
        if mode == 'standard':
            return self.classifier(z)

        # --- Build one-hot target embedding for the coefficient network ---
        if target_y is not None:
            t_y        = target_y.view(-1).long()
            target_emb = F.one_hot(t_y, num_classes=self.num_classes).float()
        else:
            # Default: use ground-truth labels as the target
            target_emb = F.one_hot(
                data.y.view(-1).long(),
                num_classes=self.num_classes,
            ).float()

        # Compute per-sample generator coefficients t ∈ R^k
        t = self.coef_net(torch.cat([z, target_emb], dim=-1))   # (B, k)

        # --- Apply the appropriate Lie-generator head ---
        if mode == 'factual':
            # Factual orbit: stay within the same-class manifold
            z_p, gens = self.fact_gens(z, t)
        else:
            # Counterfactual trajectory: cross to the target-class manifold
            z_p, gens = self.cf_gens(z, t)

        # Classify the transformed embedding
        logits = self.classifier(z_p)

        return logits, z, z_p, gens