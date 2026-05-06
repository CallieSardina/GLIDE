"""
run_second_order.py
===================
Main training script for GLIDE (Graph-Level Invariant Decomposed Explanations).

Training is organised into three sequential phases:

  Phase 0 — GNN Pre-training  (N_STAGE0 epochs)
      Plain cross-entropy on the encoder + classifier.
      Warms up the encoder so the latent space is already meaningful
      before the Lie generators start training.

  Phase 1 — Factual Learning  (N_PHASE1 epochs)
      Trains the factual Lie-generator head (fact_gens) so that the
      factual orbit z' = exp(∑ t_i A_i^f) · z stays within the same-class
      manifold.  Seven loss terms enforce correctness, small orbit size,
      tangential alignment with the decision boundary, and algebra closure.

  Phase 2 — Counterfactual Learning  (N_PHASE2 epochs)
      Trains the counterfactual head (cf_gens) and the shared coefficient
      network.  The factual head is anchored via two penalty terms to prevent
      the coefficient network from degrading the factual path.

After training, post-hoc diagnostics are run:
  - Generator sparsity test (Fid− with only 1 generator)
  - Top-generator extraction
  - Latent-space trajectory plot
  - Full Fid+ / Fid− evaluation via SymmetryMetrics

Usage
-----
    DATASET=BA_2Motifs python run_second_order.py
    DATASET=NCI1       python run_second_order.py
    DATASET=PROTEINS   python run_second_order.py
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader

from SymmetryExplainableGNN import SymmetryExplainableGNN
from SymmetryMetrics import SymmetryMetrics, evaluate_full
from SymmetryReasoningLoss import compute_classification_margin
from LieRegularizationLoss import (
    compute_adjoint_loss,
    compute_lie_regularization,
    compute_orthogonality_loss,
)
from utils import (
    visualize_symmetry_space,
    visualize_symmetry_space_3pannel,
    plot_trajectory_probs,
    generate_reasoning_trajectory,
    test_generator_sparsity,
    extract_top_generators,
    visualize_generator_heatmap,
    analyze_feature_sensitivity,
    plot_generator_heatmaps,
    generate_counterfactual_targets,
)
from load_dataset import get_dataloader, get_dataset


# ============================================================
# Hyperparameter Configuration
# ============================================================

LAMBDA_LIE     = 0.2   # weight on Lie-algebra closure loss
LAMBDA_ORTHO   = 2.0   # weight on factual/CF orthogonality loss
LAMBDA_SPARSE  = 2.0   # weight on coefficient sparsity
GAMMA_STRICT   = 0.8   # safety margin threshold γ (Phase 1 factual margin)
LAMBDA_ADJOINT = 0.5   # weight on adjoint-invariance (subalgebra) loss

# Per-phase learning rates
LR_STAGE0 = 0.001   # Phase 0 encoder warmup
LR_PHASE1 = 0.001   # Phase 1 factual orbit learning
LR_PHASE2 = 0.002   # Phase 2 counterfactual learning (higher LR for CF head)

# Epoch counts
N_STAGE0 = 50    # encoder warmup epochs
N_PHASE1 = 300   # factual orbit learning epochs
N_PHASE2 = 100   # counterfactual learning epochs


# ============================================================
# Evaluation helpers
# ============================================================

def evaluate_reasoning(
    model,
    loader,
    device: torch.device,
    mode: str = 'factual',
):
    """
    Compute explanation fidelity and latent-space proximity.

    Parameters
    ----------
    model  : trained SymmetryExplainableGNN
    loader : torch_geometric DataLoader
    device : torch.device
    mode   : 'factual' | 'counterfactual'

    Returns
    -------
    fidelity  : float
        Factual mode   → fraction of samples where prediction is *preserved*.
        CF mode        → fraction of samples where prediction is *flipped*.
    proximity : float
        Mean L2 distance ||z' − z|| in latent space.
    """
    model.eval()

    all_preds_orig  = []
    all_preds_trans = []
    all_z_orig      = []
    all_z_trans     = []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)

            # Original (untransformed) predictions
            logits_orig = model(batch, mode='standard')
            preds_orig  = logits_orig.argmax(dim=1)
            z_orig      = model.encode(batch)

            if mode == 'counterfactual':
                # Flip the labels to generate counterfactual targets
                target_y = generate_counterfactual_targets(batch.y, model.num_classes)

                logits_trans, _, z_trans, _ = model(
                    batch, mode='counterfactual', target_y=target_y
                )
                preds_trans = logits_trans.argmax(dim=1)

                all_preds_orig.append(preds_orig)
                all_preds_trans.append(preds_trans)

            else:
                # Factual: use ground-truth label as target (preserve class)
                logits_trans, _, z_trans, _ = model(
                    batch, mode='factual', target_y=batch.y
                )
                preds_trans = logits_trans.argmax(dim=1)

            all_preds_orig.append(preds_orig)
            all_preds_trans.append(preds_trans)
            all_z_orig.append(z_orig)
            all_z_trans.append(z_trans)

    preds_orig  = torch.cat(all_preds_orig)
    preds_trans = torch.cat(all_preds_trans)
    z_orig      = torch.cat(all_z_orig)
    z_trans     = torch.cat(all_z_trans)

    if mode == 'factual':
        # Fidelity: prediction unchanged after factual orbit
        fidelity = (preds_orig == preds_trans).float().mean().item()

    if mode == 'counterfactual':
        # Fidelity: prediction flipped (original ≠ transformed) after CF orbit
        fidelity = (preds_orig != preds_trans).float().mean().item()

    # Proximity: mean L2 distance in latent space
    proximity = torch.norm(z_orig - z_trans, dim=1).mean().item()

    return fidelity, proximity


def check_reasoning_direction(model, graph, device: torch.device) -> None:
    """
    Quick sanity check: does the CF transformation successfully flip the label?

    Prints the original class probability and the target-class probability
    at the end of the counterfactual trajectory.

    Parameters
    ----------
    model  : trained SymmetryExplainableGNN
    graph  : single torch_geometric.data.Data object
    device : torch.device
    """
    model.eval()

    with torch.no_grad():
        batch = Batch.from_data_list([graph]).to(device)
        z_orig    = model.encode(batch)
        prob_orig = F.softmax(model.classifier(z_orig), dim=1)
        orig_class = prob_orig.argmax(dim=1).item()

        # Generate the trajectory toward the opposite class
        target_class = 1 - orig_class
        trajectory   = generate_reasoning_trajectory(model, graph, device, steps=5)
        prob_final   = trajectory[-1]['prob'][0][target_class].item()

    print(f"Original Class: {orig_class} (Prob: {prob_orig[0][orig_class]:.4f})")
    print(f"Target Class:   {target_class} (Prob: {prob_final:.4f})")

    if prob_final > 0.5:
        print("✅ Success: Symmetry transformation correctly flipped the label.")
    else:
        print("❌ Warning: Symmetry transformation failed to cross the boundary.")


# ============================================================
# Baseline degeneracy diagnostics (LieGAN / Augerino+)
# ============================================================

def diagnose_factual_degeneracy(generators_dict, aug, seg_model, test_loader, device):
    """
    Expose the two failure modes of LieGAN / Augerino+ for factual explanations.

    Metrics computed per method
    ---------------------------
    1. Top-generator weight fraction
       (→ 1.0 means one generator dominates trivially; Fid− is uninformative).
    2. Mean Frobenius norm of generators
       (→ 0 means near-zero generators; exp(tL) ≈ I regardless of t).
    3. Mean orbit radius ||exp(tL)z − z||
       (→ 0 means the transformation barely moves z; class preservation is trivial).
    4. ||exp(tL) − I||_F
       (→ 0 means the group element is near identity; the transform does nothing).

    Parameters
    ----------
    generators_dict : dict – LieGAN generator objects keyed by class index
    aug             : Augerino+ module
    seg_model       : SymmetryExplainableGNN – for encoding test batches
    test_loader     : DataLoader
    device          : torch.device

    Returns
    -------
    dict keyed by 'LieGAN' and 'Augerino+', each a dict of metric → float.
    """
    seg_model.eval()
    results = {}

    for name, (t_vec, Li) in [
        ("LieGAN",    _get_liegan_t_Li(generators_dict, device)),
        ("Augerino+", _get_augerino_t_Li(aug, device)),
    ]:
        orbit_radii  = []
        top_fracs    = []
        matrix_norms = []
        g_minus_I    = []   # ||exp(tL) − I||_F

        with torch.no_grad():
            for batch in test_loader:
                batch = batch.to(device)
                z     = seg_model.encode(batch)   # (B, d)
                B     = z.shape[0]

                # Broadcast shared t vector to batch size
                t    = t_vec.unsqueeze(0).expand(B, -1)   # (B, k)
                Li_b = Li                                  # (k, d, d)

                # 1. Coefficient concentration: fraction carried by the top generator
                t_abs   = torch.abs(t)
                top_val = t_abs.max(dim=1).values
                total   = t_abs.sum(dim=1).clamp(min=1e-8)
                top_fracs.append((top_val / total).mean().item())

                # 2. Generator norm: how large is Li in Frobenius sense?
                matrix_norms.append(
                    torch.norm(Li_b.view(Li_b.shape[0], -1), dim=1).mean().item()
                )

                # 3. Orbit radius: how far does exp(tL)·z move from z?
                L           = torch.einsum('bk,kij->bij', t, Li_b)
                g           = torch.matrix_exp(L)
                gz          = torch.einsum('bij,bj->bi', g, z)
                orbit_radii.append(torch.norm(gz - z, p=2, dim=1).mean().item())

                # 4. Distance of group element from identity: ||g − I||_F
                I = torch.eye(g.shape[-1], device=device).unsqueeze(0).expand_as(g)
                g_minus_I.append(
                    torch.norm(g - I, p='fro', dim=(-1, -2)).mean().item()
                )

        results[name] = {
            'top_generator_weight_frac': np.mean(top_fracs),
            'mean_Li_frobenius_norm':    np.mean(matrix_norms),
            'mean_orbit_radius':         np.mean(orbit_radii),
            'mean_||g - I||_F':          np.mean(g_minus_I),
        }

    return results


def _get_liegan_t_Li(generators_dict, device):
    """Extract shared t vector and generator matrices from a LieGAN class-0 generator."""
    gen = generators_dict[0]
    Li  = gen.getLi().detach()      # (k, d, d)
    t   = gen.coef.detach()         # (k,)
    return t.to(device), Li.to(device)


def _get_augerino_t_Li(aug, device):
    """Extract shared t vector and generator matrices from an Augerino+ module."""
    Li = aug.get_generators().detach()   # (k, d, d)
    t  = aug.mu.detach()                 # (k,)
    return t.to(device), Li.to(device)


def print_degeneracy_table(results: dict) -> None:
    """
    Pretty-print the degeneracy diagnostic table for LieGAN and Augerino+.

    Parameters
    ----------
    results : dict – output of diagnose_factual_degeneracy
    """
    print("\n" + "=" * 70)
    print(f"  {'Metric':<35} {'LieGAN':>14} {'Augerino+':>14}")
    print("-" * 70)

    keys = [
        ('top_generator_weight_frac', 'Top-generator weight fraction',
         '↑ near 1 = degenerate'),
        ('mean_Li_frobenius_norm',    'Mean ||Li||_F',
         '↓ near 0 = near-zero generator'),
        ('mean_orbit_radius',         'Mean orbit radius ||gz-z||',
         '↓ near 0 = near-identity'),
        ('mean_||g - I||_F',          'Mean ||exp(tL) - I||_F',
         '↓ near 0 = trivial transform'),
    ]

    for key, label, note in keys:
        v_lie = results['LieGAN'].get(key, float('nan'))
        v_aug = results['Augerino+'].get(key, float('nan'))
        print(f"  {label:<35} {v_lie:>14.4f} {v_aug:>14.4f}   {note}")

    print("=" * 70)
    print("\nInterpretation:")
    print("  top-generator weight ≈ 1.0 → Fid- is trivially high (one generator")
    print("  dominates; removing it = identity, so Fid+ collapses to 0)")
    print("  orbit radius ≈ 0           → transformation barely moves z;")
    print("  preserving class is uninformative (identity preserves everything)")


# ============================================================
# Inline training loss helpers (used in Phase 1)
# ============================================================

def tangent_alignment_loss(
    grad_y: torch.Tensor,
    z: torch.Tensor,
    generators: torch.Tensor,
) -> torch.Tensor:
    """
    Penalise generator directions that are not tangent to the class manifold.

    A generator A_i induces the tangent vector  v_i(z) = A_i · z  at point z.
    This loss minimises the squared alignment  (grad_y · v_i)^2, encouraging
    each orbit direction to be *perpendicular* to the classification gradient
    — i.e., parallel to the iso-probability surface (same-class manifold).

    Parameters
    ----------
    grad_y     : (B, d) – gradient of the correct-class score w.r.t. z
    z          : (B, d) – latent embeddings
    generators : (k, d, d) – generator matrices

    Returns
    -------
    torch.Tensor (scalar)
    """
    B = z.size(0)
    k = generators.size(0)

    # Broadcast generators over the batch
    A   = generators.unsqueeze(0).expand(B, -1, -1, -1)   # (B, k, d, d)
    # Tangent vectors: v_i(z) = A_i · z
    Az  = torch.einsum('bkij,bj->bki', A, z)              # (B, k, d)
    # Alignment of each tangent with the classification gradient
    alignment = torch.einsum('bki,bi->bk', Az, grad_y)    # (B, k)

    return (alignment ** 2).mean()


def delta_orthogonality_loss(
    z: torch.Tensor,
    z_f: torch.Tensor,
    grad_y: torch.Tensor,
) -> torch.Tensor:
    """
    Penalise orbit displacements (z' − z) that cross the decision boundary.

    Forces the orbit displacement Δz = z' − z to be perpendicular to the
    gradient of the classifier (∇_z score_y), which is normal to the
    iso-probability surface.  Any component of Δz along this normal
    crosses the boundary and is penalised.

    Parameters
    ----------
    z      : (B, d) – original latent embeddings
    z_f    : (B, d) – factually transformed embeddings
    grad_y : (B, d) – gradient of the correct-class score w.r.t. z

    Returns
    -------
    torch.Tensor (scalar)
    """
    delta     = z_f - z                                                   # (B, d)
    # Normalise the gradient to get the unit boundary-normal direction
    grad_norm = grad_y / (grad_y.norm(dim=1, keepdim=True) + 1e-8)       # (B, d)
    # Projection of Δz onto the boundary normal
    proj      = (delta * grad_norm).sum(dim=1, keepdim=True)             # (B, 1)

    return (proj ** 2).mean()


def generator_norm_loss(
    gens: torch.Tensor,
    target_norm: float = 1.0,
) -> torch.Tensor:
    """
    Pin each generator to unit Frobenius norm.

    Prevents generators from collapsing to zero (trivial transform) or from
    growing unboundedly (numerically unstable matrix exponential).

    Parameters
    ----------
    gens        : (k, d, d) – generator matrices
    target_norm : float – target Frobenius norm per generator

    Returns
    -------
    torch.Tensor (scalar) – mean squared deviation from target_norm
    """
    norms = torch.norm(gens.view(gens.shape[0], -1), dim=1)   # (k,)
    return ((norms - target_norm) ** 2).mean()


def orbit_displacement_loss(
    z: torch.Tensor,
    z_f: torch.Tensor,
    max_displacement: float = 1.0,
) -> torch.Tensor:
    """
    Hard ceiling on how far the factual orbit can travel from z.

    Activates (relu) only when the L2 displacement exceeds max_displacement,
    enforcing that the orbit stays in a local neighbourhood of the original
    embedding rather than wandering across the latent space.

    Parameters
    ----------
    z                : (B, d) – original embeddings
    z_f              : (B, d) – factually transformed embeddings
    max_displacement : float  – maximum allowed ||z' − z||

    Returns
    -------
    torch.Tensor (scalar) – mean violation above the displacement ceiling
    """
    dist = torch.norm(z_f - z, dim=1)              # (B,) per-sample distances
    return torch.relu(dist - max_displacement).mean()


# ============================================================
# Main training loop
# ============================================================

def train_final() -> None:
    """
    Execute the full three-phase GLIDE training procedure.

    Phase 0: GNN warmup (cross-entropy only, N_STAGE0 epochs)
    Phase 1: Factual orbit learning (7 loss terms, N_PHASE1 epochs)
    Phase 2: Counterfactual learning (anchored, N_PHASE2 epochs)

    Post-training: diagnostics + Fid+/Fid− final evaluation.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ------------------------------------------------------------------
    # Dataset setup
    # ------------------------------------------------------------------
    dataset_dir  = './datasets/'
    dataset_name = os.environ.get("DATASET", "BA_2Motifs")
    task         = None

    dataset = get_dataset(
        dataset_dir=dataset_dir,
        dataset_name=dataset_name,
        task=task,
    )

    input_dim  = dataset.num_node_features
    output_dim = int(dataset.num_classes)

    # Split: 80% train / 20% test
    dataloader  = get_dataloader(
        dataset, dataset_name, batch_size=32,
        data_split_ratio=[0.8, 0.0, 0.2],
    )
    train_loader = dataloader['train']
    test_loader  = dataloader['test']

    input_dim  = dataset.num_features
    num_classes = dataset.num_classes

    # ------------------------------------------------------------------
    # Model and optimiser
    # ------------------------------------------------------------------
    model     = SymmetryExplainableGNN(input_dim, 128, 64, num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR_STAGE0, weight_decay=5e-4)

    # Learning-rate scheduler: halve LR when loss plateaus
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=15, min_lr=1e-5
    )

    # ==================================================================
    # PHASE 0: GNN Pre-training
    # ==================================================================
    print("Phase 0: GNN Pre-training...")

    for epoch in range(100):   # short warmup run
        model.train()
        total_loss = 0
        correct    = 0

        for batch in train_loader:
            batch    = batch.to(device)
            optimizer.zero_grad()

            # Standard classification forward (no Lie generators)
            out      = model(batch)
            target_y = batch.y.view(-1).long()
            loss     = F.cross_entropy(out, target_y)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * batch.num_graphs
            pred        = out.argmax(dim=1)
            correct    += pred.eq(target_y).sum().item()

        print(
            f"Epoch {epoch} | "
            f"Loss: {total_loss / len(train_loader.dataset):.4f} | "
            f"Acc: {correct / len(train_loader.dataset):.4f}"
        )

    # ==================================================================
    # PHASE 1: Factual Orbit Learning
    # ==================================================================
    print("Phase 1: Factual Learning (Orbits)...")

    for epoch in range(30):
        for batch in train_loader:
            batch = batch.to(device)

            # Factual forward: z → z' using fact_gens
            logits_f, z, z_f, gens_f = model(batch, mode='factual', target_y=batch.y)

            # Enable gradient tracking on z for tangent/delta-orth losses
            z = z.requires_grad_(True)
            y = batch.y.view(-1).long()

            # ① Cross-entropy: the factual class must be preserved after orbit
            ce_loss = F.cross_entropy(logits_f, y)

            # ② Margin violation: orbit must stay safely away from the boundary
            margin_loss = torch.relu(
                GAMMA_STRICT - compute_classification_margin(logits_f, batch.y)
            ).mean()

            # ③ Generator norm pinned to 1: prevents near-zero or runaway generators
            gen_norm_loss = generator_norm_loss(gens_f, target_norm=1.0)

            # ④ Hard displacement ceiling: z' cannot travel > 1.0 from z
            disp_loss = orbit_displacement_loss(z, z_f, max_displacement=1.0)

            # ⑤ Tangent + delta-orthogonality: gradient-based alignment terms
            #    (require z.requires_grad=True and create_graph=True)
            y_score  = logits_f.gather(1, y.view(-1, 1)).sum()
            grad_y   = torch.autograd.grad(y_score, z, create_graph=True)[0]
            tan_loss        = tangent_alignment_loss(grad_y, z, gens_f)
            delta_orth_loss = delta_orthogonality_loss(z, z_f, grad_y.detach())

            # ⑥ Gated orbit: push orbit outward only when class is safe AND
            #    within the displacement budget (prevents trivial near-identity orbits)
            with torch.no_grad():
                class_preserved = (logits_f.argmax(dim=1) == y).float()
                margin          = compute_classification_margin(logits_f, batch.y)
                # Target displacement scales with how safely within the boundary we are
                orbit_target    = 0.3 * (margin / GAMMA_STRICT).clamp(0, 1)

            orbit_per_sample = torch.norm(z_f - z, dim=1)
            loss_orbit = (
                class_preserved * (orbit_target - orbit_per_sample).clamp(min=0)
            ).mean()

            # ⑦ Algebra structure: closure and Frobenius regularisation
            lie_loss     = compute_lie_regularization(gens_f)
            closure_loss = model.fact_gens.closure_loss()

            # --- Weighted sum of all Phase-1 losses ---
            total_loss = (
                5.0 * ce_loss          +   # dominant: class preservation
                2.0 * margin_loss      +
                5.0 * gen_norm_loss    +   # pins generator scale to 1
                3.0 * disp_loss        +   # hard ceiling on orbit size
                1.0 * delta_orth_loss  +
                0.5 * tan_loss         +
                1.0 * loss_orbit       +
                0.2 * lie_loss         +
                1.0 * closure_loss
            )

            optimizer.zero_grad()
            total_loss.backward()
            # Clip gradients to avoid unstable matrix-exp updates
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        # Logging every 10 epochs
        if epoch % 10 == 0:
            model.eval()
            with torch.no_grad():
                fid_neg, prox = evaluate_reasoning(model, test_loader, device, mode='factual')
                gen_norms     = torch.norm(gens_f.view(gens_f.shape[0], -1), dim=1)
            print(
                f"[P1] Epoch {epoch} | Fid-: {fid_neg:.4f} | "
                f"Proximity: {prox:.4f} | Gen norms: {gen_norms.tolist()}"
            )
            model.train()

    # ==================================================================
    # PHASE 2: Counterfactual Learning
    # ==================================================================
    print("Phase 2: Counterfactual Learning (with NSA Relaxation)...")

    # Pre-extract factual generators once (frozen anchor for Phase 2)
    model.eval()
    with torch.no_grad():
        fixed_batch    = next(iter(train_loader)).to(device)
        _, _, _, gens_f_fixed = model(fixed_batch, mode='factual', target_y=fixed_batch.y)
        gens_f_fixed   = gens_f_fixed.detach()   # stop gradient — factual head is frozen here

    # Phase 2 optimiser: only updates the CF head and the shared coef_net
    model.train()
    optimizer_cf = torch.optim.Adam(
        list(model.cf_gens.parameters()) + list(model.coef_net.parameters()),
        lr=LR_PHASE2,
    )

    for epoch in range(100):
        for batch in train_loader:
            batch    = batch.to(device)
            target_y = generate_counterfactual_targets(batch.y, model.num_classes)
            target_y = target_y.view(-1).long()
            y        = batch.y.view(-1).long()

            # CF forward: z → z_cf using cf_gens
            logits_cf, z, z_cf, gens_cf = model(
                batch, mode='counterfactual', target_y=target_y
            )

            # Also run factual forward to anchor the shared coef_net
            logits_f, _, z_f, _ = model(batch, mode='factual', target_y=batch.y)

            # ---- Counterfactual losses ----

            # Margin-based class-flip: target-class score must exceed other classes by ≥ 1.5
            labels        = batch.y.view(-1, 1).long()
            target_logits = logits_cf.gather(1, target_y.view(-1, 1))
            other_logits  = logits_cf.gather(1, labels)
            loss_margin_cf = torch.relu(1.5 - (target_logits - other_logits)).mean()

            # CE on factual branch — prevents coef_net from degrading factual path
            loss_ce_f = F.cross_entropy(logits_f, y)

            # Proximity: keep z_cf close to z (plausibility / minimal change)
            loss_proximity = F.mse_loss(z_cf, z.detach())

            # Entropy-based coefficient exploration (active only for first 50 epochs)
            # After epoch 50, hard-gate: only the argmax generator stays active
            target_emb = F.one_hot(target_y, num_classes=model.num_classes).float()
            t_cf       = model.coef_net(torch.cat([z.detach(), target_emb], dim=-1))
            if epoch > 50:
                # Hard sparsification: keep only the dominant generator per sample
                mask = torch.zeros_like(t_cf)
                mask.scatter_(1, t_cf.argmax(dim=1, keepdim=True), 1.0)
                t_cf = t_cf * mask

            t_probs      = F.softmax(t_cf, dim=-1)
            loss_entropy = -torch.mean(torch.sum(t_probs * torch.log(t_probs + 1e-6), dim=-1))

            # Generator norm regularisation (weight decay on U, V factors)
            U_params      = model.cf_gens.U
            V_params      = model.cf_gens.V
            loss_gen_norm = torch.norm(U_params) + torch.norm(V_params)

            # ---- Algebra structure losses ----
            loss_lie     = compute_lie_regularization(gens_cf)
            loss_ortho   = compute_orthogonality_loss(gens_f_fixed, gens_cf)
            loss_adjoint = compute_adjoint_loss(gens_f_fixed, gens_cf)

            # ---- Factual anchor losses (prevent coef_net from exploding the factual path) ----

            # 1. CE on factual logits — factual class must remain correct
            loss_factual_ce = F.cross_entropy(logits_f, y)

            # 2. Factual proximity — z_f must not drift far from z
            loss_factual_prox = F.mse_loss(z_f, z.detach())

            # 3. Coefficient magnitude clamp — small |t| keeps exp(tL) near identity
            fact_emb          = F.one_hot(y, num_classes=model.num_classes).float()
            t_f               = model.coef_net(torch.cat([z.detach(), fact_emb], dim=-1))
            loss_coef_magnitude = (t_f ** 2).mean()

            # ---- Weighted sum of all Phase-2 losses ----
            total_loss = (
                2.0  * loss_margin_cf       +   # CF class-flip margin
                5.0  * loss_proximity       +   # proximity to original
                0.5  * loss_gen_norm        +   # CF generator weight decay
                1.0  * loss_entropy         +   # coefficient exploration/sparsity
                LAMBDA_LIE    * loss_lie    +   # algebra closure
                LAMBDA_ORTHO  * loss_ortho  +   # factual/CF orthogonality
                0.3  * loss_adjoint         +   # subalgebra constraint
                # Factual path anchors
                5.0  * loss_factual_ce      +   # factual class preserved
                10.0 * loss_factual_prox    +   # z_f stays near z
                2.0  * loss_coef_magnitude      # |t| small → exp(tL) near identity
            )

            optimizer_cf.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer_cf.step()

        # Logging every 10 epochs
        if epoch % 10 == 0:
            model.eval()
            with torch.no_grad():
                f_fid,  f_prox  = evaluate_reasoning(model, test_loader, device, mode='factual')
                cf_fid, cf_prox = evaluate_reasoning(model, test_loader, device, mode='counterfactual')
            print(
                f"[P2] Epoch {epoch} | "
                f"Fid- fact: {f_fid:.4f} prox: {f_prox:.4f} | "
                f"Fid- cf: {cf_fid:.4f} prox: {cf_prox:.4f}"
            )
            model.train()

    # ==================================================================
    # Final Metrics
    # ==================================================================
    f_fid,  f_prox  = evaluate_reasoning(model, test_loader, device, mode='factual')
    cf_fid, cf_prox = evaluate_reasoning(model, test_loader, device, mode='counterfactual')

    print(f"Final Test - Factual Fidelity: {f_fid:.4f}, CF Fidelity: {cf_fid:.4f}")
    print(f"Final Test - Factual Proximity: {f_prox:.4f}, CF Proximity: {cf_prox:.4f}")

    # Latent-space visualisations
    visualize_symmetry_space(model, test_loader, device)
    visualize_symmetry_space_3pannel(model, test_loader, device, dataset_name)

    # ==================================================================
    # Post-Training Diagnostics
    # ==================================================================
    print("\n--- Symmetry-Theoretic Diagnostics ---")

    # 1. Sparsity test: can a single generator still flip the label?
    test_generator_sparsity(model, test_loader, device, top_k=1)

    # 2. Generator importance ranking across the test set
    sample_batch = next(iter(test_loader))
    extract_top_generators(model, sample_batch, device)

    # 3. Smooth reasoning trajectory for one test graph
    test_batch   = next(iter(test_loader))
    sample_graph = test_batch[0]   # extract the first graph from the batch

    trajectory = generate_reasoning_trajectory(model, sample_graph, device, steps=5)
    print(f"Trajectory analysis complete. Target Prob at final step: {trajectory[-1]['prob']}")
    plot_trajectory_probs(trajectory)

    # 4. Full Fid+ / Fid− evaluation table
    metrics = evaluate_full(model, test_loader, device)
    print("\n--- Final Model Performance & Explanation Quality ---")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":
    train_final()