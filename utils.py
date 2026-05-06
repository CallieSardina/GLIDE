"""
utils.py
========
Visualisation and diagnostic utility functions for GLIDE.

Sections
--------
1. Data utilities
     generate_counterfactual_targets : produce class-flipped target labels

2. Latent-space visualisation
     visualize_symmetry_space          : t-SNE of orig / factual / CF embeddings
     visualize_symmetry_space_3pannel  : three-panel figure with decision boundary
     visualize_symmetry_space_total    : PCA variant with angle metric

3. Generator diagnostics
     extract_top_generators      : rank generators by mean absolute coefficient
     visualize_generator_heatmap : heatmap of a single generator matrix A_i
     plot_generator_heatmaps     : side-by-side factual vs CF generator heatmaps

4. Explanation analysis
     generate_reasoning_trajectory : smooth latent-space path z → z_cf
     plot_trajectory_probs         : plot target-class probability along trajectory
     test_generator_sparsity       : CF fidelity with only the top-k generators
     map_subgraph_importance       : per-node impact on the CF transformation

5. Feature sensitivity
     analyze_feature_sensitivity   : gradient-based node-feature attribution
"""

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from torch_geometric.nn import GCNConv, global_mean_pool
from torch_geometric.data import Batch
from sklearn.linear_model import LogisticRegression


# ============================================================
# 1. Data Utilities
# ============================================================

def generate_counterfactual_targets(
    y: torch.Tensor,
    num_classes: int,
) -> torch.Tensor:
    """
    Generate a batch of counterfactual target labels, guaranteed to differ from y.

    For binary classification this is simply  1 − y.  For multiclass,
    a random class is sampled uniformly and then shifted by +1 (mod C)
    if it happens to equal the original.

    Parameters
    ----------
    y           : (B,) – original ground-truth labels
    num_classes : int   – total number of classes C

    Returns
    -------
    torch.Tensor of shape (B,) – target labels ≠ y  (element-wise)
    """
    # Sample random target classes uniformly in [0, C)
    target = torch.randint(0, num_classes, y.shape, device=y.device)

    # If any sampled target equals the original, shift it by 1 (mod C)
    mask          = target == y
    target[mask]  = (target[mask] + 1) % num_classes

    return target


# ============================================================
# 2. Latent-Space Visualisation
# ============================================================

def visualize_symmetry_space(model, loader, device) -> None:
    """
    Two-dimensional t-SNE plot of original, factual, and counterfactual embeddings.

    Saves the figure to 'vis.png'.

    Parameters
    ----------
    model  : trained SymmetryExplainableGNN
    loader : torch_geometric DataLoader (test split)
    device : torch.device
    """
    model.eval()
    orig, fact, cf, labels = [], [], [], []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)

            # Original latent embedding
            z = model.encode(batch)

            # Factual orbit: target = ground-truth label (preserve class)
            _, _, z_f, _ = model(batch, mode='factual', target_y=batch.y)

            # Counterfactual trajectory: target = opposite class
            target_y = 1 - batch.y
            _, _, z_cf, _ = model(batch, mode='counterfactual', target_y=target_y)

            orig.append(z.cpu())
            fact.append(z_f.cpu())
            cf.append(z_cf.cpu())
            labels.append(batch.y.cpu())

    # Concatenate across all batches
    orig   = torch.cat(orig)
    fact   = torch.cat(fact)
    cf     = torch.cat(cf)
    labels = torch.cat(labels)

    # t-SNE projection of all three embedding sets simultaneously (consistent axes)
    all_z = torch.cat([orig, fact, cf]).numpy()
    z_2d  = TSNE(n_components=2, perplexity=10).fit_transform(all_z)

    n      = orig.shape[0]
    z_orig = z_2d[:n]
    z_fact = z_2d[n:2 * n]
    z_cf   = z_2d[2 * n:]

    labels_np = labels.numpy().reshape(-1)
    colors    = {0: 'blue', 1: 'orange'}

    plt.figure(figsize=(10, 7))

    for cls in np.unique(labels_np):
        idx = (labels_np == cls)

        # Original points
        plt.scatter(z_orig[idx, 0], z_orig[idx, 1],
                    c=colors[cls], label=f'Orig {cls}', alpha=0.6, marker='o')
        # Factual orbit endpoints
        plt.scatter(z_fact[idx, 0], z_fact[idx, 1],
                    c=colors[cls], label=f'Fact {cls}', alpha=0.4, marker='x')
        # Counterfactual trajectory endpoints
        plt.scatter(z_cf[idx, 0], z_cf[idx, 1],
                    c=colors[cls], label=f'CF {cls}', alpha=0.4, marker='v')

    # Draw displacement arrows between original and each transformed point
    for i in range(n):
        # Gray: factual orbit (should stay near original)
        plt.plot([z_orig[i, 0], z_fact[i, 0]],
                 [z_orig[i, 1], z_fact[i, 1]], c='gray', alpha=0.2)
        # Red: counterfactual trajectory (should cross the boundary)
        plt.plot([z_orig[i, 0], z_cf[i, 0]],
                 [z_orig[i, 1], z_cf[i, 1]], c='red', alpha=0.2)

    plt.legend()
    plt.title("Symmetry-Theoretic Latent Space")
    plt.savefig("vis.png")
    plt.close()


def visualize_symmetry_space_3pannel(model, loader, device, dataset) -> None:
    """
    Three-panel t-SNE figure with a logistic-regression decision boundary overlay.

    Panels:
      (a) Original embeddings only
      (b) Original + factual orbits + decision boundary
      (c) Original + factual + counterfactual flows

    Saves to 'symmetry_3panel_{dataset}.png'.

    Parameters
    ----------
    model   : trained SymmetryExplainableGNN
    loader  : torch_geometric DataLoader
    device  : torch.device
    dataset : str – dataset name used in the output filename
    """
    model.eval()
    orig, fact, cf, labels = [], [], [], []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)

            z = model.encode(batch)
            _, _, z_f,  _ = model(batch, mode='factual', target_y=batch.y)
            target_y = 1 - batch.y
            _, _, z_cf, _ = model(batch, mode='counterfactual', target_y=target_y)

            orig.append(z.cpu())
            fact.append(z_f.cpu())
            cf.append(z_cf.cpu())
            labels.append(batch.y.cpu())

    orig   = torch.cat(orig)
    fact   = torch.cat(fact)
    cf     = torch.cat(cf)
    labels = torch.cat(labels).view(-1)

    # --- t-SNE projection (all embedding types jointly for consistent axes) ---
    all_z = torch.cat([orig, fact, cf]).numpy()
    z_2d  = TSNE(n_components=2, perplexity=10, init="pca").fit_transform(all_z)

    n        = orig.shape[0]
    z_orig   = z_2d[:n]
    z_fact   = z_2d[n:2 * n]
    z_cf     = z_2d[2 * n:]
    labels_np = labels.numpy()

    # --- Fit a 2-D logistic decision boundary on the t-SNE coordinates ---
    clf = LogisticRegression()
    clf.fit(z_orig, labels_np)

    # Grid for boundary shading
    x_min, x_max = z_2d[:, 0].min() - 1, z_2d[:, 0].max() + 1
    y_min, y_max = z_2d[:, 1].min() - 1, z_2d[:, 1].max() + 1
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 200),
        np.linspace(y_min, y_max, 200),
    )
    Z = clf.predict_proba(np.c_[xx.ravel(), yy.ravel()])[:, 1].reshape(xx.shape)

    colors = {0: 'blue', 1: 'orange'}
    fig, axes = plt.subplots(1, 3, figsize=(21, 6))

    # ---- Panel (a): Original embeddings only ----
    ax = axes[0]
    ax.contourf(xx, yy, Z, levels=20, cmap="coolwarm", alpha=0.3)
    ax.contour(xx, yy, Z, levels=[0.5], colors="black", linewidths=1)
    for cls in np.unique(labels_np):
        idx = labels_np == cls
        ax.scatter(z_orig[idx, 0], z_orig[idx, 1],
                   c=colors[cls], alpha=0.7, label=f"Class {cls}")
    ax.set_title("(a) Original Latent Space")
    ax.legend()

    # ---- Panel (b): Original + factual orbits ----
    ax = axes[1]
    ax.contourf(xx, yy, Z, levels=20, cmap="coolwarm", alpha=0.3)
    ax.contour(xx, yy, Z, levels=[0.5], colors="black", linewidths=1)
    for cls in np.unique(labels_np):
        idx = labels_np == cls
        ax.scatter(z_orig[idx, 0], z_orig[idx, 1], c=colors[cls], alpha=0.7)
        ax.scatter(z_fact[idx, 0], z_fact[idx, 1], c=colors[cls], alpha=0.4, marker='x')
        # Gray lines: factual displacement (should be short and stay on same side)
        for i in np.where(idx)[0]:
            ax.plot([z_orig[i, 0], z_fact[i, 0]],
                    [z_orig[i, 1], z_fact[i, 1]], c='gray', alpha=0.3)
    ax.set_title("+ (b) Factual Orbits + Decision Boundary")

    # ---- Panel (c): Original + factual + counterfactual ----
    ax = axes[2]
    ax.contourf(xx, yy, Z, levels=20, cmap="coolwarm", alpha=0.3)
    ax.contour(xx, yy, Z, levels=[0.5], colors="black", linewidths=1)
    for cls in np.unique(labels_np):
        idx = labels_np == cls
        ax.scatter(z_orig[idx, 0], z_orig[idx, 1], c=colors[cls], alpha=0.7)
        ax.scatter(z_fact[idx, 0], z_fact[idx, 1], c=colors[cls], alpha=0.4, marker='x')
        ax.scatter(z_cf[idx, 0],   z_cf[idx, 1],   c=colors[cls], alpha=0.4, marker='v')
        for i in np.where(idx)[0]:
            # Gray: factual orbit
            ax.plot([z_orig[i, 0], z_fact[i, 0]],
                    [z_orig[i, 1], z_fact[i, 1]], c='gray', alpha=0.3)
            # Red: counterfactual trajectory (should cross the boundary)
            ax.plot([z_orig[i, 0], z_cf[i, 0]],
                    [z_orig[i, 1], z_cf[i, 1]], c='red', alpha=0.3)
    ax.set_title("(c) + Counterfactual Flows")

    plt.tight_layout()
    plt.savefig(f"symmetry_3panel_{dataset}.png", dpi=300)
    plt.close()


def visualize_symmetry_space_total(model, loader, device) -> None:
    """
    PCA-based latent space plot with angle metric between CF direction and
    the decision-boundary normal.

    Trains an MLP classifier on PCA-projected embeddings to approximate the
    decision boundary, then measures how well the counterfactual displacements
    are aligned with the boundary-crossing direction.

    Saves to 'symmetry_pca.png'.

    Parameters
    ----------
    model  : trained SymmetryExplainableGNN
    loader : torch_geometric DataLoader
    device : torch.device
    """
    from sklearn.decomposition import PCA
    from sklearn.neural_network import MLPClassifier

    model.eval()
    orig, fact, cf, labels = [], [], [], []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            z = model.encode(batch)
            _, _, z_f,  _ = model(batch, mode='factual', target_y=batch.y)
            target_y = 1 - batch.y
            _, _, z_cf, _ = model(batch, mode='counterfactual', target_y=target_y)

            orig.append(z.cpu())
            fact.append(z_f.cpu())
            cf.append(z_cf.cpu())
            labels.append(batch.y.cpu())

    orig   = torch.cat(orig)
    fact   = torch.cat(fact)
    cf     = torch.cat(cf)
    labels = torch.cat(labels)

    labels_np = labels.numpy().reshape(-1)
    n         = orig.shape[0]

    # PCA projection of all three embedding sets (shared axes)
    all_z = torch.cat([orig, fact, cf]).numpy()
    z_2d  = PCA(n_components=2).fit_transform(all_z)

    z_orig = z_2d[:n]
    z_fact = z_2d[n:2 * n]
    z_cf   = z_2d[2 * n:]

    # Fit an MLP boundary on PCA embeddings
    clf = MLPClassifier(hidden_layer_sizes=(64, 64), max_iter=1000)
    clf.fit(z_orig, labels_np)

    # Grid for boundary contour
    x_min, x_max = z_2d[:, 0].min() - 1, z_2d[:, 0].max() + 1
    y_min, y_max = z_2d[:, 1].min() - 1, z_2d[:, 1].max() + 1
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 200),
        np.linspace(y_min, y_max, 200),
    )
    Z = clf.predict_proba(np.c_[xx.ravel(), yy.ravel()])[:, 1].reshape(xx.shape)

    # --- Angle metric: alignment of CF displacement with boundary normal ---
    def compute_normal(x, eps=1e-2):
        """Finite-difference approximation of the classifier gradient at x."""
        dx = np.array([eps, 0])
        dy = np.array([0, eps])
        grad = np.array([
            (clf.predict_proba([x + dx])[0, 1] - clf.predict_proba([x - dx])[0, 1]) / (2 * eps),
            (clf.predict_proba([x + dy])[0, 1] - clf.predict_proba([x - dy])[0, 1]) / (2 * eps),
        ])
        return grad

    angles = []
    for i in range(n):
        z0   = z_orig[i]
        zc   = z_cf[i]
        v_cf = zc - z0
        normal = compute_normal(z0)

        if np.linalg.norm(normal) < 1e-6 or np.linalg.norm(v_cf) < 1e-6:
            continue   # skip degenerate points

        normal   /= np.linalg.norm(normal)
        cos_theta = np.dot(v_cf, normal) / (np.linalg.norm(v_cf) + 1e-8)
        angle     = np.arccos(np.clip(cos_theta, -1, 1))
        angles.append(angle)

    print(f"[PCA] Avg CF angle to boundary normal (rad): {np.mean(angles):.3f}")

    # --- Plot ---
    plt.figure(figsize=(10, 7))
    plt.contourf(xx, yy, Z, levels=20, alpha=0.2, cmap='coolwarm')
    plt.contour(xx, yy, Z, levels=[0.5], colors='black', linewidths=2)

    colors = {0: 'blue', 1: 'orange'}

    for cls in np.unique(labels_np):
        idx = (labels_np == cls)
        plt.scatter(z_orig[idx, 0], z_orig[idx, 1],
                    c=colors[cls], marker='o', alpha=0.7, label=f'Original (Class {cls})')
        plt.scatter(z_fact[idx, 0], z_fact[idx, 1],
                    c=colors[cls], marker='x', alpha=0.6, label=f'Factual (Class {cls})')
        plt.scatter(z_cf[idx, 0], z_cf[idx, 1],
                    c=colors[cls], marker='^', alpha=0.6, label=f'Counterfactual (Class {cls})')

    for i in range(n):
        plt.plot([z_orig[i, 0], z_fact[i, 0]],
                 [z_orig[i, 1], z_fact[i, 1]], c='gray', alpha=0.3)
        plt.plot([z_orig[i, 0], z_cf[i, 0]],
                 [z_orig[i, 1], z_cf[i, 1]], c='red', alpha=0.3)

    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.title("PCA Latent Geometry of Factual and Counterfactual Explanations")
    plt.tight_layout()
    plt.savefig("symmetry_pca.png", dpi=300)
    plt.close()


# ============================================================
# 3. Generator Diagnostics
# ============================================================

def extract_top_generators(model, batch, device) -> torch.Tensor:
    """
    Rank all counterfactual generators by their mean absolute coefficient.

    Runs a forward pass for counterfactual targets and averages |t_k| over
    the batch to obtain a per-generator importance score.

    Parameters
    ----------
    model  : trained SymmetryExplainableGNN
    batch  : torch_geometric.data.Batch
    device : torch.device

    Returns
    -------
    torch.Tensor of shape (num_generators,) – mean |t_k| per generator
    """
    model.eval()

    with torch.no_grad():
        batch    = batch.to(device)
        target_y = (1 - batch.y).view(-1).long()

        # Encode and compute generator coefficients
        z          = model.encode(batch)
        target_emb = F.one_hot(target_y, num_classes=model.num_classes).float()
        t          = model.coef_net(torch.cat([z, target_emb], dim=-1))   # (B, k)

        # Average absolute coefficient across the batch → generator importance
        importance = torch.mean(torch.abs(t), dim=0)   # (k,)

    print("--- Generator Importance (Counterfactual) ---")
    for i, val in enumerate(importance):
        print(f"Generator A_{i}: Importance = {val.item():.4f}")

    return importance


def visualize_generator_heatmap(model, gen_idx: int = 0) -> None:
    """
    Heatmap of a single counterfactual Lie generator matrix  A = U @ V^T.

    Saves to 'heatmap.png'.

    Parameters
    ----------
    model   : trained SymmetryExplainableGNN
    gen_idx : int – which generator to visualise (index into cf_gens)
    """
    model.eval()

    with torch.no_grad():
        # Reconstruct the full matrix from its low-rank factors
        U = model.cf_gens.U[gen_idx]             # (d, rank)
        V = model.cf_gens.V[gen_idx]             # (d, rank)
        A = torch.matmul(U, V.t()).cpu().numpy() # (d, d)

    plt.figure(figsize=(8, 6))
    sns.heatmap(A, cmap='RdBu_r', center=0)
    plt.title(f"Lie Generator Matrix A_{gen_idx} (The 'Reasoning' Operator)")
    plt.xlabel("Latent Dimensions")
    plt.ylabel("Latent Dimensions")
    plt.savefig("heatmap.png")
    plt.close()


def plot_generator_heatmaps(model) -> None:
    """
    Side-by-side heatmaps of the first factual and counterfactual generator.

    Useful for visually verifying that the two generator families encode
    different (ideally orthogonal) directions in latent space.

    Saves to 'generator_heatmaps.png'.

    Parameters
    ----------
    model : trained SymmetryExplainableGNN
    """
    print("\n--- Visualizing Factual vs Counterfactual Generators ---")
    model.eval()

    try:
        # Reconstruct both generator-0 matrices from their low-rank factors
        cf_matrix = (model.cf_gens.U[0] @ model.cf_gens.V[0].t()).detach().cpu().numpy()
        f_matrix  = (model.fact_gens.U[0] @ model.fact_gens.V[0].t()).detach().cpu().numpy()

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # Factual generator heatmap
        sns.heatmap(f_matrix, cmap="coolwarm", center=0, ax=axes[0])
        axes[0].set_title("Factual Generator Matrix ($A_{f,0}$)\nMaintains Classification")
        axes[0].set_xlabel("Latent Dim")
        axes[0].set_ylabel("Latent Dim")

        # Counterfactual generator heatmap
        sns.heatmap(cf_matrix, cmap="coolwarm", center=0, ax=axes[1])
        axes[1].set_title("Counterfactual Generator Matrix ($A_{cf,0}$)\nFlips Classification")
        axes[1].set_xlabel("Latent Dim")
        axes[1].set_ylabel("Latent Dim")

        plt.tight_layout()
        plt.savefig("generator_heatmaps.png")
        plt.close()
        print("Saved Factual and Counterfactual heatmaps to 'generator_heatmaps.png'")

    except AttributeError as e:
        print(f"Could not extract Factual matrices automatically: {e}")
        print("Check the variable name for factual generators in your SymmetryExplainableGNN class.")


# ============================================================
# 4. Explanation Analysis
# ============================================================

def generate_reasoning_trajectory(
    model,
    graph,
    device,
    steps: int = 20,
) -> list:
    """
    Generate a smooth latent-space path from the original embedding to the
    full counterfactual transformation.

    The trajectory interpolates between t=0 (identity) and t=t_final by
    scaling the coefficient vector linearly:  t_α = α · t_final  for α ∈ [0,1].

    Parameters
    ----------
    model  : trained SymmetryExplainableGNN
    graph  : single torch_geometric.data.Data object
    device : torch.device
    steps  : int – number of interpolation steps

    Returns
    -------
    list of dicts, one per step, each containing:
        'z'     : (1, d) latent embedding at this step
        'prob'  : (1, C) softmax probabilities
        'alpha' : float – interpolation weight ∈ [0, 1]
    """
    model.eval()

    with torch.no_grad():
        # Wrap single graph into a size-1 batch if needed
        if not hasattr(graph, 'batch') or graph.batch is None:
            batch_data = Batch.from_data_list([graph]).to(device)
        else:
            batch_data = graph.to(device)

        z_orig = model.encode(batch_data)

        # Counterfactual target: flip from ground-truth class
        target_y   = (1 - batch_data.y).view(-1).long()
        target_emb = F.one_hot(target_y, num_classes=model.num_classes).float()

        # Full coefficient vector at α = 1
        t_final = model.coef_net(torch.cat([z_orig, target_emb], dim=-1))

        trajectory = []
        for alpha in np.linspace(0, 1, steps):
            # Interpolate the coefficient: t_α = α · t_final
            t_step    = alpha * t_final
            z_step, _ = model.cf_gens(z_orig, t_step)

            # Classify the interpolated embedding
            logit_step = model.classifier(z_step)
            prob_step  = F.softmax(logit_step, dim=-1)

            trajectory.append({
                'z':     z_step.cpu(),
                'prob':  prob_step.cpu(),
                'alpha': alpha,
            })

    return trajectory


def plot_trajectory_probs(trajectory: list) -> None:
    """
    Plot target-class probability as a function of transformation intensity α.

    A well-behaved counterfactual trajectory should show a monotonically
    increasing probability for the target class as α increases from 0 to 1.

    Saves to 'traj_probs.png'.

    Parameters
    ----------
    trajectory : list of dicts (output of generate_reasoning_trajectory)
    """
    alphas       = [step['alpha'] for step in trajectory]
    # Class-1 probability at each interpolation step (assumes binary classification)
    target_probs = [step['prob'][0][1].item() for step in trajectory]

    plt.plot(alphas, target_probs, marker='o', color='red')
    plt.xlabel("Transformation Intensity (Alpha)")
    plt.ylabel("Target Class Probability")
    plt.title("Reasoning Trajectory: Class Flip Progress")
    plt.grid(True)
    plt.savefig("traj_probs.png")
    plt.close()


def test_generator_sparsity(
    model,
    loader,
    device,
    top_k: int = 1,
) -> float:
    """
    Test counterfactual fidelity when only the top-k generators are active.

    This probes the *sparsity* of the explanation: can the model still flip
    the label using only the k most important generators?  A high score
    demonstrates that the explanation is genuinely sparse.

    Parameters
    ----------
    model  : trained SymmetryExplainableGNN
    loader : torch_geometric DataLoader
    device : torch.device
    top_k  : int – number of generators to retain

    Returns
    -------
    float – mean counterfactual fidelity with sparse coefficients
    """
    model.eval()
    results = []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            z     = model.encode(batch)

            # Counterfactual targets
            target_y   = (1 - batch.y).view(-1).long()
            target_emb = F.one_hot(target_y, num_classes=model.num_classes).float()

            t = model.coef_net(torch.cat([z, target_emb], dim=-1))   # (B, k)

            # Keep only the top-k generators by absolute coefficient magnitude
            _, top_indices = torch.topk(torch.abs(t), k=top_k, dim=1)

            # Build sparse coefficient vector: zeros everywhere except top-k
            sparse_t = torch.zeros_like(t)
            sparse_t.scatter_(1, top_indices, t.gather(1, top_indices))

            # Forward pass with sparse coefficients
            z_sparse, _  = model.cf_gens(z, sparse_t)
            logits_sparse = model.classifier(z_sparse)

            # Count how often the sparse explanation still flips the label
            success = (logits_sparse.argmax(dim=1) == target_y).float().mean()
            results.append(success.item())

    mean_fidelity = np.mean(results)
    print(f"Sparsity Test (Top-{top_k} Generators) -> CF Fidelity: {mean_fidelity:.4f}")
    return mean_fidelity


def map_subgraph_importance(model, graph, device) -> np.ndarray:
    """
    Estimate per-node importance by measuring the impact of node-masking
    on the counterfactual transformation distance.

    For each node i, its features are zeroed out and the change in the
    counterfactual trajectory (||z_cf_masked − z_cf_base||) is measured.
    Larger changes indicate that node i plays a larger role in the CF reasoning.

    Note: This is an occlusion-based sensitivity analysis, not a gradient method.

    Parameters
    ----------
    model  : trained SymmetryExplainableGNN
    graph  : single torch_geometric.data.Data object (on CPU)
    device : torch.device

    Returns
    -------
    np.ndarray of shape (num_nodes,) – per-node CF-impact scores
    """
    model.eval()
    graph     = graph.to(device)
    num_nodes = graph.x.size(0)
    importances = []

    # Baseline: CF distance using the full (un-masked) graph
    with torch.no_grad():
        _, z_orig, z_cf_base, _ = model(
            graph, mode='counterfactual', target_y=1 - graph.y
        )
        base_dist = torch.norm(z_cf_base - z_orig)   # scalar reference distance

    for i in range(num_nodes):
        # Mask node i by zeroing its feature vector
        x_masked    = graph.x.clone()
        x_masked[i] = 0

        with torch.no_grad():
            # Re-compute the CF trajectory with the masked features
            h = F.relu(model.conv1(x_masked, graph.edge_index))
            h = F.relu(model.conv2(h, graph.edge_index))
            z_masked = model.pool(global_mean_pool(h, graph.batch))

            target_emb = F.one_hot(
                1 - graph.y, num_classes=model.num_classes
            ).float()
            t            = model.coef_net(torch.cat([z_masked, target_emb], dim=-1))
            z_cf_masked, _ = model.cf_gens(z_masked, t)

            # Impact: deviation of the masked CF trajectory from the baseline
            impact = torch.norm(z_cf_masked - z_cf_base).item()
            importances.append(impact)

    return np.array(importances)


# ============================================================
# 5. Feature Sensitivity
# ============================================================

def analyze_feature_sensitivity(model, graph, device) -> None:
    """
    Gradient-based node-feature attribution for the dominant CF generator.

    Backpropagates through the encoder to find which input node-feature
    dimensions most strongly influence the selection of the top counterfactual
    generator.  This links the algebraic explanation back to the raw input.

    Saves a bar chart to 'feature_sensitivity.png'.

    Parameters
    ----------
    model  : trained SymmetryExplainableGNN
    graph  : single torch_geometric.data.Data object
    device : torch.device
    """
    print("\n--- Feature Sensitivity Analysis (Encoder Gradients) ---")
    model.eval()

    # Clone graph and enable gradients on node features for backprop
    test_graph   = graph.clone().to(device)
    test_graph.x = test_graph.x.float().requires_grad_(True)

    # Encode: forward through the GNN encoder
    batch = Batch.from_data_list([test_graph])
    z     = model.encode(batch)

    # Target: counterfactual class (flip from ground truth)
    target_class = 1 - test_graph.y.item()
    target_emb   = F.one_hot(
        torch.tensor([target_class], dtype=torch.long, device=device),
        num_classes=model.num_classes,
    ).float()

    # Compute generator coefficients
    t_cf        = model.coef_net(torch.cat([z, target_emb], dim=-1))
    top_gen_idx = t_cf.argmax(dim=1).item()   # dominant generator index
    top_score   = t_cf[0, top_gen_idx]        # scalar: coefficient of top generator

    # Backpropagate through the encoder to get d(top_score)/d(node_features)
    model.zero_grad()
    top_score.backward()

    # Aggregate over nodes: mean absolute gradient per feature dimension
    feature_gradients = test_graph.x.grad.abs().mean(dim=0).cpu().numpy()

    print(f"Top Counterfactual Generator Selected: A_{top_gen_idx}")
    for feat_idx, grad_val in enumerate(feature_gradients):
        print(f"Node Feature {feat_idx} Sensitivity: {grad_val:.6f}")

    # Bar chart of feature sensitivities
    plt.figure(figsize=(10, 5))
    sns.barplot(
        x=[f"Feature {i}" for i in range(len(feature_gradients))],
        y=feature_gradients,
        color='steelblue',
    )
    plt.title(f"Encoder Sensitivity for Counterfactual Generator $A_{top_gen_idx}$")
    plt.ylabel("Absolute Gradient Magnitude")
    plt.xlabel("Input Node Features (e.g., Atom Types)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig("feature_sensitivity.png")
    plt.close()
    print("Saved feature sensitivity plot to 'feature_sensitivity.png'")