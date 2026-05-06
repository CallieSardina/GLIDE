"""
SymmetryMetrics.py
==================
Evaluation metrics for GLIDE explanations and baseline comparisons.

Metrics
-------
  SymmetryMetrics.calculate_fidelity
      Factual:       P(prediction preserved after factual orbit)
      Counterfactual: P(prediction flipped to the target class)

  SymmetryMetrics.calculate_proximity
      Mean L2 distance in latent space between original and transformed z.

  SymmetryMetrics.calculate_sparsity
      Mean L1 norm of generator coefficients t — measures explanation simplicity.

  SymmetryMetrics.calculate_classification_metrics
      Accuracy + AUC-ROC.

  SymmetryMetrics.calculate_explanation_fidelity
      Fid+: drop in target-class probability when the top generator is removed
            (necessity — how much does the explanation degrade without it?).
      Fid−: target-class probability when only the top generator is applied
            (sufficiency — how much of the effect does it carry alone?).

      Supports three model types detected automatically:
        - SymmetryExplainableGNN  (has coef_net + cf_gens)
        - LieGAN baseline         (has getLi() + coef)
        - Augerino+ baseline      (has get_generators() + mu)

Module-level helpers
--------------------
  _apply_generators   : shared group-action helper for baselines
  _calculate_fidelity : shared Fid+/Fid− computation for baselines
  evaluate_full       : full evaluation loop over a DataLoader
"""

import torch
import numpy as np
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score


# ============================================================
# SymmetryMetrics — static metric collection
# ============================================================

class SymmetryMetrics:
    """
    Static collection of symmetry-theoretic explanation metrics.
    All methods are @staticmethod — instantiation is not required.
    """

    def __init__(self):
        pass

    # ------------------------------------------------------------------
    # Fidelity
    # ------------------------------------------------------------------

    @staticmethod
    def calculate_fidelity(
        original_logits: torch.Tensor,
        transformed_logits: torch.Tensor,
        labels: torch.Tensor,
        mode: str = 'factual',
    ) -> float:
        """
        Compute prediction fidelity after a Lie transformation.

        Factual fidelity  : fraction of samples where the prediction is
                            *preserved* after the factual orbit.  A high value
                            confirms the orbit stays on the same class manifold.

        Counterfactual fidelity : fraction of samples where the prediction
                                  *matches the requested target label* after
                                  the counterfactual trajectory.  Measures how
                                  often the class flip succeeds.

        Parameters
        ----------
        original_logits    : (B, C) – logits before transformation
        transformed_logits : (B, C) – logits after transformation
        labels             : (B,)  – target labels (ground-truth for factual;
                                      counterfactual target for CF mode)
        mode               : 'factual' | 'counterfactual'

        Returns
        -------
        float in [0, 1]
        """
        orig_preds  = original_logits.argmax(dim=1)
        trans_preds = transformed_logits.argmax(dim=1)

        if mode == 'factual':
            # Prediction unchanged → orbit stayed within the same class
            return (orig_preds == trans_preds).float().mean().item()
        else:
            # Prediction matches the target → class flip succeeded
            return (trans_preds == labels).float().mean().item()

    # ------------------------------------------------------------------
    # Proximity
    # ------------------------------------------------------------------

    @staticmethod
    def calculate_proximity(
        z_orig: torch.Tensor,
        z_trans: torch.Tensor,
    ) -> float:
        """
        Mean L2 distance between original and transformed latent embeddings.

        Lower values indicate the transformation is minimal (desirable for
        factual orbits; also used as a plausibility measure for CF trajectories).

        Parameters
        ----------
        z_orig  : (B, d) – original latent embeddings
        z_trans : (B, d) – transformed embeddings

        Returns
        -------
        float – mean L2 distance
        """
        return torch.norm(z_orig - z_trans, p=2, dim=1).mean().item()

    # ------------------------------------------------------------------
    # Sparsity
    # ------------------------------------------------------------------

    @staticmethod
    def calculate_sparsity(coefficients: torch.Tensor) -> float:
        """
        Measure how many generators participate in each explanation.

        Computed as the mean L1 norm of the per-sample coefficient vector t.
        A small value means the explanation uses only a few generators
        (sparse = simpler / more interpretable reasoning).

        Parameters
        ----------
        coefficients : (B, k) – generator coefficients t from coef_net

        Returns
        -------
        float – mean L1 norm over the batch
        """
        return torch.norm(coefficients, p=1, dim=1).mean().item()

    # ------------------------------------------------------------------
    # Standard classification metrics
    # ------------------------------------------------------------------

    @staticmethod
    def calculate_classification_metrics(
        logits: torch.Tensor,
        labels: torch.Tensor,
    ):
        """
        Compute accuracy and AUC-ROC for binary classification.

        Parameters
        ----------
        logits : (B, C) – pre-softmax classifier outputs
        labels : (B,)   – ground-truth class indices

        Returns
        -------
        acc : float – fraction of correct predictions
        auc : float – AUC-ROC score (binary; uses class-1 probability)
        """
        probs = F.softmax(logits, dim=1)
        preds = logits.argmax(dim=1)

        # Flatten to strictly 1-D to prevent broadcasting issues
        preds_1d  = preds.view(-1)
        labels_1d = labels.view(-1)

        acc = (preds_1d == labels_1d).float().mean().item()
        auc = roc_auc_score(
            labels_1d.detach().cpu().numpy(),
            probs[:, 1].detach().cpu().numpy(),
        )
        return acc, auc

    # ------------------------------------------------------------------
    # Explanation fidelity (Fid+ / Fid−)
    # ------------------------------------------------------------------

    @staticmethod
    def calculate_explanation_fidelity(
        model,
        batch,
        device: torch.device,
        mode: str = "factual",
    ):
        """
        Compute Fid+ and Fid− explanation fidelity scores.

        The "explanation" is defined as the *top generator*: the single
        generator A_k* with the largest absolute coefficient  |t_{k*}|.

        Fid+ (necessity):
            Drop in target-class probability when the top generator is removed:
                Fid+ = P(target | all generators) − P(target | all \\ {k*})
            High Fid+ means the top generator is *necessary* for the explanation.

        Fid− (sufficiency):
            Target-class probability when *only* the top generator is kept:
                Fid− = P(target | only k*)
            High Fid− means the top generator *alone* suffices.

        Model-type detection (automatic):
          - SymmetryExplainableGNN : detected via `hasattr(model, 'coef_net')`
          - LieGAN baseline        : detected via `hasattr(model, 'getLi')`
          - Augerino+ baseline     : detected via `hasattr(model, 'get_generators')`

        Parameters
        ----------
        model  : trained GLIDE model or supported baseline
        batch  : torch_geometric.data.Batch – input graphs
        device : torch.device
        mode   : 'factual' | 'counterfactual'

        Returns
        -------
        fid_plus  : float – necessity score
        fid_minus : float – sufficiency score
        """
        model.eval()

        with torch.no_grad():
            # Encode graphs to latent embeddings
            z = model.encode(batch.to(device))

            # Target labels depend on mode
            target_y = (1 - batch.y) if mode == "counterfactual" else batch.y
            target_y = target_y.view(-1).long()

            if hasattr(model, 'coef_net'):
                # ---- SymmetryExplainableGNN path -------------------------
                target_emb = F.one_hot(
                    target_y, num_classes=model.num_classes
                ).float()

                # Compute generator coefficients via the coefficient network
                t = model.coef_net(torch.cat([z, target_emb], dim=-1))   # (B, k)

                # Baseline: original probability at the target class
                orig_probs = F.softmax(model.classifier(z), dim=1).gather(
                    1, target_y.view(-1, 1)
                )

                # Identify the dominant generator per sample
                top_gen_idx = torch.abs(t).argmax(dim=1, keepdim=True)   # (B, 1)

                # Fid−: apply ONLY the top generator
                t_only = torch.zeros_like(t)
                t_only.scatter_(1, top_gen_idx, t.gather(1, top_gen_idx))
                z_minus, _ = model.cf_gens(z, t_only)
                prob_minus  = F.softmax(model.classifier(z_minus), dim=1).gather(
                    1, target_y.view(-1, 1)
                )

                # Fid+: apply ALL generators EXCEPT the top one
                t_plus = t.clone()
                t_plus.scatter_(1, top_gen_idx, 0)
                z_plus, _ = model.cf_gens(z, t_plus)
                prob_plus  = F.softmax(model.classifier(z_plus), dim=1).gather(
                    1, target_y.view(-1, 1)
                )

                fid_plus  = (orig_probs - prob_plus).mean().item()
                fid_minus = prob_minus.mean().item()

            else:
                # ---- Baseline path (LieGAN or Augerino+) -----------------
                # These models have no coef_net; t is a fixed, shared vector.
                B = z.shape[0]

                if hasattr(model, 'getLi'):
                    # LieGAN: coefficients are learned scalars, one per generator
                    Li = model.getLi()                           # (k, d, d)
                    t  = model.coef.unsqueeze(0).expand(B, -1)  # (B, k)

                elif hasattr(model, 'get_generators'):
                    # Augerino+: mu is the deterministic evaluation coefficient
                    Li = model.get_generators()                  # (k, d, d)
                    t  = model.mu.unsqueeze(0).expand(B, -1)    # (B, k)

                else:
                    raise AttributeError(
                        "Model must expose one of: coef_net (SymmetryExplainableGNN), "
                        "getLi+coef (LieGAN), or get_generators+mu (Augerino+)."
                    )

                num_classes = getattr(model, 'num_classes', 2)
                fid_plus, fid_minus = _calculate_fidelity(
                    t, Li, z, target_y, num_classes, model.classifier
                )

        return fid_plus, fid_minus


# ============================================================
# Shared helpers for baseline Fid+/Fid− computation
# ============================================================

def _apply_generators(
    Li: torch.Tensor,
    t: torch.Tensor,
    z: torch.Tensor,
) -> torch.Tensor:
    """
    Apply the Lie group action  z' = exp(∑_k t_k L_k) · z  (shared baseline helper).

    Parameters
    ----------
    Li : (k, d, d) – generator matrices
    t  : (B, k)    – per-sample coefficient vectors
    z  : (B, d)    – latent embeddings

    Returns
    -------
    torch.Tensor of shape (B, d) – transformed embeddings z'
    """
    # Weighted sum of generators: L = ∑_k t_k L_k  →  (B, d, d)
    L = torch.einsum('bk,kij->bij', t, Li)
    # Matrix exponential: g = exp(L)  →  (B, d, d)
    g = torch.matrix_exp(L)
    # Group action: z' = g · z  →  (B, d)
    return torch.einsum('bij,bj->bi', g, z)


def _calculate_fidelity(
    t: torch.Tensor,
    Li: torch.Tensor,
    z: torch.Tensor,
    target_y: torch.Tensor,
    num_classes: int,
    classifier: torch.nn.Module,
):
    """
    Shared Fid+/Fid− computation for LieGAN and Augerino+ baselines.

    Mirrors the coef_net branch of SymmetryMetrics.calculate_explanation_fidelity
    exactly, so all three model types are evaluated with identical criteria.

    Parameters
    ----------
    t           : (B, k) – coefficient vectors
    Li          : (k, d, d) – generator matrices
    z           : (B, d) – latent embeddings
    target_y    : (B,)   – target class indices
    num_classes : int
    classifier  : nn.Module – linear classifier head

    Returns
    -------
    fid_plus  : float
    fid_minus : float
    """
    with torch.no_grad():
        # Baseline probability at the target class
        orig_probs = F.softmax(classifier(z), dim=1).gather(
            1, target_y.view(-1, 1)
        )

        # Identify the dominant generator (largest |t_k|)
        top_gen_idx = torch.abs(t).argmax(dim=1, keepdim=True)   # (B, 1)

        # Fid−: use ONLY the top generator
        t_only = torch.zeros_like(t)
        t_only.scatter_(1, top_gen_idx, t.gather(1, top_gen_idx))
        z_minus    = _apply_generators(Li, t_only, z)
        prob_minus = F.softmax(classifier(z_minus), dim=1).gather(
            1, target_y.view(-1, 1)
        )

        # Fid+: use ALL generators EXCEPT the top one
        t_plus = t.clone()
        t_plus.scatter_(1, top_gen_idx, 0)
        z_plus    = _apply_generators(Li, t_plus, z)
        prob_plus = F.softmax(classifier(z_plus), dim=1).gather(
            1, target_y.view(-1, 1)
        )

        fid_plus  = (orig_probs - prob_plus).mean().item()
        fid_minus = prob_minus.mean().item()

    return fid_plus, fid_minus


# ============================================================
# Full evaluation loop
# ============================================================

def evaluate_full(model, loader, device: torch.device, mode: str = "factual") -> dict:
    """
    Run a complete evaluation pass and return all key metrics.

    Iterates over the DataLoader and computes:
      - Accuracy, AUC-ROC (classification quality)
      - Fid+ / Fid− for both factual and counterfactual modes

    Parameters
    ----------
    model  : trained SymmetryExplainableGNN (or compatible baseline)
    loader : torch_geometric DataLoader
    device : torch.device
    mode   : str — currently unused; both factual and CF metrics are computed

    Returns
    -------
    dict with keys:
        'Accuracy', 'AUC-ROC',
        'Fid+ fact', 'Fid- fact',
        'Fid+ cf',   'Fid- cf'
    """
    model.eval()

    all_logits, all_labels = [], []
    f_plus_list_fact, f_minus_list_fact = [], []
    f_plus_list_cf,   f_minus_list_cf   = [], []

    for batch in loader:
        batch  = batch.to(device)

        # Standard classification forward — collect logits and labels
        logits = model(batch, mode='standard')
        all_logits.append(logits)
        all_labels.append(batch.y)

        # Factual explanation fidelity for this batch
        fp_fact, fm_fact = SymmetryMetrics.calculate_explanation_fidelity(
            model, batch, device, mode="factual"
        )
        f_plus_list_fact.append(fp_fact)
        f_minus_list_fact.append(fm_fact)

        # Counterfactual explanation fidelity for this batch
        fp_cf, fm_cf = SymmetryMetrics.calculate_explanation_fidelity(
            model, batch, device, mode="counterfactual"
        )
        f_plus_list_cf.append(fp_cf)
        f_minus_list_cf.append(fm_cf)

    # Concatenate across all batches
    logits = torch.cat(all_logits)
    labels = torch.cat(all_labels)

    acc, auc = SymmetryMetrics.calculate_classification_metrics(logits, labels)

    return {
        "Accuracy":  acc,
        "AUC-ROC":   auc,
        "Fid+ fact": np.mean(f_plus_list_fact),
        "Fid- fact": np.mean(f_minus_list_fact),
        "Fid+ cf":   np.mean(f_plus_list_cf),
        "Fid- cf":   np.mean(f_minus_list_cf),
    }