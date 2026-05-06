"""
SymmetryReasoningLoss.py
========================
Training losses that shape the factual and counterfactual explanation heads.

Two losses are implemented:

  FactualLoss (Equation 36)
  -------------------------
  Encourages the factual transformation z → z' to:
    1. Stay close to the original embedding distribution (NSA alignment).
    2. Preserve the correct class with a large decision-boundary margin.

  CounterfactualLoss (Equation 39)
  ---------------------------------
  Encourages the counterfactual transformation z → z_cf to:
    1. Cross the decision boundary to the target class (CE class-flip loss).
    2. Land in a plausible region of the target-class manifold (NSA alignment
       against real samples from the target class).

Helper
------
  compute_classification_margin : margin m(z) = score(correct) − score(next-best)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Helper: Classification Margin
# ============================================================

def compute_classification_margin(
    logits: torch.Tensor,
    target_labels: torch.Tensor,
) -> torch.Tensor:
    """
    Compute the per-sample classification margin.

    The margin is defined as:
        m(z) = score(correct class) − max_{k ≠ correct} score(k)

    A positive margin means the correct class is predicted; a large margin
    means the prediction is far from the decision boundary.

    Parameters
    ----------
    logits        : (batch_size, num_classes) – raw pre-softmax scores
    target_labels : (batch_size,) or (batch_size, 1) – ground-truth class indices

    Returns
    -------
    torch.Tensor of shape (batch_size,) – per-sample margin values.
    """
    target_labels = target_labels.long()

    # Score of the correct class for each sample
    correct_scores = logits.gather(1, target_labels.view(-1, 1)).squeeze()   # (B,)

    # Build a mask that zeros out the correct-class position so we can find
    # the highest score among the *other* classes
    mask = torch.ones_like(logits)
    mask.scatter_(1, target_labels.view(-1, 1), 0)   # zero at correct-class column

    # Replace the correct-class logit with −∞ so it is never selected as max
    other_scores_masked            = logits.clone()
    other_scores_masked[mask == 0] = -float('inf')

    max_other_scores = other_scores_masked.max(dim=1).values   # (B,)

    # Margin: how much the correct class leads the runner-up
    margin = correct_scores - max_other_scores
    return margin


# ============================================================
# SymmetryReasoningLoss
# ============================================================

class SymmetryReasoningLoss(nn.Module):
    """
    Combined factual + counterfactual explanation loss module.

    Parameters
    ----------
    lambda_m     : float – weight on the margin-violation term (factual loss)
    lambda_d     : float – weight on the NSA alignment term (counterfactual loss)
    margin_gamma : float – target margin γ; factual orbits must satisfy m(z') > γ
    """

    def __init__(
        self,
        lambda_m: float     = 1.0,
        lambda_d: float     = 1.0,
        margin_gamma: float = 0.5,
    ):
        super().__init__()

        self.lambda_m = lambda_m       # margin-violation weight
        self.lambda_d = lambda_d       # NSA distribution-alignment weight
        self.gamma    = margin_gamma   # target safe-margin threshold
        self.bce      = nn.CrossEntropyLoss()

    # ------------------------------------------------------------------
    # Factual Loss (Equation 36)
    # ------------------------------------------------------------------

    def factual_loss(
        self,
        z_original: torch.Tensor,
        z_transformed: torch.Tensor,
        logits_transformed: torch.Tensor,
        labels: torch.Tensor,
    ):
        """
        Factual explanation loss (Equation 36).

        Pulls the factual orbit z' close to the original embedding distribution
        while ensuring z' remains confidently classified as the correct class.

        Terms
        -----
        1. NSA alignment  : Dist(z_original, z_transformed)
           Keeps the factual orbit within the same-class manifold geometry.
        2. Margin violation: max(0, γ − m(z'))
           Penalises any transformed point that falls below the safety margin γ.

        Parameters
        ----------
        z_original       : (B, d) – original latent embeddings
        z_transformed    : (B, d) – factually transformed embeddings z'
        logits_transformed: (B, num_classes) – classifier output on z'
        labels           : (B,) – ground-truth class indices

        Returns
        -------
        total_loss       : scalar – combined factual loss
        nsa_loss         : scalar – NSA alignment component
        margin_violation : scalar – margin-violation component
        """
        # 1. NSA alignment: penalise geometric drift from original distribution
        nsa_loss = compute_nsa_proxy(z_original, z_transformed)

        # 2. Margin violation: reward predictions that clear the safety margin γ
        #    relu(γ − m) > 0 only when m < γ, i.e. the point is near the boundary
        margins          = compute_classification_margin(logits_transformed, labels)
        margin_violation = F.relu(self.gamma - margins).mean()

        total_loss = nsa_loss + (self.lambda_m * margin_violation)
        return total_loss, nsa_loss, margin_violation

    # ------------------------------------------------------------------
    # Counterfactual Loss (Equation 39)
    # ------------------------------------------------------------------

    def counterfactual_loss(
        self,
        z_transformed: torch.Tensor,
        logits_transformed: torch.Tensor,
        target_labels: torch.Tensor,
        z_target_real_samples: torch.Tensor,
    ):
        """
        Counterfactual explanation loss (Equation 39).

        Forces the counterfactual trajectory to cross the decision boundary to
        the target class AND to land in a plausible region of that class manifold.

        Terms
        -----
        1. Cross-entropy (class-flip): −log h_{target}(z_cf)
           Directly optimises for the prediction to become target_label.
        2. NSA alignment: Dist(z_cf, z_target_real)
           Ensures z_cf resembles *real* target-class data, not arbitrary
           points that happen to classify as the target class.

        Parameters
        ----------
        z_transformed         : (B, d) – counterfactual embeddings z_cf
        logits_transformed    : (B, num_classes) – classifier output on z_cf
        target_labels         : (B,) – target (counterfactual) class indices
        z_target_real_samples : (B, d) – real latent embeddings from the target class

        Returns
        -------
        total_loss : scalar – combined counterfactual loss
        clf_loss   : scalar – classification / class-flip component
        nsa_loss   : scalar – plausibility / NSA alignment component
        """
        # 1. Classification loss: force the prediction to become target_label
        clf_loss = self.bce(logits_transformed, target_labels)

        # 2. NSA alignment: ensure z_cf aligns with the target-class data manifold
        #    Using *real* target samples is critical — we want plausible explanations,
        #    not adversarial points that merely fool the classifier.
        nsa_loss = compute_nsa_proxy(z_transformed, z_target_real_samples)

        total_loss = clf_loss + (self.lambda_d * nsa_loss)
        return total_loss, clf_loss, nsa_loss