"""
LieRegularizationLoss.py
========================
Structural regularisation losses that constrain the learned Lie algebras.

Three losses are provided:

1. compute_lie_regularization
   Subspace-closure loss:  [A_i, A_j] ∈ span{A_k}.
   Ensures the factual (or counterfactual) generators form a self-consistent
   algebra and do not collapse to a degenerate subspace.

2. compute_adjoint_loss
   Adjoint-invariance (subalgebra) loss:  [h, m] ⊆ m.
   Encodes the algebraic relationship between the factual generator subspace h
   (stable reasons) and the counterfactual subspace m (changing reasons).

3. compute_orthogonality_loss
   Cosine-similarity loss between factual and counterfactual generator sets.
   Ensures the two explanation directions span disjoint subspaces in R^{d×d},
   so factual and counterfactual reasoning do not redundantly overlap.
"""

import torch
import torch.nn as nn


# ============================================================
# 1. Lie Algebra Closure Loss
# ============================================================

def compute_lie_regularization(generators: torch.Tensor) -> torch.Tensor:
    """
    Penalise commutators that fall outside the generator subspace.

    For a valid Lie algebra we need:
        [A_i, A_j]  ∈  span{A_1, …, A_k}   ∀ i, j

    This is measured by projecting each commutator onto the subspace and
    computing the L2 norm of the residual (the out-of-algebra component).

    Parameters
    ----------
    generators : torch.Tensor, shape (num_generators, d, d)
        The current generator matrices.

    Returns
    -------
    torch.Tensor (scalar)
        Sum of L2 residuals over all ordered pairs (i < j).
    """
    num_gen, d, _ = generators.shape

    # Flatten each d×d generator to a vector in R^{d²} for projection
    flat_gens = generators.view(num_gen, -1)    # (k, d²)

    # ------------------------------------------------------------------
    # Build the projection operator onto the generator subspace.
    # We solve for projection coefficients via the Gram matrix:
    #   gram      = G G^T            (k × k)
    #   gram_inv  = (G G^T + εI)^{-1}
    #   P_basis   = gram_inv G       (k × d²)  — rows are the dual basis
    # ------------------------------------------------------------------
    gram           = torch.matmul(flat_gens, flat_gens.t())                     # (k, k)
    gram_inv       = torch.inverse(gram + 1e-6 * torch.eye(num_gen, device=generators.device))
    projection_basis = torch.matmul(gram_inv, flat_gens)                        # (k, d²)

    closure_loss = 0

    for i in range(num_gen):
        for j in range(i + 1, num_gen):     # only upper triangle — pairs (i < j)

            # 1. Commutator  [A_i, A_j] = A_i A_j − A_j A_i
            comm      = generators[i] @ generators[j] - generators[j] @ generators[i]
            flat_comm = comm.view(1, -1)                  # (1, d²)

            # 2. Project commutator onto the generator subspace
            #    coeffs = flat_comm @ P_basis^T  → (1, k)
            #    projected = coeffs @ flat_gens  → (1, d²)
            coeffs    = torch.matmul(flat_comm, projection_basis.t())           # (1, k)
            projected = torch.matmul(coeffs, flat_gens)                         # (1, d²)

            # 3. Penalise the residual — the component outside the algebra
            closure_loss += torch.norm(flat_comm - projected, p=2)

    return closure_loss


# ============================================================
# 2. Adjoint-Invariance (Subalgebra) Loss
# ============================================================

def compute_adjoint_loss(
    fact_gens: torch.Tensor,
    cf_gens: torch.Tensor,
) -> torch.Tensor:
    """
    Enforce the Lie subalgebra relation  [h, m] ⊆ m.

    Here:
      h  = factual generator subspace  (stable, class-preserving directions)
      m  = counterfactual subspace      (class-changing directions)

    The adjoint action of h on m must land back in m.  Any component of
    [A_fact, A_cf] that escapes m is penalised.

    Parameters
    ----------
    fact_gens : torch.Tensor, shape (num_fact, d, d)
        Factual Lie-algebra generators.
    cf_gens   : torch.Tensor, shape (num_cf, d, d)
        Counterfactual Lie-algebra generators.

    Returns
    -------
    torch.Tensor (scalar)
        Sum of L2 norms of the out-of-m components.
    """
    num_f = fact_gens.shape[0]
    num_m = cf_gens.shape[0]

    # ------------------------------------------------------------------
    # Build the projection basis for the counterfactual subspace m.
    # Same construction as in compute_lie_regularization.
    # ------------------------------------------------------------------
    flat_m         = cf_gens.view(num_m, -1)                                    # (num_m, d²)
    gram_m         = torch.matmul(flat_m, flat_m.t())                           # (num_m, num_m)
    gram_inv_m     = torch.inverse(gram_m + 1e-6 * torch.eye(num_m, device=cf_gens.device))
    projection_basis_m = torch.matmul(gram_inv_m, flat_m)                       # (num_m, d²)

    adj_loss = 0

    for i in range(num_f):
        for j in range(num_m):

            # Commutator  [A_fact_i, A_cf_j]
            comm      = fact_gens[i] @ cf_gens[j] - cf_gens[j] @ fact_gens[i]  # (d, d)
            flat_comm = comm.view(1, -1)                                         # (1, d²)

            # Project onto the counterfactual subspace m
            projected = torch.matmul(
                torch.matmul(flat_comm, projection_basis_m.t()),   # (1, num_m)
                flat_m                                              # (num_m, d²)
            )                                                       # (1, d²)

            # Penalise the component of [h, m] that lies outside m
            adj_loss += torch.norm(flat_comm - projected, p=2)

    return adj_loss


# ============================================================
# 3. Generator Orthogonality Loss
# ============================================================

def compute_orthogonality_loss(
    fact_gens: torch.Tensor,
    cf_gens: torch.Tensor,
) -> torch.Tensor:
    """
    Encourage factual and counterfactual generators to span disjoint subspaces.

    Minimises the mean squared cosine similarity between every pair of
    (factual generator, counterfactual generator), pushing the two explanation
    directions to be as orthogonal as possible in R^{d×d}.

    This implements the "disjointness" requirement: stable reasons and
    changing reasons should not redundantly encode the same direction.

    Parameters
    ----------
    fact_gens : torch.Tensor, shape (num_fact, d, d)
        Factual generators.
    cf_gens   : torch.Tensor, shape (num_cf, d, d)
        Counterfactual generators.

    Returns
    -------
    torch.Tensor (scalar)
        Mean squared pairwise cosine similarity (minimise to enforce disjointness).
    """
    # Flatten generator matrices to vectors for inner-product computations
    f_flat = fact_gens.view(fact_gens.size(0), -1)    # (num_fact, d²)
    c_flat = cf_gens.view(cf_gens.size(0), -1)         # (num_cf,   d²)

    # Pairwise dot products: (num_fact, num_cf)
    similarity = torch.matmul(f_flat, c_flat.t())

    # L2 norms for normalisation
    f_norms = torch.norm(f_flat, p=2, dim=1, keepdim=True)   # (num_fact, 1)
    c_norms = torch.norm(c_flat, p=2, dim=1, keepdim=True)   # (num_cf,   1)

    # Cosine similarities, clamped away from division by zero
    similarity = similarity / (torch.matmul(f_norms, c_norms.t()) + 1e-8)

    # Minimise squared cosine similarity → drives cosine → 0 (orthogonality)
    return torch.mean(similarity ** 2)