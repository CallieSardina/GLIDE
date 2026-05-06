"""
LieGenerator.py
===============
Implements the core Lie-algebra generator layer used by GLIDE.

Each LieGeneratorLayer stores k generator matrices {A_i} that live in the
Lie algebra g.  A group element is formed via the matrix exponential:

    g = exp( sum_i  t_i * A_i )       (Lie group element)

and acts on a latent embedding z:

    z' = g · z                         (group action)

The generators are parameterized in low-rank form  A_i = U_i @ V_i^T  to
keep the parameter count tractable and to help gradient flow.

Two structural regularization losses are provided:
  - closure_loss  : enforces [A_i, A_j] ∈ span{A_k}  (algebra closure)
  - jacobi_loss   : enforces the Jacobi identity [A,[B,C]] + cyclic = 0
"""

import torch
import torch.nn as nn
import torch.linalg as la


# ============================================================
# LieGeneratorLayer
# ============================================================

class LieGeneratorLayer(nn.Module):
    """
    Learnable Lie-algebra generator layer.

    Stores k generators in low-rank form  A_i = U_i @ V_i^T, where
    U_i, V_i ∈ R^{d × r}.  The low-rank factorisation reduces parameters
    from k·d² to 2·k·d·r while preserving expressiveness for small r.

    Parameters
    ----------
    latent_dim    : int   – dimension d of the latent embedding space
    num_generators: int   – number of generators k in the algebra basis
    rank          : int   – inner rank r of the low-rank factorisation
    """

    def __init__(self, latent_dim: int, num_generators: int, rank: int = 2):
        super().__init__()

        self.latent_dim     = latent_dim
        self.num_generators = num_generators
        self.rank           = rank

        # ------------------------------------------------------------------
        # Low-rank generator factors: A_i = U_i @ V_i^T
        # Shape: (num_generators, latent_dim, rank)
        # ------------------------------------------------------------------
        self.U = nn.Parameter(torch.empty(num_generators, latent_dim, rank))
        self.V = nn.Parameter(torch.empty(num_generators, latent_dim, rank))

        # ------------------------------------------------------------------
        # Structure constants C_{ij}^k — encode how generators compose:
        #   [A_i, A_j] ≈ sum_k  C_{ij}^k * A_k
        # Shape: (k, k, k)
        # ------------------------------------------------------------------
        k = num_generators
        self.C = nn.Parameter(torch.randn(k, k, k))

        # ------------------------------------------------------------------
        # Initialisation: orthogonal columns, then scale down so that
        # exp(t·A) ≈ I + t·A starts near the identity, giving the
        # optimiser clear directional gradients without large initial rotations.
        # ------------------------------------------------------------------
        for i in range(num_generators):
            nn.init.orthogonal_(self.U[i])   # each U_i has orthonormal columns
            nn.init.orthogonal_(self.V[i])   # same for V_i

        with torch.no_grad():
            self.U.mul_(0.1)   # scale down: keep exp(A) near identity at init
            self.V.mul_(0.1)

    # ------------------------------------------------------------------
    # Generator construction
    # ------------------------------------------------------------------

    def get_generators(self) -> torch.Tensor:
        """
        Reconstruct the full d×d generator matrices from the low-rank factors.

        Returns
        -------
        torch.Tensor of shape (num_generators, latent_dim, latent_dim)
            Each entry [i] is  A_i = U_i @ V_i^T.
        """
        # bmm: (k, d, r) × (k, r, d) → (k, d, d)
        return torch.bmm(self.U, self.V.transpose(1, 2))

    # ------------------------------------------------------------------
    # Forward: group action on latent embeddings
    # ------------------------------------------------------------------

    def forward(
        self,
        z: torch.Tensor,
        coefficients: torch.Tensor,
    ):
        """
        Apply the Lie group action to a batch of latent embeddings.

        The group element is  g = exp( sum_i  t_i * A_i ),  computed
        per sample using the sample's own coefficient vector t.

        Parameters
        ----------
        z            : (batch_size, latent_dim)   – input embeddings
        coefficients : (batch_size, num_generators) – per-sample t values

        Returns
        -------
        z_transformed : (batch_size, latent_dim) – transformed embeddings z'
        generators    : (num_generators, latent_dim, latent_dim) – A matrices
        """
        # Reconstruct full generator matrices  A_i = U_i @ V_i^T
        generators = self.get_generators()   # (k, d, d)

        # Form the Lie-algebra element: L = sum_i  t_i * A_i  (per sample)
        # einsum: (B, k) × (k, d, d) → (B, d, d)
        combined_algebra = torch.einsum('bi,ijk->bjk', coefficients, generators)

        # Map from algebra to group via the matrix exponential:  g = exp(L)
        # matrix_exp is applied element-wise over the batch dimension
        group_actions = torch.matrix_exp(combined_algebra)   # (B, d, d)

        # Apply the group element to z:  z' = g · z
        # (B, d, d) × (B, d, 1) → squeeze → (B, d)
        z_transformed = torch.bmm(group_actions, z.unsqueeze(-1)).squeeze(-1)

        return z_transformed, generators

    # ------------------------------------------------------------------
    # Structural regularisation losses
    # ------------------------------------------------------------------

    def closure_loss(self) -> torch.Tensor:
        """
        Lie-algebra closure loss.

        Enforces that every commutator [A_i, A_j] lies within the span of
        the generator basis {A_k}, i.e. the generators form a closed algebra:

            [A_i, A_j] = sum_k  C_{ij}^k * A_k

        The loss penalises the Frobenius norm of the residual after
        projecting each commutator onto the generator subspace.

        Returns
        -------
        torch.Tensor (scalar) – mean squared projection residual over all pairs.
        """
        Li = self.get_generators()     # (k, d, d)
        k, d, _ = Li.shape

        loss = 0.0

        # Flatten each generator to a vector so we can work in R^{d²}
        G = Li.view(k, -1)             # (k, d²)

        # Gram matrix G G^T  (k × k), regularised for numerical stability
        GG_T = G @ G.T + 1e-8 * torch.eye(k, device=Li.device)

        for i in range(k):
            for j in range(k):
                # Lie bracket  [A_i, A_j] = A_i A_j − A_j A_i
                comm = Li[i] @ Li[j] - Li[j] @ Li[i]   # (d, d)
                c    = comm.view(-1)                     # (d²,)

                # Project c onto the generator subspace:
                #   coeffs = (G G^T)^{-1} G c
                #   recon  = sum_k coeffs_k * A_k
                coeffs = torch.linalg.solve(GG_T, G @ c)          # (k,)
                recon  = torch.einsum('k,kij->ij', coeffs, Li)    # (d, d)

                # Penalise the out-of-subspace component
                loss += torch.norm(comm - recon, p='fro') ** 2

        # Normalise by the number of (i, j) pairs
        return loss / (k * k)

    # ------------------------------------------------------------------

    @staticmethod
    def jacobi_loss(gens: torch.Tensor) -> torch.Tensor:
        """
        Jacobi identity loss.

        Enforces the cyclic Jacobi identity for all triples (A, B, C):

            [A, [B, C]] + [B, [C, A]] + [C, [A, B]] = 0

        This ensures that the learned generators satisfy the defining axiom
        of a Lie algebra beyond mere closure.

        Parameters
        ----------
        gens : (k, d, d) – generator matrices (obtained from get_generators)

        Returns
        -------
        torch.Tensor (scalar) – mean squared Jacobi residual over all triples.
        """
        k    = gens.shape[0]
        loss = 0.0

        for i in range(k):
            for j in range(k):
                for l in range(k):
                    A, B, C = gens[i], gens[j], gens[l]

                    # Compute each cyclic term  [X, [Y, Z]] = X(YZ-ZY) - (YZ-ZY)X
                    term1 = A @ (B @ C - C @ B) - (B @ C - C @ B) @ A
                    term2 = B @ (C @ A - A @ C) - (C @ A - A @ C) @ B
                    term3 = C @ (A @ B - B @ A) - (A @ B - B @ A) @ C

                    # Jacobi residual (should be zero matrix for a true Lie algebra)
                    jac   = term1 + term2 + term3
                    loss += jac.pow(2).mean()

        # Normalise by k³ to make the loss scale-independent of k
        return loss / (k ** 3)