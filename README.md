# GLIDE: Graph LIe Decomposition Explainer

> **NeurIPS 2026 Submission** — Symmetry-theoretic factual and counterfactual explainability for Graph Neural Networks.

GLIDE models the GNN latent space as a smooth manifold acted upon by a continuous Lie group, learning a basis for the associated Lie algebra. Factual explanations correspond to label-stabilizer orbits; counterfactual explanations correspond to transverse flows that cross the decision boundary along the shortest algebraic path.

---

## Repository Structure

```
GLIDE/
├── datasets/                    # Dataset loading and preprocessing
├── LieGenerator.py              # Lie algebra basis generator (low-rank parameterization)
├── LieRegularizationLoss.py     # Adjoint, orthogonality, and closure losses
├── load_dataset.py              # Dataset utilities (BA-2Motifs, MUTAG, PROTEINS, NCI1, AIDS)
├── run_second_order.py          # Entry point for second-order training runs
├── runner.py                    # Main training loop (Stage 0 → Phase 1 → Phase 2)
├── SymmetryExplainableGNN.py    # Core GLIDE model (encoder + classifier + generators)
├── SymmetryMetrics.py           # Evaluation: Fid+, Fid−, CF Validity, CF Proximity
├── SymmetryReasoningLoss.py     # Factual/counterfactual training objectives
├── utils.py                     # Shared utilities
└── job_sym_second_order.job     # example job script
```

---

## Setup

```bash
conda create -n glide python=3.10
conda activate glide
pip install torch torch-geometric
pip install -r requirements.txt
```

---

## Usage

**Train GLIDE and Evaluate** :
```bash
python runner.py --dataset MUTAG 
```
---

## Method Overview

Training proceeds in three stages:

| Stage | What is learned | Frozen |
|-------|----------------|--------|
| 0 | GNN encoder `f_θ`, classifier `h_φ` | — |
| 1 (Phase 1) | Factual generators `{A_{f,k}}` | `f_θ`, `h_φ` |
| 2 (Phase 2) | CF generators `{A_{cf,k}}`, coefficient network `g_ψ` | `f_θ`, `h_φ`, `{A_{f,k}}` |

Counterfactuals are produced via the exponential map:
```
z' = exp(Σ_k t_k A_{cf,k}) · z
```
with manifold proximity guaranteed by Theorem 3.

---

## Datasets

All datasets are publicly available and load automatically via `load_dataset.py`:

| Dataset | Task | Graphs |
|---------|------|--------|
| BA-2Motifs | Synthetic motif | 1,000 |
| MUTAG | Mutagenicity | 188 |
| PROTEINS | Protein function | 1,113 |
| NCI1 | Cancer screening | 4,110 |
| AIDS | Antiviral activity | 2,000 |

---

## Compute

Experiments were run on a single NVIDIA H200. Results are averaged over 10 seeds.

---

## Citation

```bibtex
@inproceedings{glide2026,
  title     = {Representations + {Lie} Algebra = Explanations},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026},
  note      = {Anonymous submission}
}
```