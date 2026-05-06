"""
runner.py
=========
Multi-run experiment harness for GLIDE.

Executes run_second_order.py a fixed number of times (RUNS), parses the
printed metric values from stdout using regex, and reports mean ± std
across all runs.  Results are written to a text file for archival.

Usage
-----
    DATASET=BA_2Motifs python runner.py
    DATASET=NCI1       python runner.py
    DATASET=PROTEINS   python runner.py

Output
------
    {DATASET}_results_tmp.txt   — mean and std for each tracked metric
"""

import subprocess
import re
import os
import numpy as np
from collections import defaultdict


# ============================================================
# Configuration
# ============================================================

RUNS = 1#0   # number of independent training runs to average over

# Regex patterns that extract each metric from the training script's stdout.
# Each pattern targets the *last* occurrence in the output (most recent value).
PATTERNS = {
    "accuracy":        r"Accuracy\s*:\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)",
    "auc":             r"AUC-ROC\s*:\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)",
    "fid_plus":        r"Fid\+\s*fact\s*:\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)",
    "fid_minus":       r"Fid-\s*fact\s*:\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)",
    "cf_fidelity":     r"CF Fidelity\s*:\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)",
    "factual_fidelity": r"Final Test - Factual Fidelity\s*:\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)",
    "cf_proximity":    r"CF Proximity\s*:\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)",
}

# Dataset name is injected via environment variable (must match run_second_order.py)
dataset = os.environ["DATASET"]


# ============================================================
# Helper: parse metrics from a single run's stdout
# ============================================================

def extract_metrics(output: str) -> dict:
    """
    Parse metric values from the stdout of one training run.

    For each metric, the *last* regex match is used so that per-epoch
    logging lines are ignored in favour of the final reported value.

    Parameters
    ----------
    output : str – full stdout captured from run_second_order.py

    Returns
    -------
    dict mapping metric_name → float for each pattern that matched.
    """
    metrics = {}
    for key, pattern in PATTERNS.items():
        matches = re.findall(pattern, output, flags=re.MULTILINE)
        if matches:
            metrics[key] = float(matches[-1])   # last occurrence = final value
    return metrics


# ============================================================
# Main: run RUNS experiments, collect results, report statistics
# ============================================================

results = defaultdict(list)   # metric_name → list of float values across runs

for run in range(RUNS):
    print(f"\n===== RUN {run + 1}/{RUNS} =====")

    # Launch training as a subprocess, merging stderr into stdout
    process = subprocess.run(
        ["python", "run_second_order.py"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    output = process.stdout
    print(output)   # echo training log to this process's stdout

    if len(output.strip()) == 0:
        print("WARNING: run_second_order.py produced no output")

    # Parse metrics from this run's output
    metrics = extract_metrics(output)

    for k, v in metrics.items():
        results[k].append(v)


# ============================================================
# Aggregate statistics: mean ± std across all runs
# ============================================================

stats = {}

for metric, values in results.items():
    values_np     = np.array(values)
    stats[metric] = (values_np.mean(), values_np.std())


# ============================================================
# Write results to disk
# ============================================================

outfile = f"{dataset}_results_tmp.txt"

with open(outfile, "w") as f:
    f.write(f"Dataset: {dataset}\n")
    f.write(f"Runs: {RUNS}\n\n")

    for metric, (mean, std) in stats.items():
        f.write(f"{metric}: mean={mean:.6f} std={std:.6f}\n")

print(f"\nSaved results to {outfile}")