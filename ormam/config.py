"""Central configuration for the ABAM workflow.

All notebooks import from this module so that design decisions
(analysis issue, label sets, model choice, random seed, file locations)
are defined in exactly one place. When adapting the workflow to a new
study, this file is the first thing to edit.

References
----------
Fedtke, C., Wiedemann, G., & Besio, C. (2026). Argument Mining for
Organizational Research: A Computer-Aided Analysis of Organizational
Talk. Organizational Research Methods.
https://doi.org/10.1177/10944281261453948
"""

from __future__ import annotations

import os
import random
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths (resolved relative to the repository root, independent of the CWD)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SUPPORT_DIR = DATA_DIR / "support"
MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"

for _d in (DATA_DIR, SUPPORT_DIR, MODELS_DIR, OUTPUTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# The demonstration corpus shipped with the repository: a 1,300-tweet
# sample from the German nuclear energy debate (see data/README.md).
TARGET_CORPUS = DATA_DIR / "akw-sample-1300.csv"

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_SEED = 42

# Set SMOKE_TEST=1 in the environment to run every notebook end-to-end in
# a few minutes on a CPU (tiny subsamples, one training epoch). Results in
# smoke-test mode are for pipeline verification only, never for analysis.
SMOKE_TEST = os.environ.get("SMOKE_TEST", "0") == "1"


def set_seed(seed: int = RANDOM_SEED) -> None:
    """Seed Python, NumPy and (if installed) PyTorch RNGs.

    Note: full determinism on GPU additionally requires
    ``torch.use_deterministic_algorithms(True)`` and CUDA workspace
    settings; for social-science replication purposes, seeding plus
    reporting of package versions is usually the practical standard.
    """
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# ---------------------------------------------------------------------------
# Design decision 1: the thematic issue
# ---------------------------------------------------------------------------
# Stances are always defined *relative to an issue*. The issue string is
# prepended to classifier inputs ("<issue>[SEP]<text>") so that models
# trained on multi-issue support data learn issue-conditional stance cues.
ISSUE_DE = "Sollten wir Atomkraft zur Energiegewinnung in Deutschland nutzen?"
ISSUE_EN = "Should we use nuclear power for energy production in Germany?"

# ---------------------------------------------------------------------------
# Design decision 2: stance label set (Task A)
# ---------------------------------------------------------------------------
STANCE_LABELS = ["con", "nostance", "pro"]
STANCE2ID = {label: i for i, label in enumerate(STANCE_LABELS)}
ID2STANCE = {i: label for label, i in STANCE2ID.items()}

# ---------------------------------------------------------------------------
# Design decision 3: value/aspect categories (Task B)
# ---------------------------------------------------------------------------
# The 17 issue-specific value categories of the nuclear energy codebook
# (Table 3 in the paper). "public_opinion" is retained for annotation but
# excluded from substantive analysis due to insufficient reliability
# (Krippendorff's alpha = .25, F1 = 38% in the original study).
VALUE_CATEGORIES = [
    "autonomy",
    "climate_protection",
    "costs",
    "environment_protection",
    "fossil_fuels",
    "health_effects",
    "innovation",
    "lobbyism",
    "nuclear_waste",
    "nuclear_weapons",
    "public_opinion",
    "reliability",
    "renewable_energy",
    "safety",
    "scientific_authority",
    "sustainability",
    "temporality",
]
EXCLUDED_FROM_ANALYSIS = {"public_opinion"}

# BIO tagging scheme for aspect sequence tagging.
BIO_LABELS = ["O"] + [f"{p}-{c}" for c in VALUE_CATEGORIES for p in ("B", "I")]
BIO2ID = {label: i for i, label in enumerate(BIO_LABELS)}
ID2BIO = {i: label for label, i in BIO2ID.items()}

# ---------------------------------------------------------------------------
# Design decision 4: base model and training defaults
# ---------------------------------------------------------------------------
# Multilingual encoder for cross-language transfer (German target data,
# largely English support data). For English-only projects, DeBERTaV3 or
# ModernBERT are stronger choices (see paper, Step 4).
BASE_MODEL = "xlm-roberta-base"
MAX_SEQ_LENGTH = 256

# Fine-tuning defaults, following footnote 1 of the paper. The learning
# rate given there (5e-7) is conservative; 2e-5 is the common default for
# BERT-like fine-tuning and converges much faster on small datasets. Both
# are exposed here; the notebooks use LEARNING_RATE.
LEARNING_RATE = 2e-5
PAPER_LEARNING_RATE = 5e-7
WARMUP_RATIO = 0.1
BATCH_SIZE = 8
NUM_EPOCHS = 1 if SMOKE_TEST else 10

# Quality gates used throughout the workflow (see paper, Steps 3-4):
# below these thresholds, iterate (refine codebook, annotate more data,
# tune hyperparameters) instead of moving on.
MIN_IRR_KAPPA = 0.6          # substantial agreement (Landis & Koch, 1977)
MIN_CLASSIFIER_F1 = 0.70     # micro F1 gate for downstream analysis
