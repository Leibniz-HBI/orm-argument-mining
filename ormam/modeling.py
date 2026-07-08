"""Steps 2 & 4 helpers: transformer fine-tuning and evaluation.

Design notes
------------
* **Task A (stance)** is a text-pair classification task: the issue (and,
  for support data, the respective issue of each example) is encoded as
  the first segment, the argument candidate as the second.
* **Task B (aspects)** is token classification with BIO tags derived from
  character-level span annotations via the tokenizer's offset mapping.
* Evaluation of Task B follows the paper's recommendation to report
  **sentence-level (presence-based) scores** rather than exact span
  matches, because boundary-exact matching understates practically
  useful performance.
* All training helpers degrade gracefully: if ``torch``/``transformers``
  are unavailable, the notebooks fall back to a scikit-learn TF-IDF
  baseline so the full workflow remains demonstrable (with a clear
  warning that baseline quality is not sufficient for research use).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .config import (BASE_MODEL, BATCH_SIZE, BIO2ID, ID2BIO, LEARNING_RATE,
                     MAX_SEQ_LENGTH, NUM_EPOCHS, RANDOM_SEED, SMOKE_TEST,
                     STANCE2ID, VALUE_CATEGORIES, WARMUP_RATIO, set_seed)

Span = Tuple[int, int, str]


def make_training_args(**kwargs):
    """TrainingArguments with compatibility across transformers versions
    (``eval_strategy`` was named ``evaluation_strategy`` before v4.41)."""
    from transformers import TrainingArguments

    try:
        return TrainingArguments(**kwargs)
    except TypeError:
        if "eval_strategy" in kwargs:
            kwargs["evaluation_strategy"] = kwargs.pop("eval_strategy")
        return TrainingArguments(**kwargs)


def transformers_available() -> bool:
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401

        return True
    except ImportError:
        return False


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def classification_metrics(y_true, y_pred, labels: Sequence[str]) -> Dict:
    """Micro/macro F1, per-class F1 and MCC, as recommended in Step 4."""
    from sklearn.metrics import (classification_report, f1_score,
                                 matthews_corrcoef)

    report = classification_report(y_true, y_pred, labels=list(labels),
                                   output_dict=True, zero_division=0)
    return {
        "micro_f1": f1_score(y_true, y_pred, average="micro",
                             zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro",
                             zero_division=0),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "per_class": {l: report[l]["f1-score"] for l in labels
                      if l in report},
    }


def sentence_level_aspect_metrics(
    true_presence: pd.DataFrame, pred_presence: pd.DataFrame
) -> pd.DataFrame:
    """Presence-based P/R/F1 per value category (relaxed evaluation).

    Both inputs are unit x category binary matrices. A predicted span
    counts as correct if the unit truly contains that category anywhere.
    """
    from sklearn.metrics import f1_score, precision_score, recall_score

    rows = []
    for cat in true_presence.columns:
        yt, yp = true_presence[cat].values, pred_presence[cat].values
        rows.append({
            "value": cat,
            "support": int(yt.sum()),
            "precision": precision_score(yt, yp, zero_division=0),
            "recall": recall_score(yt, yp, zero_division=0),
            "f1": f1_score(yt, yp, zero_division=0),
        })
    return pd.DataFrame(rows).sort_values("f1", ascending=False)


# ---------------------------------------------------------------------------
# BIO alignment for aspect sequence tagging
# ---------------------------------------------------------------------------
def spans_to_bio(text: str, spans: List[Span], tokenizer,
                 max_length: int = MAX_SEQ_LENGTH):
    """Convert character spans to token-level BIO labels via offset mapping.

    Special tokens receive the ignore index -100 so they do not enter the
    loss; the shortest-substring coding rule from the codebook is
    preserved because alignment is purely offset-based.
    """
    enc = tokenizer(text, truncation=True, max_length=max_length,
                    return_offsets_mapping=True)
    labels = []
    for (start, end) in enc["offset_mapping"]:
        if start == end:  # special token
            labels.append(-100)
            continue
        tag = "O"
        for (s, e, cat) in spans:
            if start >= s and end <= e:
                tag = ("B-" if start == s else "I-") + cat
                break
            if start < e and end > s:  # partial overlap -> inside
                tag = "I-" + cat
                break
        labels.append(BIO2ID.get(tag, BIO2ID["O"]))
    enc["labels"] = labels
    enc.pop("offset_mapping")
    return enc


def bio_predictions_to_presence(pred_label_ids: np.ndarray,
                                attention_mask: np.ndarray) -> Dict[str, int]:
    """Reduce a BIO prediction sequence to per-category presence flags."""
    present = set()
    for lid, m in zip(pred_label_ids, attention_mask):
        if m == 0 or lid < 0:
            continue
        tag = ID2BIO.get(int(lid), "O")
        if tag != "O":
            present.add(tag.split("-", 1)[1])
    return {c: int(c in present) for c in VALUE_CATEGORIES}


# ---------------------------------------------------------------------------
# Training wrappers
# ---------------------------------------------------------------------------
def finetune_sequence_classifier(
    train_texts: Sequence[str], train_labels: Sequence[int],
    eval_texts: Sequence[str], eval_labels: Sequence[int],
    num_labels: int, output_dir: Path,
    base_model: str = BASE_MODEL,
    support: Optional[Tuple[Sequence[str], Sequence[int]]] = None,
    epochs: int = NUM_EPOCHS,
):
    """Fine-tune a BERT-like classifier (optionally with mixed support data).

    Multi-task learning proper (shared encoder, separate heads) is the
    recommended setup when target data is much smaller than support data
    (Weller et al., 2022). As a robust, dependency-light approximation
    that works whenever target and support share the same label space,
    this helper *mixes* support examples into the training set, which
    empirically provides much of the regularization benefit. For separate
    label spaces, use intermediate fine-tuning: call this function on the
    support data first, then pass the resulting checkpoint as
    ``base_model`` for a second call on the target data.
    """
    if not transformers_available():
        raise RuntimeError("torch/transformers not installed - use the "
                           "TF-IDF baseline fallback in the notebook.")
    import torch
    from torch.utils.data import Dataset
    from transformers import (AutoModelForSequenceClassification,
                              AutoTokenizer, Trainer)

    set_seed(RANDOM_SEED)
    tokenizer = AutoTokenizer.from_pretrained(base_model)

    texts = list(train_texts)
    labels = list(train_labels)
    if support is not None:
        texts += list(support[0])
        labels += list(support[1])

    class DS(Dataset):
        def __init__(self, t, y):
            self.enc = tokenizer(list(t), truncation=True,
                                 max_length=MAX_SEQ_LENGTH)
            self.y = list(y)

        def __len__(self):
            return len(self.y)

        def __getitem__(self, i):
            item = {k: torch.tensor(v[i]) for k, v in self.enc.items()}
            item["labels"] = torch.tensor(self.y[i])
            return item

    model = AutoModelForSequenceClassification.from_pretrained(
        base_model, num_labels=num_labels)
    args = make_training_args(
        output_dir=str(output_dir), seed=RANDOM_SEED,
        learning_rate=LEARNING_RATE, warmup_ratio=WARMUP_RATIO,
        per_device_train_batch_size=BATCH_SIZE,
        num_train_epochs=1 if SMOKE_TEST else epochs,
        eval_strategy="epoch", save_strategy="epoch",
        load_best_model_at_end=True, metric_for_best_model="eval_loss",
        logging_steps=50, report_to=[],
    )
    from transformers import DataCollatorWithPadding

    trainer = Trainer(model=model, args=args,
                      train_dataset=DS(texts, labels),
                      eval_dataset=DS(eval_texts, eval_labels),
                      data_collator=DataCollatorWithPadding(tokenizer))
    trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    return trainer


def tfidf_baseline(train_texts, train_labels, seed: int = RANDOM_SEED):
    """TF-IDF + logistic regression fallback classifier.

    Only a *pipeline placeholder* for environments without GPU/torch:
    surface-form features cannot capture the contextual semantics that
    stance detection requires (see the paper's discussion of why
    sentiment-style classifiers do not transfer to stances).
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    pipe = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(max_iter=2000, class_weight="balanced",
                           random_state=seed),
    )
    pipe.fit(list(train_texts), list(train_labels))
    return pipe


def stratified_candidate_sample(df: pd.DataFrame, label_col: str,
                                n_per_label: int,
                                seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Balanced sampling of annotation candidates per predicted label.

    This is the core trick of Step 2: because argumentative units are
    rare in random samples, preliminary machine labels are used to
    *stratify* the annotation sample so that human coding effort is spent
    on a balanced pool rather than mostly non-argumentative noise.
    """
    parts = []
    for label, grp in df.groupby(label_col):
        parts.append(grp.sample(min(n_per_label, len(grp)),
                                random_state=seed))
    out = pd.concat(parts).sample(frac=1.0, random_state=seed)
    return out.reset_index(drop=True)
