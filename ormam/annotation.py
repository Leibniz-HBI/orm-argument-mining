"""Step 3 helpers: annotation round-trips and inter-rater reliability.

Two methodological choices from the paper are implemented here:

1. **Stances** are coded on the whole text unit; agreement is reported as
   Cohen's kappa (two coders) or Krippendorff's alpha (>= 2 coders,
   handles missing codes).
2. **Value references** are coded as token spans, but exact span
   boundaries are notoriously unreliable to annotate. Agreement is
   therefore computed with a *relaxed* metric: two coders agree on a unit
   if they marked the *presence of the same value category* anywhere in
   the unit, regardless of exact span boundaries.
"""

from __future__ import annotations

import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import pandas as pd

Span = Tuple[int, int, str]  # (start_char, end_char, category)


# ---------------------------------------------------------------------------
# Export / import for annotation tools
# ---------------------------------------------------------------------------
def to_doccano_jsonl(df: pd.DataFrame, path: Path, text_col: str = "text_clean",
                     meta_cols: Sequence[str] = ("id", "pre_stance",
                                                 "pre_aspect")) -> None:
    """Write annotation candidates in doccano's JSONL import format.

    Preliminary machine labels are exported as *metadata*, not as
    pre-annotations: coders should not be anchored on the model's guess
    (pre-annotation bias), but the metadata allows stratified progress
    monitoring.
    """
    with open(path, "w", encoding="utf-8") as f:
        for _, row in df.iterrows():
            record = {"text": row[text_col], "label": [],
                      "meta": {c: _jsonable(row[c]) for c in meta_cols
                               if c in df.columns}}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Wrote {len(df)} candidates to {path}")


def _jsonable(v):
    try:
        json.dumps(v)
        return v
    except TypeError:
        return str(v)


def from_doccano_jsonl(path: Path) -> pd.DataFrame:
    """Read doccano sequence-labeling exports.

    Expects one JSON object per line with keys ``text`` and ``label``
    (list of ``[start, end, category]``), plus optional ``meta``.
    Document-level stance codes exported from a doccano classification
    project use the key ``label`` with a list of strings instead; both
    variants are handled.
    """
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            labels = rec.get("label", [])
            spans = [tuple(l) for l in labels if isinstance(l, (list, tuple))]
            classes = [l for l in labels if isinstance(l, str)]
            rows.append({
                "text": rec.get("text", ""),
                "spans": spans,
                "classes": classes,
                **{f"meta_{k}": v for k, v in rec.get("meta", {}).items()},
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Inter-rater reliability
# ---------------------------------------------------------------------------
def cohen_kappa(a: Sequence, b: Sequence) -> float:
    """Cohen's kappa for two coders on nominal codes."""
    from sklearn.metrics import cohen_kappa_score

    return float(cohen_kappa_score(list(a), list(b)))


def krippendorff_alpha_nominal(codes_by_coder: Dict[str, Sequence]) -> float:
    """Krippendorff's alpha (nominal) for >= 2 coders; ``None`` = missing.

    Uses the ``krippendorff`` package when installed, otherwise a small
    self-contained implementation of the coincidence-matrix formulation.
    """
    coders = list(codes_by_coder)
    n_units = len(codes_by_coder[coders[0]])
    matrix = [[codes_by_coder[c][u] for c in coders] for u in range(n_units)]
    try:
        import krippendorff
        import numpy as np

        values = sorted({v for row in matrix for v in row if v is not None})
        vmap = {v: i for i, v in enumerate(values)}
        arr = np.array([[vmap.get(v, np.nan) if v is not None else np.nan
                         for v in col]
                        for col in zip(*matrix)], dtype=float)
        return float(
            krippendorff.alpha(reliability_data=arr,
                               level_of_measurement="nominal")
        )
    except ImportError:
        return _alpha_fallback(matrix)


def _alpha_fallback(matrix: List[List]) -> float:
    """Minimal nominal-alpha implementation (Krippendorff, 2004)."""
    o = defaultdict(float)  # observed coincidences
    n_total = 0.0
    for unit in matrix:
        vals = [v for v in unit if v is not None]
        m = len(vals)
        if m < 2:
            continue
        n_total += m
        for i, vi in enumerate(vals):
            for j, vj in enumerate(vals):
                if i != j:
                    o[(vi, vj)] += 1.0 / (m - 1)
    if n_total == 0:
        return float("nan")
    n_c = defaultdict(float)
    for (vi, _vj), cnt in o.items():
        n_c[vi] += cnt
    d_o = sum(cnt for (vi, vj), cnt in o.items() if vi != vj)
    d_e = sum(n_c[vi] * n_c[vj] for vi in n_c for vj in n_c if vi != vj) / (
        n_total - 1
    )
    return 1.0 - d_o / d_e if d_e else float("nan")


def spans_to_presence(spans: Iterable[Span],
                      categories: Sequence[str]) -> Dict[str, int]:
    """Reduce span annotations of one unit to per-category presence flags."""
    present = {s[2] for s in spans}
    return {c: int(c in present) for c in categories}


def relaxed_span_agreement(
    spans_by_coder: Dict[str, List[List[Span]]],
    categories: Sequence[str],
) -> pd.DataFrame:
    """Relaxed IRR for span annotations, per value category.

    For every category, each unit is reduced to a binary presence code
    per coder, and Krippendorff's alpha is computed over these codes.
    This operationalizes the paper's recommendation to treat overlapping
    or co-present spans of the same category as agreement instead of
    requiring exact boundary matches.
    """
    coders = list(spans_by_coder)
    n_units = len(spans_by_coder[coders[0]])
    records = []
    for cat in categories:
        codes = {
            coder: [spans_to_presence(spans_by_coder[coder][u],
                                      [cat])[cat]
                    for u in range(n_units)]
            for coder in coders
        }
        alpha = krippendorff_alpha_nominal(codes)
        pos = sum(sum(v) for v in codes.values())
        records.append({"value": cat, "alpha": alpha,
                        "n_positive_codes": pos})
    return pd.DataFrame(records).sort_values("alpha", ascending=False)


def pairwise_stance_kappa(codes_by_coder: Dict[str, Sequence]) -> pd.DataFrame:
    """Cohen's kappa for every coder pair (diagnostic for coder training)."""
    rows = []
    for a, b in combinations(codes_by_coder, 2):
        pairs = [(x, y) for x, y in zip(codes_by_coder[a], codes_by_coder[b])
                 if x is not None and y is not None]
        if pairs:
            xa, xb = zip(*pairs)
            rows.append({"coder_a": a, "coder_b": b, "n": len(pairs),
                         "kappa": cohen_kappa(xa, xb)})
    return pd.DataFrame(rows)
