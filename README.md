# Aspect-Based Argument Mining for Organizational Research

Companion code and data for:

> Fedtke, C., Wiedemann, G., & Besio, C. (2026). **Argument Mining for
> Organizational Research: A Computer-Aided Analysis of Organizational
> Talk.** *Organizational Research Methods.*
> https://doi.org/10.1177/10944281261453948

This repository operationalizes the paper's five-step **aspect-based
argument mining (ABAM)** workflow as a chain of documented Jupyter
notebooks, illustrated on a sample from the study's corpus of German
Twitter/X debates on nuclear energy (2010–2022).

---

## Why argument mining, in two paragraphs

Organizations talk. They justify decisions, claim legitimacy, and
position themselves toward stakeholders through *arguments*:
issue-specific **stances** ("we must phase out nuclear power") backed by
**justifying aspects** — above all, references to societal **values**
("…because reactor safety cannot be guaranteed"). Organizational
research has long treated such argumentation as central to legitimation,
decision-making, and sensemaking (Brunsson, 2007; Suchman, 1995; Weick
et al., 2005), but has mostly studied it through small-scale qualitative
analysis. Established computational methods scale, yet stay near the
text surface: topic models find *what* is talked about, sentiment
classifiers find *tone* — neither finds *who takes which position for
which reasons*.

**ABAM closes this gap.** It combines (A) *stance detection*, (B)
*aspect/value sequence tagging*, and (C) *pattern detection* over the
resulting structured data — including the support/attack relations that
reply threads form. Because natural-language arguments are usually
"incomplete" (claims with hints of justification rather than formal
premise–conclusion chains), ABAM deliberately targets issue-specific
stances and value references instead of formal argument schemes. The
result is a tabular representation of argumentative structure for
corpora of millions of units, ready for time-series analysis,
regression, network analysis — and for hand-off to interpretive methods
in mixed-method designs. The machine does not "understand" arguments:
it replicates, at scale, the human interpretations encoded in a codebook
and annotated training data. Everything in this repository is organized
around making that replication *valid, reliable, and auditable*.

## Who this repository is for

Tech-savvy researchers from the social sciences (organization studies,
communication research, political sociology, …) who want to

- **understand** the ABAM workflow hands-on, step by step,
- **reproduce** the mechanics of the paper's case study, and
- **adapt** the pipeline to their own issue, corpus, and category system.

Working knowledge of Python and pandas is assumed; prior NLP experience
is not. Every notebook explains the methodological *why* alongside the
code, flags quality gates (inter-rater reliability, classifier
performance), and states the epistemic status of each intermediate
artifact.

## Repository structure

```
├── notebooks/                          # the five-step workflow
│   ├── 01_data_collection_preprocessing.ipynb   # Step 1
│   ├── 02a_stance_candidate_sampling.ipynb      # Step 2, Task A
│   ├── 02b_aspect_candidate_sampling.ipynb      # Step 2, Task B
│   ├── 03_manual_annotation.ipynb               # Step 3 (+ IRR)
│   ├── 04_stance_and_aspect_modeling.ipynb      # Step 4 (Tasks A & B)
│   └── 05_final_prediction_analysis.ipynb       # Step 5 (Task C)
├── ormam/                              # shared, documented helper package
│   ├── config.py        # ALL design decisions in one place: issue,
│   │                    #   label sets, base model, seeds, quality gates
│   ├── preprocessing.py # cleaning, segmentation, input formatting
│   ├── annotation.py    # doccano round-trip, Cohen's kappa,
│   │                    #   Krippendorff's alpha, relaxed span agreement
│   ├── modeling.py      # fine-tuning, BIO alignment, sentence-level
│   │                    #   aspect evaluation, stratified sampling
│   ├── analysis.py      # time series, values→stance regression,
│   │                    #   reply support/attack typing, validation utils
│   └── demo_data.py     # synthetic fallback corpus (see "Data" below)
├── scripts/
│   └── 00_download_support_data.py     # X-Stance, AAC (+ UKP SAM notes)
├── data/
│   ├── README.md                       # data documentation & schema
│   ├── akw-sample-1300.csv             # 1,300-tweet sample (if licensed)
│   └── support/                        # downloaded support datasets
├── models/                             # fine-tuned checkpoints (created)
├── outputs/                            # all intermediate artifacts (created)
├── requirements.txt
└── CITATION.cff
```

## The workflow at a glance

| Step | Notebook | ABAM task | Input | Output |
|---|---|---|---|---|
| 1 | `01` | preparation | raw corpus | cleaned analysis units (`outputs/01_corpus.csv`) |
| 2 | `02a`, `02b` | pre-training & sampling (A, B) | corpus + support data | balanced annotation candidate pools |
| 3 | `03` | human coding | candidate pools | gold standard + IRR report |
| 4 | `04` | stance model (A), aspect tagger (B) | gold standard (+ support data) | fine-tuned models + evaluation |
| 5 | `05` | pattern detection (C) | full corpus + models + metadata | tabular ABAM results, figures, close-reading samples |

The notebooks form a strict chain — each reads the previous one's files
from `outputs/`. Figure 1 of the paper is the map; the notebooks are the
territory.

## Installation

```bash
git clone https://github.com/Leibniz-HBI/orm-argument-mining
cd orm-argument-mining
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# one-time: fetch public support datasets (X-Stance, AAC)
python scripts/00_download_support_data.py

jupyter lab
```

**Hardware.** Fine-tuning `xlm-roberta-base` is comfortable on a single
consumer GPU (≈4 GB VRAM at batch size 8) and *possible* on CPU with
patience. For a quick pipeline verification on any laptop, run with
`SMOKE_TEST=1 jupyter lab`: all notebooks then use tiny subsamples and
single epochs. Smoke-test results verify plumbing, never findings.

**Graceful degradation.** If `torch`/`transformers` are absent, the
notebooks fall back to TF-IDF baselines and keyword heuristics so the
*workflow* remains fully demonstrable — each fallback announces itself
and is explicitly marked as not research-grade. (The paper's discussion
of why surface-form models fail at stance detection applies.)

## Data

- **Target data.** `data/akw-sample-1300.csv` — a 1,300-tweet sample
  from the study's 6.8 M-tweet corpus (German-language tweets matching
  nuclear-energy key terms, 2010–2022, plus conversation threads).
  Twitter/X terms of service restrict redistribution of tweet content,
  and since the Academic API shutdown (spring 2023) re-hydration is no
  longer freely available. **If the file is absent, notebook 01
  generates a clearly labeled *synthetic* corpus** with identical schema
  (including reply trees and author groups), so the entire pipeline runs
  end-to-end anywhere. Synthetic results illustrate mechanics only.
- **Support data** for transfer learning (Step 2/4):
  [X-Stance](https://github.com/ZurichNLP/xstance) (Vamvas & Sennrich,
  2020; CC BY-NC 4.0),
  [Argument Aspect Corpus](https://github.com/Leibniz-HBI/argument-aspect-corpus-v1)
  (Ruckdeschel & Wiedemann, 2022; CC BY 4.0), and — by individual
  request from TU Darmstadt — the UKP Sentential Argument Mining corpus
  (Stab et al., 2018). See `data/README.md` for schemas and licenses.

## Adapting the workflow to your own study

Fix these design decisions first (they are the paper's pre-conditions,
and they all live in `ormam/config.py`):

1. **Data source & scale** — does your corpus plausibly contain enough
   argumentative units (thousands, not dozens)?
2. **Issue and categories** — define the issue string, the stance label
   set, and an initial value/aspect codebook. Expect to revise it: the
   original study extended the AAC's 12 categories to 17 after the
   first coding round.
3. **Annotation & compute resources** — at least two trained coders for
   the first rounds; GPU access or an LLM budget for Step 2.
4. **Theoretical lens** — decide *before* pattern-hunting how patterns
   will be interpreted (legitimation, sensemaking, framing, fields…);
   Table 4 of the paper maps integration paths per methodology.

Then work through the notebooks in order; each contains an "adaptation
notes" thread for non-Twitter genres (reports, transcripts, reviews),
including the sentence-with-context segmentation recipe for long
documents.

## Method quality gates (enforced and reported by the notebooks)

- **IRR:** proceed from double to single coding only at substantial
  agreement (Cohen's κ > 0.6); value categories are additionally
  screened per category with a *relaxed span metric* (presence-based
  Krippendorff's α).
- **Classifier performance:** micro-F1 ≳ 70 % before Step 5; per-class
  F1 reported; unreliable categories excluded (in the original study:
  *public opinion*) or flagged (*lobbyism, sustainability, reliability*).
- **Validation:** mandatory close reading of stratified samples, frequent
  span inspection per value, and author background checks before any
  substantive interpretation.

## Known limitations

Inherited from the method (see the paper's Discussion): ABAM needs large,
argument-rich corpora; platform data over-represents active users and
supports correlational claims only; irony and sarcasm challenge machines
*and* humans; and errors propagate across the pipeline steps — which is
why every notebook validates its own output before passing it on.
Generative LLMs are lowering the adaptation cost of Steps 2–4 rapidly
(zero-/few-shot labeling), but for bulk prediction on millions of units,
fine-tuned encoder models remain the accuracy/cost sweet spot.

## Citation

If you use this code, please cite the paper (see `CITATION.cff`):

```bibtex
@article{fedtke2026argument,
  title   = {Argument Mining for Organizational Research: A Computer-Aided
             Analysis of Organizational Talk},
  author  = {Fedtke, Cornelia and Wiedemann, Gregor and Besio, Cristina},
  journal = {Organizational Research Methods},
  year    = {2026},
  doi     = {10.1177/10944281261453948}
}
```

## Funding & license

Funded by the Federal Ministry of Research, Technology and Space
(BMFTR), project *FLACA* (16DKWN064B), and the Deutsche
Forschungsgemeinschaft (DFG), project *ReNEW* (442734315).
Code is released under the MIT License (see `LICENSE`).
