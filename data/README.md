# Data

## Target corpus: `akw-sample-1300.csv`

A 1,300-tweet random sample from the study's corpus of German-language
Twitter/X posts on nuclear energy (2010–2022). Collection: Twitter
Search API v2, ISO language `de`, matching at least one of the key terms
`Kernenergie*, Atomenergie*, Nuklearenergie*, Atomkraft*, Kernkraft*,
Atomausstieg*, Atomverzicht*`, plus complete conversation threads where
at least two tweets matched.

**Redistribution note.** Twitter/X terms of service restrict sharing
tweet content; depending on the distribution channel this file may
contain only tweet IDs or may be absent. Notebook 01 detects its absence
and generates a clearly labeled **synthetic** demonstration corpus with
the same schema (`ormam/demo_data.py`), so that the full pipeline
remains executable. Synthetic data illustrates the workflow's mechanics
only — never interpret its outputs substantively.

### Canonical schema (produced by `ormam.preprocessing.standardize_corpus`)

| column | type | meaning |
|---|---|---|
| `id` | int/str | unique unit identifier |
| `text` | str | raw text |
| `created_at` | datetime (UTC) | publication timestamp |
| `author_id` | str | pseudonymous author handle/ID |
| `author_group` | str | organizational grouping (e.g. `gruene`, `citizen`) |
| `reply_to_id` | id or NA | parent unit in the conversation tree |

Loader tolerance: common alternative column names (`tweet_id`,
`full_text`, `in_reply_to_status_id`, …) are mapped automatically.

## Support datasets (`data/support/`, fetched by `scripts/00_download_support_data.py`)

| dataset | task | size | license | source |
|---|---|---|---|---|
| X-Stance (Vamvas & Sennrich, 2020) | stance detection | ~67k comments, >150 issues, de/fr/it | CC BY-NC 4.0 | github.com/ZurichNLP/xstance |
| Argument Aspect Corpus v1 (Ruckdeschel & Wiedemann, 2022) | aspect spans | ~5k sentences, 4 topics | CC BY 4.0 | github.com/Leibniz-HBI/argument-aspect-corpus-v1 |
| UKP Sentential AM (Stab et al., 2018) | stance/argument detection | ~25k sentences, 8 topics | on request | TU Darmstadt (see script output for instructions) |

## Annotations (`data/annotations/`, user-provided)

Place doccano exports here to feed notebook 03:

```
data/annotations/stance_coderA.jsonl   # doccano classification export
data/annotations/stance_coderB.jsonl
data/annotations/aspect_coderA.jsonl   # doccano sequence-labeling export
data/annotations/aspect_coderB.jsonl
```

If absent, notebook 03 simulates two coders from the synthetic corpus's
ground truth so that all IRR computations can be demonstrated.
