"""Download and prepare support data for the ABAM notebook workflow.

The notebooks can be run with the included tweet sample alone. This script adds
support resources that are useful for candidate sampling, annotation design, and
model adaptation when network access and dataset licenses allow it.
"""

from __future__ import annotations

import csv
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SUPPORT_DIR = DATA_DIR / "support"


DOWNLOADS = [
    {
        "name": "xstance",
        "url": "https://zenodo.org/records/3831317/files/ZurichNLP/xstance-v1.0.0.zip?download=1",
        "filename": "xstance-v1.0.0.zip",
        "description": "Multilingual stance detection support corpus.",
        "citation": "Vamvas & Sennrich (2020), DOI: 10.5281/zenodo.3831317",
    },
    {
        "name": "aac_ne_conll",
        "url": "https://zenodo.org/records/7525183/files/ne_conll_gold_chunk.txt?download=1",
        "filename": "aac_ne_conll_gold_chunk.txt",
        "description": "Token-level Argument Aspect Corpus support data for nuclear energy.",
        "citation": "Ruckdeschel & Wiedemann (2022), DOI: 10.5281/zenodo.7525183",
    },
    {
        "name": "aac_ne_guidelines",
        "url": "https://zenodo.org/records/7525183/files/AAC_NE_Guidelines.md?download=1",
        "filename": "aac_ne_guidelines.md",
        "description": "Annotation guidelines for the nuclear-energy subset of the Argument Aspect Corpus.",
        "citation": "Ruckdeschel & Wiedemann (2022), DOI: 10.5281/zenodo.7525183",
    },
]


MANUAL_RESOURCES = [
    {
        "name": "ukp_sentential_argument_mining",
        "access_url": "https://tudatalib.ulb.tu-darmstadt.de/handle/tudatalib/2345",
        "description": "Cross-topic sentential argument mining corpus. The repository may require a request-copy flow for the archive.",
        "citation": "Stab et al. (2018), DOI: 10.18653/v1/D18-1402",
    },
    {
        "name": "argument_aspect_corpus",
        "access_url": "https://aclanthology.org/2022.argmining-1.12/",
        "description": "Full Argument Aspect Corpus landing page with all topic-specific files and guidelines.",
        "citation": "Ruckdeschel & Wiedemann (2022), DOI: 10.5281/zenodo.7525183",
    },
]


VALUE_CATEGORIES = [
    ("ZEITLICHE_DIMENSION", "Timing, phase-out, duration, future orientation"),
    ("ZUVERLAESSIGKEIT", "Reliability of supply, dependability, stability"),
    ("SICHERHEIT_UND_UNFAELLE", "Safety, accidents, risk, security incidents"),
    ("KOSTEN", "Costs, prices, economic burden, profits"),
    ("KLIMASCHUTZ", "Climate protection, emissions, decarbonization"),
    ("AUTONOMIE_ABHAENGIGKEIT", "Autonomy, dependency, imports, sovereignty"),
    ("TECHNOLOGISCHE_INNOVATION", "Technological progress, innovation, modernization"),
    ("WISSENSCHAFTLICHKEIT", "Science, evidence, expertise, studies"),
    ("ERNEUERBARE_ENERGIEN", "Renewables, energy transition, alternatives"),
    ("OEFFENTLICHE_MEINUNG", "Public opinion, social acceptance, protests"),
    ("ABFALL_ATOMMUELL", "Nuclear waste, storage, disposal"),
    ("GESUNDHEITLICHE_AUSWIRKUNGEN", "Health consequences and exposure"),
    ("FOSSILE_BRENNSTOFFE", "Coal, gas, oil, fossil alternatives"),
    ("NACHHALTIGKEIT", "Sustainability and long-term viability"),
    ("UMWELTSCHUTZ", "Environmental protection beyond climate"),
    ("LOBBYISMUS", "Lobbying, interest groups, influence"),
    ("WAFFEN", "Weapons, military or proliferation arguments"),
]


def download(url: str, destination: Path) -> dict[str, str]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        return {"status": "exists", "path": str(destination)}

    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            with destination.open("wb") as handle:
                handle.write(response.read())
    except (urllib.error.URLError, TimeoutError) as exc:
        return {"status": "failed", "error": str(exc), "path": str(destination)}

    return {"status": "downloaded", "path": str(destination)}


def write_value_schema(path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["label", "description"])
        writer.writerows(VALUE_CATEGORIES)


def write_stance_schema(path: Path) -> None:
    rows = [
        ("pro", "The text supports nuclear energy or an extension of nuclear power use."),
        ("con", "The text opposes nuclear energy or argues for restriction/phase-out."),
        ("nostance", "The text does not express a clear stance on the issue."),
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["label", "description"])
        writer.writerows(rows)


def write_codebook_seed(path: Path) -> None:
    path.write_text(
        """# ABAM Annotation Codebook Seed

Issue: Nuclear energy in Germany

Stance labels:
- pro: support for nuclear energy, lifetime extension, or nuclear as a useful option.
- con: opposition to nuclear energy, phase-out support, or emphasis on harm/risk.
- nostance: no clear argumentative stance toward the issue.

Aspect spans:
Mark the shortest text span that expresses a value reference. Multiple spans may
be marked in one text. Prefer explicit phrases over broad sentence-level spans.

Use `data/support/value_categories.csv` as the initial value inventory and refine
the definitions with examples from the target data during annotation pre-tests.
""",
        encoding="utf-8",
    )


def main() -> int:
    SUPPORT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {"downloads": [], "manual_resources": MANUAL_RESOURCES}

    for item in DOWNLOADS:
        destination = SUPPORT_DIR / item["filename"]
        result = download(item["url"], destination)
        manifest["downloads"].append({**item, **result})
        print(f"{item['name']}: {result['status']} -> {result.get('path', '')}")
        if "error" in result:
            print(f"  {result['error']}", file=sys.stderr)

    write_value_schema(SUPPORT_DIR / "value_categories.csv")
    write_stance_schema(SUPPORT_DIR / "stance_label_schema.csv")
    write_codebook_seed(SUPPORT_DIR / "annotation_codebook_seed.md")

    (SUPPORT_DIR / "support_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Support metadata written to {SUPPORT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
