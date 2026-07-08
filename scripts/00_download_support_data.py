#!/usr/bin/env python3
"""Download the public support datasets used for transfer learning (Step 2).

Support datasets
----------------
* **X-Stance** (Vamvas & Sennrich, 2020): ~67k multilingual (de/fr/it)
  comments on >150 political issues from the Swiss voting-advice platform
  Smartvote. Used to pre-train the stance-detection candidate model.
  License: CC BY-NC 4.0.
* **Argument Aspect Corpus, AAC** (Ruckdeschel & Wiedemann, 2022): ~5k
  argumentative sentences from four topics (incl. nuclear energy) with
  aspect span annotations in CoNLL format. Used to pre-train the aspect
  sequence tagger. License: CC BY 4.0.
* **UKP Sentential Argument Mining corpus** (Stab et al., 2018): ~25k
  argumentative sentences on eight controversial topics. Its license
  requires an individual request to TU Darmstadt, so this script cannot
  download it; instructions are printed instead. The workflow runs
  without it (X-Stance alone is a sufficient stance support set).

Usage
-----
    python scripts/00_download_support_data.py [--force]

Files are stored under ``data/support/`` and downloads are skipped when
the target already exists (idempotent), unless ``--force`` is given.
"""

from __future__ import annotations

import argparse
import io
import sys
import time
import zipfile
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
SUPPORT = ROOT / "data" / "support"
SUPPORT.mkdir(parents=True, exist_ok=True)

XSTANCE_URLS = [
    # Candidate mirrors; the first reachable one is used.
    "https://github.com/ZurichNLP/xstance/raw/master/data/xstance-data-v1.0.zip",
    "https://raw.githubusercontent.com/ZurichNLP/xstance/master/data/xstance-data-v1.0.zip",
]
AAC_ZIP_URLS = [
    "https://github.com/Leibniz-HBI/argument-aspect-corpus-v1/archive/refs/heads/main.zip",
]

UKP_SAM_NOTE = """
UKP Sentential Argument Mining corpus (Stab et al., 2018)
---------------------------------------------------------
The UKP SAM corpus is distributed under a license that requires an
individual data request. Request it from the UKP Lab, TU Darmstadt:
  https://tudatalib.ulb.tu-darmstadt.de/handle/tudatalib/2345
After approval, place the extracted files under:
  data/support/ukp-sam/
The notebooks detect its presence automatically; if absent, X-Stance is
used as the sole stance support dataset.
"""


def fetch(url: str, retries: int = 3, timeout: int = 60) -> bytes:
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = Request(url, headers={"User-Agent": "orm-argument-mining"})
            with urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except (HTTPError, URLError, TimeoutError) as err:  # noqa: PERF203
            last_err = err
            wait = 2 ** attempt
            print(f"  attempt {attempt}/{retries} failed ({err}); "
                  f"retrying in {wait}s ...")
            time.sleep(wait)
    raise RuntimeError(f"Could not download {url}: {last_err}")


def download_zip(urls: list[str], dest_dir: Path, name: str,
                 force: bool) -> bool:
    marker = dest_dir / ".complete"
    if marker.exists() and not force:
        print(f"[skip] {name} already present at {dest_dir}")
        return True
    for url in urls:
        print(f"[get ] {name} from {url}")
        try:
            payload = fetch(url)
        except RuntimeError as err:
            print(f"  {err}")
            continue
        dest_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(payload)) as zf:
            zf.extractall(dest_dir)
        marker.write_text("ok\n")
        print(f"[done] {name} -> {dest_dir}")
        return True
    print(f"[FAIL] {name}: no mirror reachable. Download manually and "
          f"extract into {dest_dir}")
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true",
                        help="re-download even if files exist")
    args = parser.parse_args()

    ok = True
    ok &= download_zip(XSTANCE_URLS, SUPPORT / "xstance", "X-Stance",
                       args.force)
    ok &= download_zip(AAC_ZIP_URLS, SUPPORT / "aac",
                       "Argument Aspect Corpus (AAC)", args.force)
    print(UKP_SAM_NOTE)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
