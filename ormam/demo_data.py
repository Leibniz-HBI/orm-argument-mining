"""Synthetic demonstration corpus.

The original 1,300-tweet sample (``data/akw-sample-1300.csv``) is drawn
from the study's 6.8-million-tweet Twitter/X corpus. If that file is not
available (e.g., due to platform terms-of-service restrictions on tweet
redistribution), this module generates a clearly labeled *synthetic*
corpus with the same schema, so that every notebook can be executed
end-to-end.

The synthetic tweets are template-generated German micro-posts covering
pro/contra/no-stance statements with embedded value references, tweet
metadata (timestamps 2010-2022, author groups incl. 'gruene'), and reply
links forming small conversation trees. They mimic the *structure* of the
debate, not its empirical content: any substantive result computed on
synthetic data is meaningless and serves only to illustrate the mechanics
of the workflow.
"""

from __future__ import annotations

import random
from datetime import datetime, timedelta

import pandas as pd

from .config import RANDOM_SEED

# (template, stance, [values]) -- value spans are recoverable via substring
# search in notebook 03's simulated-annotation fallback.
_TEMPLATES = [
    ("Atomkraft ist ein unkalkulierbares Sicherheitsrisiko für uns alle.",
     "con", ["safety"]),
    ("Der Atommüll strahlt noch in einer Million Jahren, das ist unverantwortlich.",
     "con", ["nuclear_waste", "temporality"]),
    ("Kernkraft ist viel zu teuer, kein Investor baut ohne Subventionen.",
     "con", ["costs"]),
    ("Erneuerbare Energien sind längst günstiger als neue Reaktoren.",
     "con", ["renewable_energy", "costs"]),
    ("Die Atomlobby kauft sich schon wieder in die Politik ein.",
     "con", ["lobbyism"]),
    ("Uranabbau zerstört die Umwelt und macht uns von Russland abhängig.",
     "con", ["environment_protection", "autonomy"]),
    ("Atomkraftwerke sind Ziele für Anschläge und liefern Material für Atomwaffen.",
     "con", ["nuclear_weapons", "safety"]),
    ("Kernenergie ist CO2-arm und damit echter Klimaschutz.",
     "pro", ["climate_protection"]),
    ("Ohne Atomkraft verbrennen wir mehr Kohle und Gas, das schadet dem Klima.",
     "pro", ["fossil_fuels", "climate_protection"]),
    ("Kernkraft liefert zuverlässig Strom, auch wenn kein Wind weht.",
     "pro", ["reliability"]),
    ("Neue Reaktortypen sind eine Innovation, die den Atommüll sogar verwerten kann.",
     "pro", ["innovation", "nuclear_waste"]),
    ("Atomstrom macht uns unabhängig von Energieimporten.",
     "pro", ["autonomy"]),
    ("Die Wissenschaft ist sich einig: Kernkraft gehört zu den sichersten Energieformen.",
     "pro", ["scientific_authority", "safety"]),
    ("Laut IPCC ist Kernenergie nachhaltig und Teil der Lösung.",
     "pro", ["scientific_authority", "sustainability"]),
    ("Strahlung macht heute niemanden mehr krank, die Technik ist ausgereift.",
     "pro", ["health_effects", "innovation"]),
    ("Heute Debatte im Bundestag über die Zukunft der Kernenergie.",
     "nostance", []),
    ("Doku über die Geschichte der Atomkraft läuft gerade im TV.",
     "nostance", []),
    ("Wie viele Atomkraftwerke sind in Deutschland eigentlich noch am Netz?",
     "nostance", []),
    ("Die Umfrage zur Atomkraft ist online, Ergebnisse folgen nächste Woche.",
     "nostance", ["public_opinion"]),
    ("Mehrheit der Bevölkerung will laut Umfrage den Atomausstieg beibehalten.",
     "con", ["public_opinion"]),
]

_GROUPS = ["gruene"] * 2 + ["other_party"] * 2 + ["citizen"] * 8 + ["ngo"] * 2


def make_demo_corpus(n: int = 1300, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Generate a synthetic corpus with the canonical schema."""
    rng = random.Random(seed)
    start = datetime(2010, 1, 1)
    span_days = (datetime(2022, 12, 31) - start).days

    rows = []
    for i in range(1, n + 1):
        text, stance, values = rng.choice(_TEMPLATES)
        # Light surface variation so the corpus is not pure duplicates.
        prefix = rng.choice(["", "", "", "Klare Sache: ", "Mal ehrlich: ",
                             "Zum Thema Atomkraft: "])
        suffix = rng.choice(["", "", " #Atomkraft", " #Energiewende",
                             " @jemand https://t.co/xyz"])
        author_group = rng.choice(_GROUPS)
        # Greens post predominantly contra (mirrors Fig. 5 in the paper).
        if author_group == "gruene" and stance != "con" and rng.random() < 0.8:
            text, stance, values = rng.choice(
                [t for t in _TEMPLATES if t[1] == "con"]
            )
        created = start + timedelta(days=rng.randint(0, span_days),
                                    minutes=rng.randint(0, 1440))
        reply_to = rng.randint(1, i - 1) if i > 20 and rng.random() < 0.35 else None
        rows.append({
            "id": i,
            "text": prefix + text + suffix,
            "created_at": created.isoformat(),
            "author_id": f"user_{rng.randint(1, max(50, n // 10))}",
            "author_group": author_group,
            "reply_to_id": reply_to,
            # Ground-truth columns exist ONLY in the synthetic corpus and
            # are used to simulate annotation in notebook 03.
            "_synthetic_stance": stance,
            "_synthetic_values": ";".join(values),
        })
    df = pd.DataFrame(rows)
    df.attrs["synthetic"] = True
    return df
