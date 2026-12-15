"""Les colonnes presentes revelent-elles cible/faute ? Lecture seule."""
from collections import Counter, defaultdict
from pathlib import Path
import pyarrow.parquet as pq

root = Path("data/external/RCAEval")
for fam in ("re2ob", "re2ss", "re2tt"):
    dirs = sorted(d for d in root.rglob(f"{fam}_*")
                  if d.is_dir() and ".cache" not in d.parts and (d / "metrics.parquet").exists())
    noerr, sig = [], defaultdict(set)
    for d in dirs:
        names = frozenset(c for c in pq.read_schema(d / "metrics.parquet").names if c != "time")
        _, tgt, fault, rep = d.name.split("_")
        if not any(c.endswith("_error") for c in names):
            noerr.append(d.name)
        sig[names].add((tgt, fault))
    print(f"\n##### {fam}")
    print("sans _error:", Counter(n.split('_')[1] + '/' + n.split('_')[2] for n in noerr))
    pure = sum(1 for s in sig.values() if len(s) == 1)
    print(f"ensembles de colonnes -> {len(sig)} signatures, dont {pure} associees a UN seul (cible,faute)")
    print("taille moyenne des groupes (scenarios par signature):",
          round(len(dirs) / len(sig), 2))
