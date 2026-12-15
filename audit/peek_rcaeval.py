"""Inspection lecture seule d'un scenario par systeme RCAEval."""
from pathlib import Path
import pandas as pd

root = Path("data/external/RCAEval")

def scenarios(fam):
    return sorted(d for d in root.rglob(f"{fam}_*")
                  if d.is_dir() and ".cache" not in d.parts and (d / "metrics.parquet").exists())

for fam in ("re2ob", "re2ss", "re2tt"):
    dirs = scenarios(fam)
    print(f"\n##### {fam}: {len(dirs)} scenarios (hors .cache)")
    if not dirs:
        continue
    d = dirs[0]
    print("dossier:", d)
    print("fichiers:", [(f.name, f.stat().st_size) for f in d.iterdir()])
    t0 = (d / "inject_time.txt").read_text().strip()
    print("inject_time:", t0)
    m = pd.read_parquet(d / "metrics.parquet")
    print("metrics shape:", m.shape, "| colonnes[:12]:", list(m.columns)[:12])
    if "time" in m.columns:
        print("time min/max:", m["time"].min(), m["time"].max(), "| dtype:", m["time"].dtype)
    for name in ("logs.parquet", "traces.parquet"):
        p = d / name
        if p.exists():
            x = pd.read_parquet(p)
            print(name, "shape:", x.shape, "| colonnes:", list(x.columns))
        else:
            print(name, "ABSENT")
    print("exemples:", [c for c in m.columns if c != "time"][:6])
