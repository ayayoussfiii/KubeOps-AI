"""Schema des metriques RCAEval: colonnes, suffixes, coherence dossier/colonnes. Lecture seule."""
import json
from collections import Counter
from pathlib import Path
import pyarrow.parquet as pq

root = Path("data/external/RCAEval")
out = {}
for fam in ("re2ob", "re2ss", "re2tt"):
    dirs = sorted(d for d in root.rglob(f"{fam}_*")
                  if d.is_dir() and ".cache" not in d.parts and (d / "metrics.parquet").exists())
    colsets, bad_dirs, no_underscore, multi_underscore = {}, [], Counter(), Counter()
    missing_target, faults, targets = [], Counter(), Counter()
    suffix_scen = Counter()
    for d in dirs:
        names = [c for c in pq.read_schema(d / "metrics.parquet").names if c != "time"]
        colsets[d.name] = frozenset(names)
        parts = d.name.split("_")
        if len(parts) != 4:
            bad_dirs.append(d.name)
            continue
        _, tgt, fault, rep = parts
        faults[fault] += 1
        targets[tgt] += 1
        services = set()
        for c in names:
            n = c.count("_")
            if n == 0:
                no_underscore[c] += 1
            elif n > 1:
                multi_underscore[c] += 1
            else:
                services.add(c.split("_", 1)[0])
        if tgt not in services:
            missing_target.append(d.name)
        for suf in {c.split("_", 1)[1] for c in names if c.count("_") == 1}:
            suffix_scen[suf] += 1
    distinct = Counter(colsets.values())
    union = set().union(*colsets.values()) if colsets else set()
    inter = set.intersection(*map(set, colsets.values())) if colsets else set()
    print(f"\n##### {fam}: {len(dirs)} scenarios")
    print("dossiers hors format famille_cible_faute_rep:", bad_dirs[:5], len(bad_dirs))
    print("fautes:", dict(faults))
    print("cibles:", dict(targets))
    print("ensembles de colonnes distincts:", len(distinct), "| union:", len(union), "| intersection:", len(inter))
    print("colonnes sans underscore:", dict(no_underscore) or "aucune")
    print("colonnes avec >1 underscore:", dict(list(multi_underscore.items())[:10]) or "aucune", len(multi_underscore))
    print("scenarios dont la cible n'est pas prefixe de colonne:", missing_target[:10], len(missing_target))
    print("suffixes (nb scenarios):", dict(sorted(suffix_scen.items())))
    out[fam] = {"n": len(dirs), "faults": dict(faults), "targets": dict(targets),
                "distinct_colsets": len(distinct), "union": len(union), "intersection": len(inter),
                "suffixes": dict(suffix_scen), "missing_target": missing_target,
                "bad_dirs": bad_dirs}
Path("audit/metric_schema.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print("\necrit: audit/metric_schema.json")
