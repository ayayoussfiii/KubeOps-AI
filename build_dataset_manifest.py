from pathlib import Path
import csv
import re

ROOT = Path.cwd()
DATASET = ROOT / "data" / "external" / "RCAEval"
OUTPUT_DIR = ROOT / "results"
OUTPUT_FILE = OUTPUT_DIR / "dataset_manifest.csv"

FAULT_TYPES = {"cpu", "delay", "disk", "loss", "mem", "socket"}

if not DATASET.exists():
    raise FileNotFoundError(f"Dataset introuvable : {DATASET}")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

scenario_dirs = sorted(
    p for p in DATASET.iterdir()
    if p.is_dir() and p.name.startswith("re2")
)

rows = []

for folder in scenario_dirs:
    parts = folder.name.split("_")

    if len(parts) < 4:
        print(f"[WARNING] Nom de scénario inattendu : {folder.name}")
        continue

    system_id = parts[0]
    fault_type = parts[-2]
    repetition = parts[-1]
    target_service = "_".join(parts[1:-2])

    if fault_type not in FAULT_TYPES:
        print(f"[WARNING] Type de faute inconnu : {folder.name}")

    injection_file = folder / "inject_time.txt"
    injection_raw = ""
    injection_time = ""

    if injection_file.exists():
        injection_raw = injection_file.read_text(
            encoding="utf-8"
        ).strip()

        match = re.search(r"-?\d+(?:\.\d+)?", injection_raw)

        if match:
            injection_time = match.group(0)
        else:
            print(f"[WARNING] Injection illisible : {folder.name}")
    else:
        print(f"[WARNING] inject_time.txt absent : {folder.name}")

    files = {
        "metrics": folder / "metrics.parquet",
        "logs": folder / "logs.parquet",
        "traces": folder / "traces.parquet",
    }

    row = {
        "scenario_id": folder.name,
        "system_id": system_id,
        "target_service": target_service,
        "fault_type": fault_type,
        "repetition": repetition,
        "injection_time": injection_time,
        "injection_raw": injection_raw,
    }

    for modality, filepath in files.items():
        row[f"has_{modality}"] = filepath.exists()
        row[f"{modality}_path"] = (
            filepath.relative_to(ROOT).as_posix()
            if filepath.exists()
            else ""
        )
        row[f"{modality}_size_bytes"] = (
            filepath.stat().st_size
            if filepath.exists()
            else 0
        )

    rows.append(row)

if not rows:
    raise RuntimeError("Aucun scénario trouvé.")

fieldnames = list(rows[0].keys())

with OUTPUT_FILE.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

print("\n========== DATASET MANIFEST ==========")
print(f"Scénarios inventoriés : {len(rows)}")

for modality in ("metrics", "logs", "traces"):
    available = sum(row[f"has_{modality}"] for row in rows)
    print(f"{modality:10s} : {available}/{len(rows)}")

print(
    "Temps d'injection manquants :",
    sum(not row["injection_time"] for row in rows)
)

print(f"\nFichier créé : {OUTPUT_FILE}")
print("Données sources : aucune modification.")
