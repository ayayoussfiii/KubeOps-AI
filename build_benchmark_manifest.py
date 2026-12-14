from pathlib import Path
import pandas as pd

RESULTS = Path("results")

manifest_path = RESULTS / "dataset_manifest.csv"
validation_path = RESULTS / "temporal_alignment_validation.csv"

manifest = pd.read_csv(manifest_path)
validation = pd.read_csv(validation_path)

# Ne conserver que les contrôles portant sur les métriques.
metrics_validation = validation[
    validation["modality"].eq("metrics")
].copy()

if metrics_validation["scenario_id"].duplicated().any():
    raise ValueError("Plusieurs validations metrics pour un même scénario.")

# Associer les résultats de validation au manifeste original.
audit = manifest.merge(
    metrics_validation,
    on="scenario_id",
    how="left",
    validate="one_to_one"
)

def exclusion_reason(row):
    if not bool(row["has_metrics"]):
        return "missing_metrics_file"

    if pd.isna(row["rows"]):
        return "missing_metrics_validation"

    if row["rows"] != 1441:
        return "incomplete_row_count"

    if row["missing_timestamps"] != 0:
        return "missing_timestamps"

    if row["unique_timestamps"] != 1441:
        return "non_unique_or_incomplete_timestamps"

    if row["duplicate_timestamps"] != 0:
        return "duplicate_timestamps"

    if pd.isna(row["min_relative_s"]) or abs(row["min_relative_s"] + 720) > 1e-6:
        return "invalid_start_coverage"

    if pd.isna(row["max_relative_s"]) or abs(row["max_relative_s"] - 720) > 1e-6:
        return "invalid_end_coverage"

    return ""

audit["exclusion_reason"] = audit.apply(exclusion_reason, axis=1)
audit["benchmark_eligible"] = audit["exclusion_reason"].eq("")

eligible = audit[audit["benchmark_eligible"]].copy()
excluded = audit[~audit["benchmark_eligible"]].copy()

# Manifeste principal : uniquement les scénarios admissibles.
eligible.drop(
    columns=["modality", "rows", "missing_timestamps",
             "min_relative_s", "max_relative_s",
             "before_injection", "at_after_injection",
             "unique_timestamps", "duplicate_timestamps",
             "exclusion_reason", "benchmark_eligible"],
    errors="ignore"
).to_csv(RESULTS / "benchmark_manifest.csv", index=False)

# Scénarios exclus et raisons de leur exclusion.
excluded.to_csv(
    RESULTS / "benchmark_excluded_scenarios.csv",
    index=False
)

# Audit complet : tous les scénarios et leur statut.
audit.to_csv(
    RESULTS / "benchmark_eligibility_audit.csv",
    index=False
)

print("\n========== BENCHMARK ELIGIBILITY ==========")
print("Total scenarios:", len(audit))
print("Eligible:", len(eligible))
print("Excluded:", len(excluded))

print("\n--- EXCLUSION DETAILS ---")
if excluded.empty:
    print("No excluded scenarios.")
else:
    print(
        excluded[["scenario_id", "exclusion_reason"]]
        .to_string(index=False)
    )

print("\n--- OUTPUT FILES ---")
print(RESULTS / "benchmark_manifest.csv")
print(RESULTS / "benchmark_excluded_scenarios.csv")
print(RESULTS / "benchmark_eligibility_audit.csv")

print("\nOriginal dataset and manifest were not modified.")
