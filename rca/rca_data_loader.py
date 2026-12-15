from pathlib import Path
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = ROOT / "results" / "dataset_manifest.csv"


def load_scenario(scenario_id: str) -> dict:
    """
    Charge les modalités disponibles d'un scénario RCAEval.
    Les données originales sont conservées séparément.
    """

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"Manifeste introuvable : {MANIFEST_PATH}"
        )

    manifest = pd.read_csv(MANIFEST_PATH)

    matches = manifest[
        manifest["scenario_id"] == scenario_id
    ]

    if matches.empty:
        raise ValueError(
            f"Scénario inconnu : {scenario_id}"
        )

    if len(matches) > 1:
        raise ValueError(
            f"Scénario présent plusieurs fois : {scenario_id}"
        )

    metadata = matches.iloc[0].to_dict()

    scenario = {
        "metadata": metadata,
        "injection_time": float(metadata["injection_time"]),
        "metrics": None,
        "logs": None,
        "traces": None,
    }

    for modality in ("metrics", "logs", "traces"):
        path_value = metadata.get(f"{modality}_path", "")

        if not isinstance(path_value, str) or not path_value.strip():
            continue

        filepath = ROOT / path_value

        if not filepath.exists():
            raise FileNotFoundError(
                f"Fichier {modality} déclaré dans le manifeste "
                f"mais introuvable : {filepath}"
            )

        try:
            scenario[modality] = pd.read_parquet(filepath)
        except Exception as exc:
            raise RuntimeError(
                f"Erreur de lecture de {modality} "
                f"pour {scenario_id}: {exc}"
            ) from exc

    if scenario["metrics"] is None:
        raise ValueError(
            f"Le scénario {scenario_id} ne possède pas de métriques."
        )

    return scenario


def describe_scenario(scenario: dict) -> None:
    """Affiche un résumé du scénario chargé."""

    metadata = scenario["metadata"]

    print("\n========== SCENARIO ==========")
    print("ID :", metadata["scenario_id"])
    print("System :", metadata["system_id"])
    print("Target service :", metadata["target_service"])
    print("Fault type :", metadata["fault_type"])
    print("Repetition :", metadata["repetition"])
    print("Injection time :", scenario["injection_time"])

    print("\n========== MODALITIES ==========")

    for modality in ("metrics", "logs", "traces"):
        df = scenario[modality]

        if df is None:
            print(f"{modality:10s}: ABSENT")
        else:
            print(
                f"{modality:10s}: "
                f"{len(df):,} rows x {len(df.columns)} columns"
            )
            print("             Columns :", list(df.columns[:8]))


def test_loader():
    """Teste le loader sur trois scénarios représentatifs."""

    manifest = pd.read_csv(MANIFEST_PATH)

    complete = manifest[
        manifest["has_metrics"].astype(str).str.lower().eq("true")
        & manifest["has_logs"].astype(str).str.lower().eq("true")
        & manifest["has_traces"].astype(str).str.lower().eq("true")
    ]

    missing_logs = manifest[
        manifest["has_metrics"].astype(str).str.lower().eq("true")
        & manifest["has_logs"].astype(str).str.lower().eq("false")
    ]

    missing_traces = manifest[
        manifest["has_metrics"].astype(str).str.lower().eq("true")
        & manifest["has_traces"].astype(str).str.lower().eq("false")
    ]

    if complete.empty or missing_logs.empty or missing_traces.empty:
        raise RuntimeError(
            "Impossible de trouver les trois types de scénarios de test."
        )

    test_cases = [
        ("SCENARIO COMPLET", complete.iloc[0]["scenario_id"]),
        ("SCENARIO SANS LOGS", missing_logs.iloc[0]["scenario_id"]),
        ("SCENARIO SANS TRACES", missing_traces.iloc[0]["scenario_id"]),
    ]

    print("\n========== LOADER TESTS ==========")

    for label, scenario_id in test_cases:
        print(f"\n--- {label} ---")
        scenario = load_scenario(scenario_id)
        describe_scenario(scenario)

    print("\n========== RESULT ==========")
    print("Les trois tests du loader sont terminés.")


if __name__ == "__main__":
    test_loader()
