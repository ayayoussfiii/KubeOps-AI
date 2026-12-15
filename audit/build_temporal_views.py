import pandas as pd
from rca.rca_data_loader import load_scenario


def build_temporal_views(scenario_id):
    scenario = load_scenario(scenario_id)
    injection = scenario["injection_time"]

    views = {}

    # Metrics : timestamps Unix en secondes
    metrics = scenario["metrics"].copy()
    metrics["relative_time_s"] = metrics["time"] - injection
    metrics["phase"] = metrics["relative_time_s"].apply(
        lambda t: "before" if t < 0 else "after_or_at"
    )
    views["metrics"] = metrics

    # Logs : timestamps Unix en secondes
    if scenario["logs"] is not None:
        logs = scenario["logs"].copy()
        logs["relative_time_s"] = logs["timestamp"] - injection
        logs["phase"] = logs["relative_time_s"].apply(
            lambda t: "before" if t < 0 else "after_or_at"
        )
        views["logs"] = logs
    else:
        views["logs"] = None

    # Traces : startTimeMillis en millisecondes Unix
    if scenario["traces"] is not None:
        traces = scenario["traces"].copy()
        traces["relative_time_s"] = (
            traces["startTimeMillis"] / 1000 - injection
        )
        traces["phase"] = traces["relative_time_s"].apply(
            lambda t: "before" if t < 0 else "after_or_at"
        )
        views["traces"] = traces
    else:
        views["traces"] = None

    return views


def print_temporal_summary(scenario_id, views):
    print("\n" + "=" * 65)
    print("SCENARIO :", scenario_id)

    for modality in ("metrics", "logs", "traces"):
        df = views[modality]

        print(f"\n--- {modality.upper()} ---")

        if df is None:
            print("ABSENT")
            continue

        print("Total rows :", len(df))
        print(
            "Relative time min/max :",
            df["relative_time_s"].min(),
            "/",
            df["relative_time_s"].max()
        )

        print(
            "Before injection :",
            (df["phase"] == "before").sum()
        )

        print(
            "At/after injection :",
            (df["phase"] == "after_or_at").sum()
        )


if __name__ == "__main__":
    scenarios = [
        "re2ob_checkoutservice_cpu_1",
        "re2tt_ts-auth-service_cpu_1",
        "re2ss_carts_cpu_1",
    ]

    for scenario_id in scenarios:
        views = build_temporal_views(scenario_id)
        print_temporal_summary(scenario_id, views)
