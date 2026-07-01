import os
import random
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


# -----------------------------
# Basic settings
# -----------------------------

OUTPUT_PATH = "data/network_telemetry.csv"

SITES = [
    "DC-HUB",
    "BRANCH-1",
    "BRANCH-2",
    "BRANCH-3",
    "REGIONAL-HUB"
]

FAULT_SCENARIOS = {
    "BRANCH-1": "congestion",
    "BRANCH-2": "mpls_underlay_degradation",
    "BRANCH-3": "bgp_route_flap",
    "REGIONAL-HUB": "policy_drift",
    "DC-HUB": "normal"
}

INTERVAL_MINUTES = 5
TOTAL_HOURS = 24
TOTAL_POINTS = int((TOTAL_HOURS * 60) / INTERVAL_MINUTES)

np.random.seed(42)
random.seed(42)


def clamp(value, min_value, max_value):
    return max(min_value, min(value, max_value))


def normal_baseline():
    """
    Normal network condition.
    These values represent healthy MPLS / SD-WAN operation.
    """
    latency = np.random.normal(35, 6)
    jitter = np.random.normal(5, 1.5)
    packet_loss = abs(np.random.normal(0.2, 0.1))
    utilization = np.random.normal(48, 8)
    bgp_flaps = np.random.choice([0, 0, 0, 1], p=[0.85, 0.10, 0.04, 0.01])
    ospf_changes = np.random.choice([0, 0, 1], p=[0.92, 0.06, 0.02])
    tunnel_rekeys = np.random.choice([0, 1], p=[0.96, 0.04])
    policy_changes = np.random.choice([0, 1], p=[0.98, 0.02])
    cpu = np.random.normal(40, 8)
    memory = np.random.normal(52, 6)

    return {
        "latency_ms": clamp(latency, 15, 70),
        "jitter_ms": clamp(jitter, 1, 15),
        "packet_loss_pct": clamp(packet_loss, 0, 1),
        "utilization_pct": clamp(utilization, 20, 75),
        "bgp_flaps_5min": int(bgp_flaps),
        "ospf_neighbor_changes_5min": int(ospf_changes),
        "tunnel_rekeys_5min": int(tunnel_rekeys),
        "sdwan_policy_changes_5min": int(policy_changes),
        "cpu_usage_pct": clamp(cpu, 15, 70),
        "memory_usage_pct": clamp(memory, 25, 80),
    }


def apply_fault_pattern(metrics, scenario, minutes_to_impact):
    """
    Creates worsening telemetry before a fault happens.
    minutes_to_impact means how far we are from the actual failure.
    Example: 30 means fault may occur in 30 minutes.
    """

    # Convert lead time into severity.
    # When minutes_to_impact is 60, severity is low.
    # When minutes_to_impact is 0, severity is high.
    severity = 1 - (minutes_to_impact / 60)
    severity = clamp(severity, 0, 1)

    if scenario == "congestion":
        metrics["utilization_pct"] = clamp(60 + severity * 40 + np.random.normal(0, 3), 50, 99)
        metrics["latency_ms"] = clamp(45 + severity * 120 + np.random.normal(0, 8), 30, 220)
        metrics["jitter_ms"] = clamp(8 + severity * 35 + np.random.normal(0, 3), 4, 70)
        metrics["packet_loss_pct"] = clamp(0.3 + severity * 4 + np.random.normal(0, 0.3), 0, 8)
        metrics["cpu_usage_pct"] = clamp(45 + severity * 35 + np.random.normal(0, 4), 30, 95)

    elif scenario == "mpls_underlay_degradation":
        metrics["latency_ms"] = clamp(45 + severity * 160 + np.random.normal(0, 10), 30, 260)
        metrics["jitter_ms"] = clamp(10 + severity * 50 + np.random.normal(0, 4), 4, 90)
        metrics["packet_loss_pct"] = clamp(0.5 + severity * 6 + np.random.normal(0, 0.4), 0, 10)
        metrics["tunnel_rekeys_5min"] = int(clamp(round(severity * 5 + np.random.normal(0, 1)), 0, 8))
        metrics["utilization_pct"] = clamp(50 + severity * 20 + np.random.normal(0, 5), 30, 90)

    elif scenario == "bgp_route_flap":
        metrics["bgp_flaps_5min"] = int(clamp(round(severity * 12 + np.random.normal(0, 2)), 0, 20))
        metrics["ospf_neighbor_changes_5min"] = int(clamp(round(severity * 5 + np.random.normal(0, 1)), 0, 8))
        metrics["latency_ms"] = clamp(40 + severity * 80 + np.random.normal(0, 10), 25, 180)
        metrics["jitter_ms"] = clamp(8 + severity * 30 + np.random.normal(0, 4), 2, 70)
        metrics["packet_loss_pct"] = clamp(0.3 + severity * 3 + np.random.normal(0, 0.3), 0, 6)

    elif scenario == "policy_drift":
        metrics["sdwan_policy_changes_5min"] = int(clamp(round(severity * 6 + np.random.normal(0, 1)), 0, 8))
        metrics["latency_ms"] = clamp(40 + severity * 100 + np.random.normal(0, 8), 25, 200)
        metrics["jitter_ms"] = clamp(7 + severity * 25 + np.random.normal(0, 3), 2, 60)
        metrics["packet_loss_pct"] = clamp(0.2 + severity * 2.5 + np.random.normal(0, 0.2), 0, 5)
        metrics["utilization_pct"] = clamp(50 + severity * 30 + np.random.normal(0, 5), 30, 95)

    return metrics


def generate_dataset():
    rows = []
    start_time = datetime.now().replace(second=0, microsecond=0)

    for site in SITES:
        scenario = FAULT_SCENARIOS[site]

        # Fault will happen around 70% into the day for non-normal sites
        fault_index = int(TOTAL_POINTS * 0.70)

        for i in range(TOTAL_POINTS):
            timestamp = start_time + timedelta(minutes=i * INTERVAL_MINUTES)
            metrics = normal_baseline()

            current_state = "NORMAL"
            fault_in_next_30_min = 0
            current_fault = 0
            time_to_impact_min = -1
            fault_type = "none"

            if scenario != "normal":
                minutes_to_impact = (fault_index - i) * INTERVAL_MINUTES

                # Pre-fault degradation starts 60 minutes before impact
                if 0 < minutes_to_impact <= 60:
                    current_state = "DEGRADING"
                    fault_type = scenario
                    time_to_impact_min = minutes_to_impact

                    metrics = apply_fault_pattern(
                        metrics=metrics,
                        scenario=scenario,
                        minutes_to_impact=minutes_to_impact
                    )

                    # This is the main ML target:
                    # 1 means fault may happen within next 30 minutes
                    if minutes_to_impact <= 30:
                        fault_in_next_30_min = 1

                # Actual fault period
                elif -30 <= minutes_to_impact <= 0:
                    current_state = "FAULT"
                    current_fault = 1
                    fault_type = scenario
                    time_to_impact_min = 0

                    metrics = apply_fault_pattern(
                        metrics=metrics,
                        scenario=scenario,
                        minutes_to_impact=0
                    )

                # Recovery period after fault
                elif -90 <= minutes_to_impact < -30:
                    current_state = "RECOVERY"
                    fault_type = scenario
                    time_to_impact_min = 0

                    # Some metrics still unstable but improving
                    metrics = apply_fault_pattern(
                        metrics=metrics,
                        scenario=scenario,
                        minutes_to_impact=45
                    )

            row = {
                "timestamp": timestamp,
                "site": site,
                "link_id": f"{site}-MPLS-PRIMARY",
                "current_state": current_state,
                "fault_type": fault_type,
                "fault_in_next_30_min": fault_in_next_30_min,
                "current_fault": current_fault,
                "time_to_impact_min": time_to_impact_min,
                **metrics
            }

            rows.append(row)

    df = pd.DataFrame(rows)

    # Round numeric values for clean CSV
    numeric_cols = [
        "latency_ms",
        "jitter_ms",
        "packet_loss_pct",
        "utilization_pct",
        "cpu_usage_pct",
        "memory_usage_pct"
    ]

    for col in numeric_cols:
        df[col] = df[col].round(2)

    os.makedirs("data", exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    print(f"Fake telemetry dataset generated successfully.")
    print(f"Saved to: {OUTPUT_PATH}")
    print(f"Rows generated: {len(df)}")
    print()
    print("Sample rows:")
    print(df.head(10))


if __name__ == "__main__":
    generate_dataset()