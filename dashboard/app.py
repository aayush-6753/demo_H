import joblib
import pandas as pd
import streamlit as st
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))
from rag.retriever import retrieve_runbook

DATA_PATH = "data/network_telemetry.csv"

RISK_MODEL_PATH = "ml/risk_model.pkl"
FAULT_TYPE_MODEL_PATH = "ml/fault_type_model.pkl"
TTI_MODEL_PATH = "ml/time_to_impact_model.pkl"

FEATURE_COLUMNS = [
    "site",
    "latency_ms",
    "jitter_ms",
    "packet_loss_pct",
    "utilization_pct",
    "bgp_flaps_5min",
    "ospf_neighbor_changes_5min",
    "tunnel_rekeys_5min",
    "sdwan_policy_changes_5min",
    "cpu_usage_pct",
    "memory_usage_pct",
]


def get_risk_level(probability):
    if probability >= 0.75:
        return "HIGH"
    elif probability >= 0.40:
        return "MEDIUM"
    return "LOW"


def get_recommendation(fault_type, risk_level):
    if risk_level == "LOW":
        return "Continue monitoring. No immediate operator action required."

    recommendations = {
        "congestion": (
            "Shift critical traffic to backup path, check bandwidth saturation, "
            "and review QoS policy for high-priority services."
        ),
        "mpls_underlay_degradation": (
            "Move critical traffic to backup tunnel, check MPLS provider edge link, "
            "verify packet loss, and escalate to underlay/network provider team."
        ),
        "bgp_route_flap": (
            "Check BGP neighbor stability, inspect recent route changes, "
            "validate peer session health, and review route dampening policy."
        ),
        "policy_drift": (
            "Review recent SD-WAN policy changes, compare active policy with approved baseline, "
            "and roll back unauthorized or unstable policy changes."
        ),
    }

    return recommendations.get(
        fault_type,
        "Investigate abnormal telemetry and prepare failover if degradation continues."
    )


def generate_copilot_explanation(row, risk_level, fault_probability, fault_type, time_to_impact):
    reasons = []

    if row["latency_ms"] > 100:
        reasons.append("Latency is above normal operating range.")

    if row["jitter_ms"] > 25:
        reasons.append("Jitter is unstable, which may affect real-time traffic.")

    if row["packet_loss_pct"] > 2:
        reasons.append("Packet loss is above safe threshold.")

    if row["utilization_pct"] > 85:
        reasons.append("Link utilization is close to saturation.")

    if row["bgp_flaps_5min"] > 3:
        reasons.append("BGP route flapping is visible in the latest telemetry window.")

    if row["ospf_neighbor_changes_5min"] > 2:
        reasons.append("OSPF neighbor changes indicate routing instability.")

    if row["tunnel_rekeys_5min"] > 3:
        reasons.append("Repeated tunnel rekeys indicate tunnel instability.")

    if row["sdwan_policy_changes_5min"] > 3:
        reasons.append("Frequent SD-WAN policy changes may indicate policy drift.")

    if not reasons:
        reasons.append("Telemetry is mostly within normal range.")

    recommendation = get_recommendation(fault_type, risk_level)

    summary = f"""
The model has classified the current network condition as **{risk_level} risk** with a fault probability of **{fault_probability:.2%}**.

Likely fault type predicted by the model: **{fault_type}**.

Estimated time to impact predicted by the model: **{time_to_impact:.0f} minutes**.

This prediction is based on the latest telemetry values for latency, jitter, packet loss, link utilization, routing instability, tunnel behavior, and SD-WAN policy activity.
"""

    return summary, reasons, recommendation


def main():
    st.set_page_config(
        page_title="Air-Gapped Predictive NOC Copilot",
        layout="wide"
    )

    st.title("Air-Gapped Predictive NOC Copilot")
    st.caption("Bharatiya Antariksh Hackathon Prototype")

    df = pd.read_csv(DATA_PATH)

    risk_model = joblib.load(RISK_MODEL_PATH)
    fault_type_model = joblib.load(FAULT_TYPE_MODEL_PATH)
    tti_model = joblib.load(TTI_MODEL_PATH)

    st.sidebar.title("Control Panel")

    sites = sorted(df["site"].unique())
    selected_site = st.sidebar.selectbox("Select Network Site", sites)

    site_df = df[df["site"] == selected_site].reset_index(drop=True)

    row_index = st.sidebar.slider(
        "Move through telemetry timeline",
        min_value=0,
        max_value=len(site_df) - 1,
        value=0
    )

    row = site_df.iloc[row_index].copy()
    st.sidebar.divider()
    st.sidebar.subheader("Fault Injection Demo")

    enable_fault_injection = st.sidebar.checkbox("Enable Fault Injection")

    injected_fault = st.sidebar.selectbox(
        "Select Fault Scenario",
        [
            "congestion",
            "mpls_underlay_degradation",
            "bgp_route_flap",
            "policy_drift",
        ],
    )

    if enable_fault_injection:
        row["current_state"] = "INJECTED_FAULT_DEMO"
        row["fault_type"] = injected_fault
        row["fault_in_next_30_min"] = 1
        row["time_to_impact_min"] = 20

        if injected_fault == "congestion":
            row["latency_ms"] = 165
            row["jitter_ms"] = 42
            row["packet_loss_pct"] = 4.4
            row["utilization_pct"] = 96
            row["bgp_flaps_5min"] = 1
            row["ospf_neighbor_changes_5min"] = 0
            row["tunnel_rekeys_5min"] = 1
            row["sdwan_policy_changes_5min"] = 1
            row["cpu_usage_pct"] = 82
            row["memory_usage_pct"] = 70

        elif injected_fault == "mpls_underlay_degradation":
            row["latency_ms"] = 210
            row["jitter_ms"] = 58
            row["packet_loss_pct"] = 6.2
            row["utilization_pct"] = 78
            row["bgp_flaps_5min"] = 2
            row["ospf_neighbor_changes_5min"] = 1
            row["tunnel_rekeys_5min"] = 6
            row["sdwan_policy_changes_5min"] = 1
            row["cpu_usage_pct"] = 74
            row["memory_usage_pct"] = 66

        elif injected_fault == "bgp_route_flap":
            row["latency_ms"] = 135
            row["jitter_ms"] = 36
            row["packet_loss_pct"] = 3.5
            row["utilization_pct"] = 68
            row["bgp_flaps_5min"] = 12
            row["ospf_neighbor_changes_5min"] = 5
            row["tunnel_rekeys_5min"] = 1
            row["sdwan_policy_changes_5min"] = 1
            row["cpu_usage_pct"] = 61
            row["memory_usage_pct"] = 60

        elif injected_fault == "policy_drift":
            row["latency_ms"] = 145
            row["jitter_ms"] = 31
            row["packet_loss_pct"] = 2.8
            row["utilization_pct"] = 83
            row["bgp_flaps_5min"] = 1
            row["ospf_neighbor_changes_5min"] = 1
            row["tunnel_rekeys_5min"] = 1
            row["sdwan_policy_changes_5min"] = 7
            row["cpu_usage_pct"] = 65
            row["memory_usage_pct"] = 62
    input_df = pd.DataFrame([row[FEATURE_COLUMNS]])

    risk_prediction = risk_model.predict(input_df)[0]
    fault_probability = risk_model.predict_proba(input_df)[0][1]

    predicted_fault_type = fault_type_model.predict(input_df)[0]
    predicted_time_to_impact = tti_model.predict(input_df)[0]

    risk_level = get_risk_level(fault_probability)

    st.subheader("Network Status Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Selected Site", row["site"])
    col2.metric("Current State", row["current_state"])
    col3.metric("Predicted Risk", risk_level)
    col4.metric("Fault Probability", f"{fault_probability:.2%}")

    col5, col6, col7, col8 = st.columns(4)

    col5.metric("Predicted Fault Type", predicted_fault_type)
    col6.metric("Predicted Time to Impact", f"{predicted_time_to_impact:.0f} min")
    col7.metric("Actual Dataset State", row["current_state"])
    col8.metric("Actual Label", int(row["fault_in_next_30_min"]))

    st.divider()

    st.subheader("Live Telemetry")

    metric1, metric2, metric3, metric4 = st.columns(4)

    metric1.metric("Latency", f"{row['latency_ms']} ms")
    metric2.metric("Jitter", f"{row['jitter_ms']} ms")
    metric3.metric("Packet Loss", f"{row['packet_loss_pct']}%")
    metric4.metric("Utilization", f"{row['utilization_pct']}%")

    metric5, metric6, metric7, metric8 = st.columns(4)

    metric5.metric("BGP Flaps / 5 min", int(row["bgp_flaps_5min"]))
    metric6.metric("OSPF Changes / 5 min", int(row["ospf_neighbor_changes_5min"]))
    metric7.metric("Tunnel Rekeys / 5 min", int(row["tunnel_rekeys_5min"]))
    metric8.metric("Policy Changes / 5 min", int(row["sdwan_policy_changes_5min"]))

    st.divider()

    st.subheader("Prediction Result")

    if risk_prediction == 1:
        st.error("The model predicts that a fault may happen in the next 30 minutes.")
    else:
        st.success("The model does not predict an immediate fault.")

    st.write("**Predicted Risk Level:**", risk_level)
    st.write("**Predicted Fault Type:**", predicted_fault_type)
    st.write("**Predicted Time to Impact:**", f"{predicted_time_to_impact:.0f} minutes")
    st.write("**Fault Probability:**", f"{fault_probability:.2%}")

    st.divider()

    st.subheader("Telemetry Trend")

    chart_cols = [
        "latency_ms",
        "jitter_ms",
        "packet_loss_pct",
        "utilization_pct",
    ]

    st.line_chart(site_df[chart_cols].iloc[: row_index + 1])

    st.divider()

    st.subheader("Copilot Explanation")

    st.divider()

    st.subheader("Local Runbook Retrieval")

    retrieved_runbook = retrieve_runbook(predicted_fault_type)

    st.write(
        "The copilot retrieved this local runbook based on the predicted fault type. "
        "This supports the air-gapped design because the knowledge source is stored locally."
    )

    with st.expander("View Retrieved Local Runbook", expanded=True):
        st.markdown(retrieved_runbook)

    summary, reasons, recommendation = generate_copilot_explanation(
        row=row,
        risk_level=risk_level,
        fault_probability=fault_probability,
        fault_type=predicted_fault_type,
        time_to_impact=predicted_time_to_impact,
    )

    st.markdown(summary)

    st.write("**Reasoning:**")

    for reason in reasons:
        st.write("-", reason)

    st.write("**Recommended NOC Action:**")
    st.info(recommendation)

    st.divider()

    st.subheader("Hackathon Evidence Panel")

    evidence_col1, evidence_col2, evidence_col3 = st.columns(3)

    evidence_col1.success("ML-based risk prediction active")
    evidence_col2.success("Fault-type model active")
    evidence_col3.success("Time-to-impact model active")

    st.write("**Offline/Air-gapped claim for prototype:**")
    st.write(
        "This prototype uses local CSV telemetry, local trained ML models, "
        "and local dashboard execution. No cloud API is required for the current prediction flow."
    )

    with st.expander("Show Raw Telemetry Row"):
        st.dataframe(pd.DataFrame([row]))

    with st.expander("Show Model Input"):
        st.dataframe(input_df)


if __name__ == "__main__":
    main()
