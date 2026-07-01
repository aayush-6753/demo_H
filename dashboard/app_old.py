import joblib
import pandas as pd
import streamlit as st


DATA_PATH = "data/network_telemetry.csv"
MODEL_PATH = "ml/fault_prediction_model.pkl"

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


def explain_risk(row, fault_probability):
    reasons = []

    if row["latency_ms"] > 100:
        reasons.append("Latency is abnormally high.")

    if row["jitter_ms"] > 25:
        reasons.append("Jitter is unstable.")

    if row["packet_loss_pct"] > 2:
        reasons.append("Packet loss is above safe limit.")

    if row["utilization_pct"] > 85:
        reasons.append("Link utilization is close to saturation.")

    if row["bgp_flaps_5min"] > 3:
        reasons.append("BGP route flapping is detected.")

    if row["tunnel_rekeys_5min"] > 3:
        reasons.append("Tunnel instability is visible through repeated rekeys.")

    if row["sdwan_policy_changes_5min"] > 3:
        reasons.append("Frequent SD-WAN policy changes may indicate policy drift.")

    if not reasons:
        reasons.append("Telemetry is mostly within normal range.")

    recommendation = "Continue monitoring."

    if fault_probability >= 0.75:
        recommendation = "Shift critical traffic to backup path and investigate MPLS/SD-WAN underlay immediately."
    elif fault_probability >= 0.40:
        recommendation = "Monitor closely and prepare backup route failover."

    return reasons, recommendation


def main():
    st.set_page_config(
        page_title="Air-Gapped Predictive NOC Copilot",
        layout="wide"
    )

    st.title("Air-Gapped Predictive NOC Copilot")
    st.caption("Bharatiya Antariksh Hackathon Prototype")

    df = pd.read_csv(DATA_PATH)
    model = joblib.load(MODEL_PATH)

    sites = sorted(df["site"].unique())

    selected_site = st.sidebar.selectbox("Select Site", sites)

    site_df = df[df["site"] == selected_site].reset_index(drop=True)

    row_index = st.sidebar.slider(
        "Move through telemetry timeline",
        min_value=0,
        max_value=len(site_df) - 1,
        value=0
    )

    row = site_df.iloc[row_index]

    input_df = pd.DataFrame([row[FEATURE_COLUMNS]])

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0]
    fault_probability = probability[1]

    if fault_probability >= 0.75:
        risk = "HIGH"
    elif fault_probability >= 0.40:
        risk = "MEDIUM"
    else:
        risk = "LOW"

    st.subheader("Current Network Status")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Site", row["site"])
    col2.metric("State", row["current_state"])
    col3.metric("Risk Level", risk)
    col4.metric("Fault Probability", f"{fault_probability:.2%}")

    col5, col6, col7, col8 = st.columns(4)

    col5.metric("Latency", f"{row['latency_ms']} ms")
    col6.metric("Jitter", f"{row['jitter_ms']} ms")
    col7.metric("Packet Loss", f"{row['packet_loss_pct']}%")
    col8.metric("Utilization", f"{row['utilization_pct']}%")

    st.divider()

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("Fault may happen in the next 30 minutes.")
    else:
        st.success("No immediate fault predicted.")

    st.write("Predicted Fault Type:", row["fault_type"])
    st.write("Estimated Time to Impact:", row["time_to_impact_min"], "minutes")

    st.divider()

    st.subheader("Telemetry Trend")

    chart_cols = [
        "latency_ms",
        "jitter_ms",
        "packet_loss_pct",
        "utilization_pct"
    ]

    st.line_chart(site_df[chart_cols].iloc[: row_index + 1])

    st.divider()

    st.subheader("Copilot Explanation")

    reasons, recommendation = explain_risk(row, fault_probability)

    st.write("Reasoning:")

    for reason in reasons:
        st.write("-", reason)

    st.write("Recommended Action:")
    st.info(recommendation)

    st.divider()

    st.subheader("Raw Telemetry Row")
    st.dataframe(pd.DataFrame([row]))


if __name__ == "__main__":
    main()
