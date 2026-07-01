import joblib
import pandas as pd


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

risk_model = joblib.load("ml/risk_model.pkl")
fault_type_model = joblib.load("ml/fault_type_model.pkl")
tti_model = joblib.load("ml/time_to_impact_model.pkl")

sample = pd.DataFrame([
    {
        "site": "BRANCH-2",
        "latency_ms": 180,
        "jitter_ms": 48,
        "packet_loss_pct": 5.2,
        "utilization_pct": 82,
        "bgp_flaps_5min": 3,
        "ospf_neighbor_changes_5min": 2,
        "tunnel_rekeys_5min": 6,
        "sdwan_policy_changes_5min": 1,
        "cpu_usage_pct": 74,
        "memory_usage_pct": 66,
    }
])

risk_prediction = risk_model.predict(sample)[0]
risk_probability = risk_model.predict_proba(sample)[0][1]

fault_type = fault_type_model.predict(sample)[0]
time_to_impact = tti_model.predict(sample)[0]

print("\nInput:")
print(sample)

print("\nPrediction:")
print("Fault soon:", int(risk_prediction))
print("Risk probability:", f"{risk_probability:.2%}")
print("Likely fault type:", fault_type)
print("Estimated time to impact:", f"{time_to_impact:.0f} minutes")
