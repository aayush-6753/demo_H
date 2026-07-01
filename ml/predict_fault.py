import joblib
import pandas as pd


MODEL_PATH = "ml/fault_prediction_model.pkl"

model = joblib.load(MODEL_PATH)

sample = pd.DataFrame([
    {
        "site": "BRANCH-2",
        "latency_ms": 180,
        "jitter_ms": 45,
        "packet_loss_pct": 4.2,
        "utilization_pct": 88,
        "bgp_flaps_5min": 4,
        "ospf_neighbor_changes_5min": 2,
        "tunnel_rekeys_5min": 5,
        "sdwan_policy_changes_5min": 1,
        "cpu_usage_pct": 75,
        "memory_usage_pct": 68,
    }
])

prediction = model.predict(sample)[0]
probability = model.predict_proba(sample)[0]

fault_probability = probability[1]

print("Input network condition:")
print(sample)

print("\nPrediction result:")

if prediction == 1:
    print("Risk: HIGH")
    print("Fault may happen in the next 30 minutes.")
else:
    print("Risk: LOW")
    print("No immediate fault predicted.")

print(f"Fault probability: {fault_probability:.2%}")
