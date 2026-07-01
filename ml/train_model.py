import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier


DATA_PATH = "data/network_telemetry.csv"
MODEL_PATH = "ml/fault_prediction_model.pkl"


def main():
    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH)

    print("Dataset shape:", df.shape)
    print("\nTarget distribution:")
    print(df["fault_in_next_30_min"].value_counts())

    # Features used for prediction
    feature_columns = [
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

    target_column = "fault_in_next_30_min"

    X = df[feature_columns]
    y = df[target_column]

    categorical_features = ["site"]

    numeric_features = [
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

    preprocessor = ColumnTransformer(
        transformers=[
            ("site_encoder", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("numbers", "passthrough", numeric_features),
        ]
    )

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )

    print("\nTraining model...")
    pipeline.fit(X_train, y_train)

    print("\nTesting model...")
    y_pred = pipeline.predict(X_test)

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    os.makedirs("ml", exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)

    print(f"\nModel saved to: {MODEL_PATH}")

    # Test prediction on one high-risk row
    high_risk_rows = df[df["fault_in_next_30_min"] == 1]

    if len(high_risk_rows) > 0:
        sample = high_risk_rows[feature_columns].head(1)
        prediction = pipeline.predict(sample)[0]
        probability = pipeline.predict_proba(sample)[0]

        print("\nSample high-risk input:")
        print(sample)

        print("\nPrediction:")
        print("fault_in_next_30_min =", prediction)
        print("Probability [No Fault, Fault Soon] =", probability)


if __name__ == "__main__":
    main()

