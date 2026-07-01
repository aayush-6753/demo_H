import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, mean_absolute_error
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor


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

CATEGORICAL_FEATURES = ["site"]

NUMERIC_FEATURES = [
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


def build_preprocessor():
    return ColumnTransformer(
        transformers=[
            ("site_encoder", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("numbers", "passthrough", NUMERIC_FEATURES),
        ]
    )


def train_risk_model(df):
    print("\n==============================")
    print("Training Risk Model")
    print("==============================")

    X = df[FEATURE_COLUMNS]
    y = df["fault_in_next_30_min"]

    model = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", RandomForestClassifier(
                n_estimators=250,
                random_state=42,
                class_weight="balanced"
            )),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print("\nRisk Model Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nRisk Model Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    joblib.dump(model, RISK_MODEL_PATH)
    print(f"Saved: {RISK_MODEL_PATH}")


def train_fault_type_model(df):
    print("\n==============================")
    print("Training Fault Type Model")
    print("==============================")

    # Train only on rows where some fault scenario exists
    fault_df = df[df["fault_type"] != "none"].copy()

    X = fault_df[FEATURE_COLUMNS]
    y = fault_df["fault_type"]

    model = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", RandomForestClassifier(
                n_estimators=250,
                random_state=42,
                class_weight="balanced"
            )),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print("\nFault Type Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nFault Type Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    joblib.dump(model, FAULT_TYPE_MODEL_PATH)
    print(f"Saved: {FAULT_TYPE_MODEL_PATH}")


def train_time_to_impact_model(df):
    print("\n==============================")
    print("Training Time-To-Impact Model")
    print("==============================")

    # Use only degrading/fault rows where time_to_impact is meaningful
    tti_df = df[df["time_to_impact_min"] >= 0].copy()

    X = tti_df[FEATURE_COLUMNS]
    y = tti_df["time_to_impact_min"]

    model = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", RandomForestRegressor(
                n_estimators=250,
                random_state=42
            )),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)

    print(f"\nTime-To-Impact MAE: {mae:.2f} minutes")

    joblib.dump(model, TTI_MODEL_PATH)
    print(f"Saved: {TTI_MODEL_PATH}")


def main():
    os.makedirs("ml", exist_ok=True)

    df = pd.read_csv(DATA_PATH)

    print("Dataset loaded:", df.shape)
    print("\nFault soon distribution:")
    print(df["fault_in_next_30_min"].value_counts())

    print("\nFault type distribution:")
    print(df["fault_type"].value_counts())

    train_risk_model(df)
    train_fault_type_model(df)
    train_time_to_impact_model(df)

    print("\nAll models trained successfully.")


if __name__ == "__main__":
    main()
