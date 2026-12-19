import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from src.data import DATASET_PATH, create_demo_dataset
from src.thermal import calculate_heat_index

FEATURE_COLUMNS = [
    "temperature",
    "humidity",
    "wind_speed",
    "solar_radiation",
    "heat_index",
]

model = None


def load_training_data():
    """Load the demo CSV if present, otherwise generate synthetic samples."""
    if DATASET_PATH.exists():
        return pd.read_csv(DATASET_PATH)
    return create_demo_dataset()


def train_model():
    """Train the RandomForest heat-risk classifier and return validation accuracy."""
    global model

    df = load_training_data()
    X = df[FEATURE_COLUMNS]
    y = df["risk"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    return accuracy_score(y_test, predictions)


def predict_risk(features):
    """Predict heat risk category and confidence score for a feature dictionary."""
    global model

    if model is None:
        train_model()

    values = pd.DataFrame(
        [[features[col] for col in FEATURE_COLUMNS]],
        columns=FEATURE_COLUMNS,
    )

    prediction = model.predict(values)[0]
    scores = model.predict_proba(values)[0]
    confidence = max(scores) * 100

    return {
        "predicted_risk": prediction,
        "model_score_percent": round(confidence, 2),
    }


if __name__ == "__main__":
    accuracy = train_model()

    print("HEATSHIELD AI - ML MODEL")
    print("------------------------")
    print("Demo validation accuracy:", round(accuracy * 100, 2), "%")

    sample = {
        "temperature": 38,
        "humidity": 65,
        "wind_speed": 12,
        "solar_radiation": 700,
    }
    sample["heat_index"] = calculate_heat_index(
        sample["temperature"],
        sample["humidity"],
    )

    print("\nPrediction:", predict_risk(sample))
