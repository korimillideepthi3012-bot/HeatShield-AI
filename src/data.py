from pathlib import Path
import numpy as np
import pandas as pd

from src.thermal import calculate_heat_index, classify_heat_risk

DATASET_PATH = Path(__file__).resolve().parent.parent / "dataset" / "heat_risk_demo.csv"


def create_demo_dataset(samples=1000):
    """Generate a synthetic heat-risk dataset spanning all four risk tiers."""
    rng = np.random.default_rng(42)

    temperature = rng.uniform(22, 43, samples)
    humidity = rng.uniform(25, 85, samples)
    wind_speed = rng.uniform(2, 25, samples)
    radiation = rng.uniform(200, 1000, samples)

    heat_index = [
        calculate_heat_index(t, h)
        for t, h in zip(temperature, humidity)
    ]

    risk = [classify_heat_risk(hi) for hi in heat_index]

    return pd.DataFrame({
        "temperature": temperature,
        "humidity": humidity,
        "wind_speed": wind_speed,
        "solar_radiation": radiation,
        "heat_index": heat_index,
        "risk": risk,
    })


if __name__ == "__main__":
    DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = create_demo_dataset()
    df.to_csv(DATASET_PATH, index=False)

    print(f"Demo dataset created successfully at {DATASET_PATH}!")
    print(df.head())
    print("\nDataset shape:", df.shape)
    print("\nRisk distribution:")
    print(df["risk"].value_counts())
