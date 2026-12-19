# HeatShield AI

**HeatShield AI** is a smart heatwave monitoring, thermal index analysis, and public safety early warning system built with Streamlit, Open-Meteo live weather APIs, scikit-learn, and Folium.

## Features

- **Live Global Location Search & Weather:** Search any city, district, state, or village via the Open-Meteo Geocoding API and retrieve real-time temperature, relative humidity, wind speed, and shortwave solar radiation.
- **NWS Thermal Engine:** Computes the Heat Index (°C) using the National Weather Service (NWS) algorithm (Steadman's formula below 80°F and Rothfusz regression with low/high humidity adjustments) and classifies risk across four tiers (`Low`, `Moderate`, `High`, `Very High`).
- **AI Heat Risk Prediction:** Trains a `RandomForestClassifier` on a synthetic multi-tier weather dataset (`dataset/heat_risk_demo.csv`) and outputs predicted risk tiers with model confidence scores.
- **3-Panel Editorial Bento Dashboard:**
  - **Locations:** 4-segment risk distribution summary strip and interactive location cards with live weather snapshots.
  - **Thermal Map:** Compact temperature/solar/wind cards paired with a desaturated OpenStreetMap Folium view, zoom controls, and a 2 km surrounding-area highlight ring.
  - **Risk Status & Advisory:** Semi-circular arc risk gauge, public safety advisories, recent check history, and one-click CSV export.

## Project Structure

```text
HeatShield-AI/
├── app.py                     # Streamlit application entry point
├── src/
│   ├── __init__.py            # Package marker
│   ├── alerts.py              # Tiered public safety advisory messages
│   ├── data.py                # Synthetic dataset generator (all 4 risk tiers)
│   ├── prediction.py          # RandomForest heat-risk classifier
│   ├── thermal.py             # NWS Heat Index calculation & risk classification
│   └── weather.py             # Open-Meteo geocoding & live forecast client
├── assets/
│   └── styles.css             # Custom editorial bento UI CSS styling
├── dataset/
│   └── heat_risk_demo.csv     # Generated 1,000-row synthetic heat-risk dataset
├── requirements.txt           # Python dependencies
├── .gitignore
└── README.md
```

## Setup & Run Locally

1. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

2. **Launch the Streamlit app:**

   ```bash
   streamlit run app.py
   ```

3. **Run standalone module checks (optional):**

   ```bash
   python -m src.data
   python -m src.prediction
   python -m src.thermal
   python -m src.alerts
   ```

## Disclaimer

- The ML risk score is generated from an **experimental synthetic-data model** and is **not** a calibrated real-world clinical or public-health probability.
- WBGT and UTCI thermal indices are currently stubbed as pending validated calculation.
