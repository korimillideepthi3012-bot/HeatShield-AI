import math


def calculate_heat_index(temperature, humidity):
    """
    Calculate Heat Index (°C) using the National Weather Service (NWS) algorithm.

    Applies Steadman's simple formula below 80°F and the Rothfusz regression
    with standard low/high humidity adjustments at higher temperatures.
    """
    t = temperature * 9 / 5 + 32
    rh = humidity

    simple_hi = 0.5 * (t + 61.0 + ((t - 68.0) * 1.2) + (rh * 0.094))
    if (simple_hi + t) / 2 < 80.0:
        return round((simple_hi - 32) * 5 / 9, 2)

    hi = (
        -42.379
        + 2.04901523 * t
        + 10.14333127 * rh
        - 0.22475541 * t * rh
        - 0.00683783 * t**2
        - 0.05481717 * rh**2
        + 0.00122874 * t**2 * rh
        + 0.00085282 * t * rh**2
        - 0.00000199 * t**2 * rh**2
    )

    if rh < 13 and 80 <= t <= 112:
        adjustment = ((13 - rh) / 4) * math.sqrt((17 - abs(t - 95.0)) / 17)
        hi -= adjustment
    elif rh > 85 and 80 <= t <= 87:
        adjustment = ((rh - 85) / 10) * ((87 - t) / 5)
        hi += adjustment

    return round((hi - 32) * 5 / 9, 2)


def classify_heat_risk(heat_index):
    """Map Heat Index (°C) to a 4-tier heat risk category."""
    if heat_index < 27:
        return "Low"
    if heat_index < 32:
        return "Moderate"
    if heat_index < 41:
        return "High"
    return "Very High"


def calculate_indices(weather):
    """Compute thermal comfort and heat risk indices from weather data."""
    temperature = weather["temperature"]
    humidity = weather["humidity"]

    heat_index = calculate_heat_index(temperature, humidity)

    return {
        "heat_index": heat_index,
        "heat_risk": classify_heat_risk(heat_index),
        "wbgt": None,
        "utci": None,
        "wbgt_status": "Pending validated calculation",
        "utci_status": "Pending validated calculation",
    }


if __name__ == "__main__":
    from src.weather import get_weather_data

    sample_place = {
        "name": "Hyderabad",
        "district": "Hyderabad",
        "state": "Telangana",
        "country": "India",
        "latitude": 17.3850,
        "longitude": 78.4867,
    }

    weather = get_weather_data(sample_place)
    results = calculate_indices(weather)

    print("\nHEATSHIELD AI - THERMAL ENGINE")
    print("-----------------------------")
    for key, value in results.items():
        print(f"{key}: {value}")
