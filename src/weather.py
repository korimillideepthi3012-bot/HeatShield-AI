import requests
from datetime import datetime


def search_locations(location):
    """Search geographic places matching a query string via Open-Meteo."""
    url = "https://geocoding-api.open-meteo.com/v1/search"

    params = {
        "name": location,
        "count": 10,
        "language": "en",
        "format": "json",
    }

    response = requests.get(url, params=params, timeout=15)
    response.raise_for_status()

    results = response.json().get("results", [])
    locations = []

    for place in results:
        locations.append({
            "name": place.get("name", "Unknown"),
            "district": place.get("admin2", ""),
            "state": place.get("admin1", ""),
            "country": place.get("country", ""),
            "latitude": place["latitude"],
            "longitude": place["longitude"],
        })

    return locations


def get_weather_data(place):
    """Fetch current weather conditions and nearest hourly solar radiation."""
    latitude = place["latitude"]
    longitude = place["longitude"]

    url = "https://api.open-meteo.com/v1/forecast"

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "current": "temperature_2m,relative_humidity_2m,wind_speed_10m",
        "hourly": "shortwave_radiation",
        "timezone": "auto",
    }

    response = requests.get(url, params=params, timeout=15)
    response.raise_for_status()

    data = response.json()
    current = data["current"]
    hourly = data["hourly"]

    current_time = datetime.fromisoformat(current["time"])
    times = [datetime.fromisoformat(t) for t in hourly["time"]]

    if times:
        index = min(
            range(len(times)),
            key=lambda i: abs((times[i] - current_time).total_seconds()),
        )
        radiation = hourly["shortwave_radiation"][index]
    else:
        radiation = None

    return {
        "city": place.get("name", "Unknown"),
        "district": place.get("district", ""),
        "state": place.get("state", ""),
        "country": place.get("country", ""),
        "temperature": current["temperature_2m"],
        "humidity": current["relative_humidity_2m"],
        "wind_speed": current["wind_speed_10m"],
        "solar_radiation": radiation,
        "latitude": latitude,
        "longitude": longitude,
    }
