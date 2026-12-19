def generate_alert(risk):
    """Return a public safety advisory message for the given risk tier."""
    alerts = {
        "Low": "Low heat risk. Continue normal precautions.",
        "Moderate": "Moderate heat risk. Drink water regularly and stay cool.",
        "High": "High heat risk. Reduce outdoor activity during hot periods.",
        "Very High": "Very high heat risk. Avoid strenuous outdoor activity and seek a cool place.",
    }

    return alerts.get(
        risk,
        "Risk category unavailable. Monitor local weather updates.",
    )


if __name__ == "__main__":
    print("HEATSHIELD AI - ALERT SYSTEM")
    print("----------------------------")

    for risk in ["Low", "Moderate", "High", "Very High"]:
        print(f"\n{risk}:")
        print(generate_alert(risk))
