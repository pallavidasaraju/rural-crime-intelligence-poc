"""
Rural Crime Intelligence Platform — Synthetic Data Generator
Generates synthetic rural crime incident data, social media signals, and geospatial risk datasets.
"""
from __future__ import annotations
import random
import math
from datetime import datetime, timedelta
from typing import Any

CRIME_TYPES = ["Farm Machinery Theft", "Livestock Theft", "Fly Tipping", "Vehicle Theft", "Copper Theft", "Arson"]
COUNTIES = ["Shropshire", "Herefordshire", "Devon", "Norfolk", "Yorkshire", "Lincolnshire", "Cornwall"]
SENTIMENT_LABELS = ["Crime Alert", "Warning", "Suspicious Activity", "Scam Attempt", "Community Notice"]
NLP_ENTITIES = ["vehicle", "livestock", "machinery", "location", "suspect_description", "incident_time"]
RISK_LEVELS = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
INSURANCE_CATEGORIES = ["Farm Property", "Livestock", "Agricultural Vehicle", "Rural Business"]


def random_coords_uk_rural() -> tuple[float, float]:
    """Approximate UK rural coordinates."""
    lat = random.uniform(50.5, 55.5)
    lon = random.uniform(-4.5, 1.5)
    return round(lat, 4), round(lon, 4)


def random_date(start_days_ago: int = 365, end_days_ago: int = 0) -> datetime:
    days = random.randint(end_days_ago, start_days_ago)
    return datetime.now() - timedelta(days=days)


def generate_crime_incidents(n: int = 300) -> list[dict[str, Any]]:
    records = []
    for i in range(n):
        lat, lon = random_coords_uk_rural()
        incident_date = random_date(365, 0)
        records.append({
            "incident_id": f"INC-{i+1:06d}",
            "crime_type": random.choice(CRIME_TYPES),
            "county": random.choice(COUNTIES),
            "latitude": lat,
            "longitude": lon,
            "incident_date": incident_date.strftime("%Y-%m-%d"),
            "reported_value_gbp": round(random.uniform(500, 50000), 2),
            "insurance_category": random.choice(INSURANCE_CATEGORIES),
            "risk_level": random.choice(RISK_LEVELS),
            "month": incident_date.strftime("%Y-%m"),
        })
    return records


def generate_social_media_signals(n: int = 200) -> list[dict[str, Any]]:
    """Simulated NLP-processed social media intelligence signals."""
    signals = []
    for i in range(n):
        lat, lon = random_coords_uk_rural()
        post_date = random_date(180, 0)
        entities_detected = random.sample(NLP_ENTITIES, random.randint(1, 4))
        signals.append({
            "signal_id": f"SIG-{i+1:05d}",
            "platform": random.choice(["Facebook Rural Watch", "NextDoor", "Twitter/X", "WhatsApp Group"]),
            "sentiment_label": random.choice(SENTIMENT_LABELS),
            "crime_type_predicted": random.choice(CRIME_TYPES),
            "county": random.choice(COUNTIES),
            "latitude": lat,
            "longitude": lon,
            "confidence_score": round(random.uniform(0.55, 0.99), 2),
            "entities_detected": entities_detected,
            "entity_count": len(entities_detected),
            "post_date": post_date.strftime("%Y-%m-%d"),
            "llm_classified": True,
            "verified": random.random() > 0.4,
        })
    return signals


def generate_spatial_risk_grid(incidents: list[dict]) -> list[dict[str, Any]]:
    """Aggregate incidents into spatial risk cells by county."""
    county_stats: dict[str, dict] = {}
    for inc in incidents:
        c = inc["county"]
        if c not in county_stats:
            county_stats[c] = {"incidents": 0, "total_value": 0.0, "high_risk": 0}
        county_stats[c]["incidents"] += 1
        county_stats[c]["total_value"] += inc["reported_value_gbp"]
        if inc["risk_level"] in ("HIGH", "CRITICAL"):
            county_stats[c]["high_risk"] += 1
    result = []
    for county, stats in county_stats.items():
        risk_score = min(100, int(stats["incidents"] * 2.5 + stats["high_risk"] * 5))
        result.append({
            "county": county,
            "total_incidents": stats["incidents"],
            "total_value_gbp": round(stats["total_value"], 2),
            "high_risk_incidents": stats["high_risk"],
            "spatial_risk_score": risk_score,
            "risk_band": "HIGH" if risk_score >= 70 else ("MEDIUM" if risk_score >= 40 else "LOW"),
        })
    return sorted(result, key=lambda x: x["spatial_risk_score"], reverse=True)


if __name__ == "__main__":
    incidents = generate_crime_incidents(300)
    signals = generate_social_media_signals(200)
    grid = generate_spatial_risk_grid(incidents)
    print(f"Incidents: {len(incidents)}, Social media signals: {len(signals)}")
    print(f"Spatial risk grid: {len(grid)} counties")
    print(f"Highest risk: {grid[0]['county']} (score: {grid[0]['spatial_risk_score']})")
