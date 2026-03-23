"""Tests for Rural Crime Intelligence Platform."""
import pytest
from sample_data import generate_crime_incidents, generate_social_media_signals, generate_spatial_risk_grid


def test_incidents_count():
    inc = generate_crime_incidents(80)
    assert len(inc) == 80


def test_incident_fields():
    inc = generate_crime_incidents(10)
    required = ["incident_id", "crime_type", "county", "latitude", "longitude",
                "incident_date", "reported_value_gbp", "insurance_category", "risk_level", "month"]
    for i in inc:
        for field in required:
            assert field in i, f"Missing: {field}"


def test_uk_coordinates():
    inc = generate_crime_incidents(50)
    for i in inc:
        assert 50.0 <= i["latitude"] <= 56.0, f"Lat out of range: {i['latitude']}"
        assert -5.0 <= i["longitude"] <= 2.0, f"Lon out of range: {i['longitude']}"


def test_reported_value_positive():
    inc = generate_crime_incidents(50)
    for i in inc:
        assert i["reported_value_gbp"] > 0


def test_risk_levels_valid():
    valid = {"LOW", "MEDIUM", "HIGH", "CRITICAL"}
    inc = generate_crime_incidents(50)
    for i in inc:
        assert i["risk_level"] in valid


def test_social_media_signals_count():
    sigs = generate_social_media_signals(60)
    assert len(sigs) == 60


def test_signal_fields():
    sigs = generate_social_media_signals(10)
    required = ["signal_id", "platform", "sentiment_label", "crime_type_predicted",
                "county", "latitude", "longitude", "confidence_score", "entities_detected",
                "entity_count", "post_date", "llm_classified", "verified"]
    for s in sigs:
        for field in required:
            assert field in s, f"Missing: {field}"


def test_confidence_score_range():
    sigs = generate_social_media_signals(50)
    for s in sigs:
        assert 0.0 <= s["confidence_score"] <= 1.0


def test_llm_classified_always_true():
    sigs = generate_social_media_signals(50)
    for s in sigs:
        assert s["llm_classified"] is True


def test_entity_count_matches_list():
    sigs = generate_social_media_signals(50)
    for s in sigs:
        assert s["entity_count"] == len(s["entities_detected"])


def test_spatial_risk_grid_not_empty():
    inc = generate_crime_incidents(100)
    grid = generate_spatial_risk_grid(inc)
    assert len(grid) > 0


def test_spatial_risk_fields():
    inc = generate_crime_incidents(100)
    grid = generate_spatial_risk_grid(inc)
    for g in grid:
        assert "county" in g
        assert "spatial_risk_score" in g
        assert "risk_band" in g
        assert "total_incidents" in g


def test_spatial_risk_spells_sum():
    inc = generate_crime_incidents(100)
    grid = generate_spatial_risk_grid(inc)
    total = sum(g["total_incidents"] for g in grid)
    assert total == 100


def test_risk_band_valid():
    valid = {"LOW", "MEDIUM", "HIGH"}
    inc = generate_crime_incidents(100)
    grid = generate_spatial_risk_grid(inc)
    for g in grid:
        assert g["risk_band"] in valid
