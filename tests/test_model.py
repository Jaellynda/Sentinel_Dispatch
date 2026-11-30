import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest  # noqa: E402

from model import haversine_km, nearest_station, train, ZONES  # noqa: E402

CSV = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sentinel_dispatch_data.csv")


@pytest.fixture(scope="module")
def tm():
    return train(CSV)


def test_model_beats_baseline(tm):
    assert tm.mae < tm.baseline_mae * 0.8


def test_storm_slower_than_clear(tm):
    base = {"Incident_Type": "Medical", "Unit_Type": "Ambulance", "Priority": 1, "Hour_of_Day": 3}
    assert tm.predict({**base, "Weather_Index": "Storm"}) > tm.predict({**base, "Weather_Index": "Clear"}) + 15


def test_shap_values_add_up_to_prediction(tm):
    x = {"Incident_Type": "Structure Fire", "Unit_Type": "Engine", "Priority": 3, "Weather_Index": "Snow", "Hour_of_Day": 8}
    base, contrib = tm.explain(x)
    assert set(contrib) == {"Incident_Type", "Unit_Type", "Priority", "Weather_Index", "Hour_of_Day"}
    assert abs(base + sum(contrib.values()) - tm.predict(x)) < 1e-6


def test_geo_helpers():
    assert haversine_km((0, 0), (0, 1)) == pytest.approx(111.19, rel=1e-3)
    station, km = nearest_station(ZONES["98107 – Ballard"])
    assert "Ballard" in station["name"] and km < 1
