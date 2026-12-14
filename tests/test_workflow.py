from pathlib import Path

import numpy as np
import pytest

from benchmark import load
from data import channels, positions
from model import orbital_support
from predict import load_windows, predict

ROOT = Path(__file__).resolve().parents[1]


def test_orbital_elements_recovered_from_known_state():
    state = np.array([[8000, 0, 0, 0, 6.5, 0]])
    features = channels(state, np.eye(6)[None, :, :], ["updated"])
    assert features[0, 9] == pytest.approx(abs(6.5**2 * 8000 / 398600.4418 - 1))
    assert features[0, 10] == pytest.approx(0)


def test_support_distance_uses_candidates_own_family():
    features = np.zeros((2, 20, 12))
    features[:, :, 9:11] = [0.1, 0.3]
    distance = orbital_support(features, np.array([0, 1]), np.array([[0.1, 0.3], [0.1, 1.0]]),
                               np.full((2, 2), 0.1))
    np.testing.assert_allclose(distance, [0, 7])


def test_generation_repeatability_and_split_overlap_guard(tmp_path):
    first = positions("low_inclination", np.random.default_rng(101))
    second = positions("low_inclination", np.random.default_rng(101))
    np.testing.assert_array_equal(first, second)
    for split in ("train", "select"):
        np.savez(tmp_path / f"{split}.npz", trajectory=["duplicated"], family=["low_inclination"])
    with pytest.raises(ValueError, match="overlapping trajectory"):
        load(tmp_path)


def test_prediction_replay_and_invalid_cadence(tmp_path):
    sample = ROOT / "results" / "example_sequence.npz"
    artifact = ROOT / "results" / "model.npz"
    output = predict(sample, artifact)
    assert output["schema_version"] == 1
    assert len(output["windows"]) == 4
    assert all(window["label"] is None for window in output["windows"])
    with np.load(sample, allow_pickle=False) as archive:
        arrays = dict(archive)
    arrays["time_s"] += np.arange(len(arrays["time_s"]))
    invalid = tmp_path / "invalid.npz"
    np.savez(invalid, **arrays)
    with pytest.raises(ValueError, match="cadence"):
        load_windows(invalid)
