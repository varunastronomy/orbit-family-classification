"""Classify fixed-length windows from a Project 2 sequence NPZ."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data import STARTS, WINDOW, channels
from model import LABELS, classify


def load_windows(sequence):
    with np.load(sequence, allow_pickle=False) as archive:
        time = archive["time_s"]
        state = archive["gated_state"]
        covariance = archive["gated_covariance"]
        status = archive["gated_status"]
    if time.ndim != 1 or len(time) != len(state) or not np.isfinite(time).all():
        raise ValueError("Expected one finite timestamp per state")
    if not np.allclose(np.diff(time), 60, rtol=0, atol=1e-6):
        raise ValueError("Classifier requires one-minute cadence")
    starts = np.arange(STARTS[0], len(time) - WINDOW + 1, WINDOW)
    if not len(starts):
        raise ValueError("Insufficient rows for one complete window with warmup")
    windows = np.stack([
        channels(state[start:start + WINDOW], covariance[start:start + WINDOW], status[start:start + WINDOW])
        for start in starts
    ])
    return time, starts, windows


def predict(sequence, artifact):
    time, starts, windows = load_windows(sequence)
    with np.load(artifact, allow_pickle=False) as archive:
        model = dict(archive)
    if model["schema_version"] != 1:
        raise ValueError("Unsupported model bundle schema")
    _, labels, confidence, support = classify(windows, model)
    predictions = []
    for index, start in enumerate(starts):
        reasons = []
        if confidence[index] < model["confidence_threshold"]:
            reasons.append("low_confidence")
        if support[index] > model["support_threshold"]:
            reasons.append("outside_class_support")
        top = LABELS[labels[index]]
        predictions.append({
            "start_s": float(time[start]),
            "end_s": float(time[start + WINDOW - 1]),
            "label": None if reasons else top,
            "top_candidate": top,
            "known_class_confidence": float(confidence[index]),
            "support_distance": float(support[index]),
            "abstention_reasons": reasons,
        })
    return {"schema_version": 1, "windows": predictions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", type=Path)
    parser.add_argument("--model", type=Path, default=Path(__file__).with_name("results") / "model.npz")
    args = parser.parse_args()
    torch.set_num_threads(1)
    try:
        print(json.dumps(predict(args.sequence, args.model), indent=2, allow_nan=False))
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"predict: {error}\n")


if __name__ == "__main__":
    main()
