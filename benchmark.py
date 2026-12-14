"""Compare classifiers, calibrate confidence, and evaluate abstention."""

import argparse
import csv
import json
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score

from data import CONDITIONS, SPLITS
from model import LABELS, RAW_WIDTH, Temporal, classify, logits, orbital_support, representation, summary

SEED = 712
NAMES = ("summary_raw", "summary_physics", "temporal_raw", "temporal_physics")
HIGH_CONFIDENCE = 0.90


def load(directory):
    sets = {}
    seen = set()
    for split in SPLITS:
        with np.load(directory / f"{split}.npz", allow_pickle=False) as dataset:
            data = dict(dataset)
        groups = set(data["trajectory"])
        if not groups or seen.intersection(groups):
            raise ValueError(f"Empty split or overlapping trajectory IDs in {split}")
        seen.update(groups)
        data["y"] = np.array([LABELS.index(label) if label in LABELS else -1 for label in data["family"]])
        if (data["y"] < 0).any() != (split == "unknown") or (split == "unknown" and (data["y"] >= 0).any()):
            raise ValueError(f"Unexpected class membership in {split}")
        sets[split] = data
    return sets


def nll(score, y, temperature=1.0):
    score = score.astype(np.float64) / temperature
    return float(np.mean(logsumexp(score, axis=1) - score[np.arange(len(y)), y]))


def fit(name, train, validation):
    kind, variant = name.split("_")
    use_physics = variant == "physics"
    x = representation(train["windows"], use_physics)
    val_x = representation(validation["windows"], use_physics)
    mean = x.mean(axis=(0, 1))
    scale = np.maximum(x.std(axis=(0, 1)), 1e-6)
    x, val_x = (x - mean) / scale, (val_x - mean) / scale
    artifact = {"schema_version": 1, "kind": kind, "physics": use_physics, "mean": mean, "scale": scale}
    if kind == "summary":
        regression = LogisticRegression(C=1, max_iter=300).fit(summary(x), train["y"])
        artifact["weight"], artifact["bias"] = regression.coef_, regression.intercept_
        return artifact

    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    network = Temporal(x.shape[-1])
    optimizer = torch.optim.AdamW(network.parameters(), lr=0.002, weight_decay=0.01)
    features = torch.from_numpy(x)
    y = torch.from_numpy(train["y"])
    val = torch.from_numpy(val_x)
    loss_best, epoch_best, state_best = float("inf"), None, None
    for epoch in range(24):
        for ids in np.array_split(rng.permutation(len(x)), max(1, len(x) // 96)):
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(network(features[ids]), y[ids])
            loss.backward()
            optimizer.step()
        with torch.inference_mode():
            loss = nll(network(val).numpy(), validation["y"])
        if loss < loss_best:
            loss_best, epoch_best = loss, epoch + 1
            state_best = {f"weight__{k}": v.detach().numpy().copy() for k, v in network.state_dict().items()}
    artifact["selected_epoch"] = epoch_best
    artifact.update(state_best)
    return artifact


def scores(score, y, temperature):
    probability = softmax(score.astype(np.float64) / temperature, axis=1)
    pred = probability.argmax(axis=1)
    correct = pred == y
    conf = probability.max(axis=1)
    reliability = []
    ece = 0.0
    for lo, hi in zip(np.arange(10) / 10, np.arange(1, 11) / 10, strict=True):
        match = (conf >= lo) & ((conf < hi) | ((hi == 1) & (conf == 1)))
        if match.any():
            acc, avg = float(correct[match].mean()), float(conf[match].mean())
            ece += float(match.mean()) * abs(acc - avg)
            reliability.append({"low": lo, "high": hi, "count": int(match.sum()), "accuracy": acc, "confidence": avg})
    return {
        "accuracy": float(correct.mean()),
        "macro_f1": float(f1_score(y, pred, labels=range(len(LABELS)), average="macro", zero_division=0)),
        "nll": nll(score, y, temperature),
        "ece_10": ece,
        "reliability": reliability,
        "confusion": confusion_matrix(y, pred, labels=range(len(LABELS))).tolist(),
    }


def calibrate(artifact, training, calibration, policy):
    score = logits(calibration["windows"], artifact)
    # Shrink toward the unscaled model. Nearly separable calibration data otherwise
    # drives the optimizer toward a vanishing temperature and saturated scores.
    result = minimize_scalar(lambda log_t: nll(score, calibration["y"], np.exp(log_t)) + 0.002 * log_t**2,
                             bounds=(np.log(0.25), np.log(4)), method="bounded")
    artifact["temperature"] = float(np.exp(result.x))
    points = np.median(training["windows"][:, :, RAW_WIDTH:RAW_WIDTH + 2], axis=1)
    quantiles = np.stack([
        np.quantile(points[training["y"] == cls], (0.05, 0.5, 0.95), axis=0)
        for cls in range(len(LABELS))
    ])
    artifact["support_center"] = quantiles[:, 1]
    artifact["support_scale"] = np.maximum((quantiles[:, 2] - quantiles[:, 0]) / 2, 1e-5)

    _, _, conf, support = classify(policy["windows"], artifact)
    # Set both gates using known-class policy data. Unknown families are held out.
    artifact["confidence_threshold"] = float(np.quantile(conf, 0.005, method="lower"))
    after_confidence = conf >= artifact["confidence_threshold"]
    artifact["support_threshold"] = float(np.quantile(support[after_confidence], 0.985, method="higher"))
    return {
        "temperature": artifact["temperature"],
        "confidence_threshold": artifact["confidence_threshold"],
        "support_threshold": artifact["support_threshold"],
        "policy_coverage": float((after_confidence & (support <= artifact["support_threshold"])).mean()),
        "calibration_nll_before": nll(score, calibration["y"]),
        "calibration_nll_after": nll(score, calibration["y"], artifact["temperature"]),
    }


def decisions(dataset, artifact):
    _, pred, confidence, support = classify(dataset["windows"], artifact)
    confidence_only = confidence >= artifact["confidence_threshold"]
    accepted = confidence_only & (support <= artifact["support_threshold"])
    return pred, confidence, support, confidence_only, accepted


def _decision_stats(pred, conf, accept, y):
    return {
        "windows": int(len(y)),
        "coverage": float(accept.mean()),
        "high_confidence_rate": float((conf >= HIGH_CONFIDENCE).mean()),
        "accepted_accuracy": float((pred[accept] == y[accept]).mean()) if accept.any() else None,
    }


def evaluate_policy(dataset, artifact, split):
    pred, conf, support, confidence_only, accepted = decisions(dataset, artifact)
    stats = {}
    keys = ("condition", "family") if split == "unknown" else ("condition",)
    masks = {"all": np.ones(len(pred), dtype=bool)}
    for key in keys:
        masks.update({str(value): dataset[key] == value for value in np.unique(dataset[key])})
    for name, mask in masks.items():
        args = pred[mask], conf[mask]
        ys = dataset["y"][mask]
        stats[name] = {
            "confidence_only": _decision_stats(*args, confidence_only[mask], ys),
            "confidence_and_support": _decision_stats(*args, accepted[mask], ys),
        }

    rows = []
    for index in range(len(pred)):
        rows.append({
            "split": split,
            "trajectory": dataset["trajectory"][index],
            "family": dataset["family"][index],
            "condition": dataset["condition"][index],
            "window_start": dataset["start"][index],
            "predicted_family": LABELS[pred[index]],
            "confidence": conf[index],
            "support_distance": support[index],
            "confidence_only": bool(confidence_only[index]),
            "accepted": bool(accepted[index]),
        })
    return stats, rows


def threshold_curve(known, unknown, artifact):
    kp, kc, ks, _, _ = decisions(known, artifact)
    _, uc, us, _, _ = decisions(unknown, artifact)
    # Include empirical quantiles so near-one scores still produce a full sweep.
    thresholds = np.unique(np.r_[
        0.0, np.linspace(0.5, 0.99, 24), np.quantile(kc, np.linspace(0, 1, 51)),
        artifact["confidence_threshold"],
    ])
    curve = []
    for threshold, use_support in product(thresholds, (False, True)):
        ka, ua = kc >= threshold, uc >= threshold
        if use_support:
            ka &= ks <= artifact["support_threshold"]
            ua &= us <= artifact["support_threshold"]
        curve.append({
            "threshold": float(threshold), "support_gate": use_support,
            "known_coverage": float(ka.mean()),
            "known_accuracy": float((kp[ka] == known["y"][ka]).mean()) if ka.any() else None,
            "unfamiliar_accepted": float(ua.mean()),
        })
    return curve


def run(dataset, output):
    data = load(dataset)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    artifacts, validation = {}, {}
    for name in NAMES:
        artifact = fit(name, data["train"], data["select"])
        artifacts[name] = artifact
        validation[name] = scores(logits(data["select"]["windows"], artifact), data["select"]["y"], 1.0)
        print(name, validation[name]["macro_f1"], flush=True)
    selected = min(NAMES, key=lambda name: (-validation[name]["macro_f1"], validation[name]["nll"]))
    calibration = calibrate(artifacts[selected], data["train"], data["calibrate"], data["policy"])

    report = {
        "schema_version": 1,
        "known_classes": LABELS,
        "selected_model": selected,
        "selection": validation,
        "calibration": calibration,
        "counts": {
            split: {"trajectories": len(set(entry["trajectory"])), "windows": len(entry["y"])}
            for split, entry in data.items()
        },
        "known_test": {
            name: scores(logits(data["test"]["windows"], artifact), data["test"]["y"],
                         artifact.get("temperature", 1.0))
            for name, artifact in artifacts.items()
        },
    }
    selected_model = artifacts[selected]
    test_scores = logits(data["test"]["windows"], selected_model)
    report["reliability_by_condition"] = {}
    for condition in CONDITIONS:
        mask = data["test"]["condition"] == condition
        report["reliability_by_condition"][condition] = {
            "before": scores(test_scores[mask], data["test"]["y"][mask], 1.0),
            "after": scores(test_scores[mask], data["test"]["y"][mask], selected_model["temperature"]),
        }
    decisions_rows = []
    for split in ("test", "unknown"):
        report[f"{split}_policy"], rows = evaluate_policy(data[split], selected_model, split)
        decisions_rows.extend(rows)
    report["threshold_curve"] = threshold_curve(data["test"], data["unknown"], selected_model)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".result-") as temp:
        stage = Path(temp) / "benchmark"
        stage.mkdir()
        np.savez_compressed(stage / "model.npz", **selected_model)
        (stage / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        with (stage / "decisions.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(decisions_rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(decisions_rows)
        stage.rename(output)
    print(f"Selected {selected}; saved held-out report and model at {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.dataset, args.out)
