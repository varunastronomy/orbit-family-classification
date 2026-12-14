"""Generate portfolio media directly from the benchmark report."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from data import FAMILIES, UNFAMILIAR

BG, PANEL, TEXT, MUTED = "#081321", "#0e1d2d", "#f1f6ff", "#a2b6cb"
CYAN, VIOLET, AMBER = "#5eead4", "#abb1ff", "#ffc48d"
NAMES = ("Low inclination", "High inclination", "Eccentric")


def frame(fig):
    fig.canvas.draw()
    return Image.fromarray(np.asarray(fig.canvas.buffer_rgba()).copy()).convert("RGB")


def new_figure(width, height):
    return plt.figure(figsize=(width, height), dpi=100, facecolor=BG)


def caption(fig, x, y, content, size, color=TEXT, weight="normal"):
    return fig.text(x, y, content, color=color, fontsize=size, weight=weight)


def style(axis):
    axis.set_facecolor(PANEL)
    axis.set_axisbelow(True)
    axis.grid(color="#243a51", alpha=0.65)
    axis.tick_params(colors=MUTED, labelsize=10)
    for spine in axis.spines.values():
        spine.set_color("#243a51")


def loop(frames, path):
    durations = [200] * (len(frames) - 1) + [1450]
    frames[0].save(path, save_all=True, append_images=frames[1:],
                   optimize=True, loop=0, duration=durations)


def cover(path, report, dataset):
    fig = new_figure(11.6, 5.8)
    caption(fig, 0.057, 0.855, "SYNTHETIC ORBIT BENCHMARK", 12, CYAN, "bold")
    caption(fig, 0.054, 0.67, "Orbit family\nclassification", 35, TEXT, "bold")
    caption(fig, 0.057, 0.565, "Physics features and calibrated abstention", 14, MUTED)
    best = report["selected_model"]
    f1 = report["known_test"][best]["macro_f1"]
    coverage = report["test_policy"]["all"]["confidence_and_support"]["coverage"]
    caption(fig, 0.057, 0.34, f"{f1:.2%}", 30, CYAN, "bold")
    caption(fig, 0.057, 0.27, "Known-family macro-F1", 11, MUTED)
    caption(fig, 0.29, 0.34, f"{coverage:.1%}", 30, VIOLET, "bold")
    caption(fig, 0.29, 0.27, "Known windows kept", 11, MUTED)
    n = sum(entry["trajectories"] for entry in report["counts"].values())
    caption(fig, 0.057, 0.11, f"{n} grouped trajectories  ·  4 unfamiliar families", 12, MUTED)
    axis = fig.add_axes([0.56, 0.17, 0.39, 0.63])
    style(axis)
    with np.load(dataset / "test.npz", allow_pickle=False) as archive:
        x, labels = archive["windows"], archive["family"]
        points = np.median(x[:, :, 9:11], axis=1)[::12]
        labels = labels[::12]
    with np.load(dataset / "unknown.npz", allow_pickle=False) as archive:
        unknown = np.median(archive["windows"][:, :, 9:11], axis=1)[::12]
    for family, name, color in zip(FAMILIES, NAMES, (CYAN, VIOLET, AMBER), strict=True):
        e, i = points[labels == family].T
        axis.scatter(e, np.rad2deg(i), s=13, alpha=0.82, color=color, label=name)
    axis.scatter(unknown[:, 0], np.rad2deg(unknown[:, 1]), s=10, marker="x", alpha=0.62,
                 color=MUTED, label="Unfamiliar")
    guide = axis.legend(loc="upper right", fontsize=8, facecolor=PANEL, edgecolor="#243a51")
    plt.setp(guide.get_texts(), color=TEXT)
    axis.set_xlabel("Estimated eccentricity", color=MUTED)
    axis.set_ylabel("Estimated inclination (deg)", color=MUTED)
    axis.set_title("Held-out trajectory features", loc="left", color=TEXT, pad=12)
    frame(fig).save(path, "WEBP", quality=92)
    plt.close(fig)


def ablation(path, report):
    fig = new_figure(8.4, 4.65)
    caption(fig, 0.085, 0.90, "What do physics features add?", 20, weight="bold")
    caption(fig, 0.085, 0.83, "Macro-F1 on 1,728 held-out synthetic windows", 11, MUTED)
    axis = fig.add_axes([0.28, 0.18, 0.65, 0.55])
    style(axis)
    names = ("Summary model\nraw inputs", "Summary model\nwith physics",
             "Temporal CNN\nraw inputs", "Temporal CNN\nwith physics")
    keys = ("summary_raw", "summary_physics", "temporal_raw", "temporal_physics")
    values = [report["known_test"][key]["macro_f1"] for key in keys]
    axis.set(yticks=np.arange(4), yticklabels=names, xlim=(0, 1.14))
    axis.set_xticks(np.linspace(0, 1, 6), [f"{x:.0%}" for x in np.linspace(0, 1, 6)])
    axis.invert_yaxis()
    bars = axis.barh(np.arange(4), np.zeros(4), color=(VIOLET, CYAN, VIOLET, CYAN), height=0.58)
    labels = [axis.text(0, i, "", color=TEXT, va="center", size=10) for i in range(4)]
    frames = []
    for step in range(21):
        for index, (bar, value, label) in enumerate(zip(bars, values, labels, strict=True)):
            fraction = np.clip((step - index * 3) / 9, 0, 1)
            bar.set_width(value * fraction)
            label.set_position((value * fraction + 0.017, index))
            label.set_text(f"{value:.2%}" if fraction >= 1 else "")
        frames.append(frame(fig))
    loop(frames, path)
    plt.close(fig)


def policy(path, report):
    fig = new_figure(8.4, 4.65)
    caption(fig, 0.09, 0.90, "When should the model withhold a label?", 18, weight="bold")
    caption(fig, 0.09, 0.83, "Fraction of windows accepted after applying each policy", 10, MUTED)
    axis = fig.add_axes([0.29, 0.16, 0.65, 0.58])
    style(axis)
    axis.set(xlim=(0, 1.16), ylim=(-0.8, 4.8), yticks=np.arange(5), yticklabels=[
        "Known families", "Middle inclination", "Near polar", "Intermediate\neccentricity", "Larger orbit\n(overlapping features)",
    ])
    axis.set_xticks(np.linspace(0, 1, 6), [f"{x:.0%}" for x in np.linspace(0, 1, 6)])
    axis.invert_yaxis()
    rows = [report["test_policy"]["all"], *[report["unknown_policy"][name] for name in UNFAMILIAR]]
    y = np.arange(len(rows))
    bar0 = axis.barh(y - 0.17, np.zeros(len(rows)), 0.26, color=VIOLET, label="Confidence only")
    bar1 = axis.barh(y + 0.17, np.zeros(len(rows)), 0.26, color=CYAN, label="Confidence + support")
    legend = fig.legend(handles=[bar0, bar1], loc="lower center", ncol=2, frameon=False, fontsize=10)
    plt.setp(legend.get_texts(), color=TEXT)
    texts = [[axis.text(0, i + offset, "", color=TEXT, va="center", size=8) for i in y]
             for offset in (-0.17, 0.17)]
    frames = []
    for step in range(23):
        for group, (bars, policy_name) in enumerate(zip((bar0, bar1), ("confidence_only", "confidence_and_support"), strict=True)):
            for i, (bar, row) in enumerate(zip(bars, rows, strict=True)):
                value = row[policy_name]["coverage"]
                fraction = np.clip((step - group * 9) / 10, 0, 1)
                bar.set_width(fraction * value)
                label = texts[group][i]
                label.set_position((fraction * value + 0.017, label.get_position()[1]))
                label.set_text(f"{value:.1%}" if fraction == 1 else "")
        frames.append(frame(fig))
    loop(frames, path)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report = json.loads(args.report.read_text())
    cover(args.out / "cover.webp", report, args.dataset)
    ablation(args.out / "physics-ablation.gif", report)
    policy(args.out / "abstention-replay.gif", report)
