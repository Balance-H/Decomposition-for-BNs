"""Render v2 figures and Table II directly from study raw.csv files."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .summary import save


INK = "#163047"
SUBTLE = "#486174"
COLORS = ("#1967A2", "#CE5B24", "#078574", "#8B5799")
GROUPS = (("asia", "survey"), ("child", "insurance", "mildew", "alarm"),
          ("hepar2", "hailfinder", "win95pts", "pathfinder"))
NAMES = {"hepar2": "Hepar2", "win95pts": "Win95pts"}


def _name(net):
    return NAMES.get(net, net.capitalize())


def _canvas(study, title, status, size):
    from matplotlib.figure import Figure

    fig = Figure(figsize=size, facecolor="white")
    line = 1 - .45 / size[1]
    fig.text(.064, line, title, fontsize=18, weight="bold", color=INK)
    fig.text(.985, line, f"V2   /   FIGURE {study[-1]}", fontsize=10, color=COLORS[0],
             ha="right", weight="bold")
    fig.text(.064, line - .27 / size[1], status, fontsize=10, color=SUBTLE)
    return fig


def _style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DCE5EC", linewidth=.7)
    ax.tick_params(colors=SUBTLE, labelsize=9, length=0, pad=6)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#B1C1CA")
    ax.margins(y=.08)


def _timing(rows, status):
    networks = list(dict.fromkeys(r["network"] for r in rows))
    sizes = {int(r["size"]) for r in rows}
    if len(sizes) != 1:
        raise ValueError("Figure 2 requires one sample size")
    fig = _canvas("fig2", "Parallel parameter learning",
                  f"{status}    /    {sizes.pop():,} samples per trial", (10.8, 5.5))
    ax = fig.subplots()
    fig.subplots_adjust(left=.08, right=.98, top=.77, bottom=.20)
    _style(ax)
    ax.axhline(1, ls="--", color=SUBTLE, linewidth=1, label="Equal time")
    rng = np.random.default_rng(0)  # Horizontal jitter only.
    labels = []
    for i, network in enumerate(networks):
        ratios = [float(r["ratio"]) for r in rows if r["network"] == network and not r.get("error")]
        label = _name(network)
        if ratios:
            avg = np.mean(ratios)
            ax.scatter(i + rng.uniform(-.21, .21, len(ratios)), ratios,
                       color=COLORS[0], s=14, alpha=.45, edgecolors="none")
            ax.hlines(avg, i - .28, i + .28, colors=COLORS[1], lw=2.7)
            label += f"\n{avg:.2f}×"
        labels.append(label)
    ax.set_xticks(range(len(networks)), labels)
    ax.set_xlim(-.5, len(networks) - .5)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Global time / parallel time", color=INK, labelpad=10)
    fig.text(.064, .042, "Dots show individual trials. Orange bars and labels show mean ratios. "
             "The dashed line marks equal times.", fontsize=9, color=SUBTLE)
    return fig


def _accuracy(study, rows, status):
    from matplotlib.patches import Patch

    discrete = study == "fig3"
    values = defaultdict(list)
    for row in rows:
        if not row.get("error"):
            values[row["network"], int(row["size"])].append(row)
    networks = list(dict.fromkeys(r["network"] for r in rows))
    sizes = sorted({int(r["size"]) for r in rows})
    if discrete:
        groups = [[n for n in group if n in networks] for group in GROUPS]
        groups.append([n for n in networks if not any(n in group for group in GROUPS)])
        groups = [group for group in groups if group]
        title = "Discrete networks"
        metric = ("bhattacharyya", "Bhattacharyya distance")
    else:
        groups = [networks]
        title = "Gaussian networks"
        metric = ("wasserstein", "Wasserstein distance  W₂")
    metrics = [("kl", "KL(estimated ‖ true)  ·  nats"), ("hellinger", "Hellinger distance  H"), metric]
    height = 2.1 + 2.9 * len(groups)
    fig = _canvas(study, title, status, (13.5, height))
    panels = fig.subplots(len(groups), 3, squeeze=False)
    fig.subplots_adjust(left=.064, right=.985, top=1 - 1.62 / height,
                        bottom=.7 / height, hspace=.55, wspace=.23)
    for i, group in enumerate(groups):
        box = panels[i, 0].get_position()
        y = box.y1 + .09 / height
        handles = [Patch(facecolor=COLORS[j % len(COLORS)], label=_name(n) if discrete else n)
                   for j, n in enumerate(group)]
        fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(.06, y),
                   ncol=len(group), frameon=False, fontsize=10, handlelength=1.1,
                   borderaxespad=0, labelcolor=INK)
        for ax, (key, label) in zip(panels[i], metrics):
            _style(ax)
            if i == 0:
                pos = ax.get_position()
                fig.text((pos.x0 + pos.x1) / 2, pos.y1 + .54 / height,
                         label, ha="center", color=INK, fontsize=12, weight="bold")
            width = .8 / len(group)
            for j, net in enumerate(group):
                color = COLORS[j % len(COLORS)]
                samples, positions = [], []
                for k, size in enumerate(sizes):
                    if values[net, size]:
                        samples.append([float(r[key]) for r in values[net, size]])
                        positions.append(k + width * (j - (len(group) - 1) / 2))
                if samples:
                    ax.boxplot(samples, positions=positions, widths=.82 * width,
                               manage_ticks=False, patch_artist=True,
                               boxprops=dict(color=color, facecolor=color, alpha=.78),
                               medianprops=dict(color=INK, lw=1.2),
                               whiskerprops=dict(color=color), capprops=dict(color=color),
                               flierprops=dict(marker="o", markersize=2, markeredgewidth=0,
                                               markerfacecolor=color, alpha=.55))
            ax.set_xticks(range(len(sizes)), [f"{s:,}" for s in sizes])
            ax.set_xlim(-.52, len(sizes) - .48)
            ax.set_ylim(bottom=min(0, ax.get_ylim()[0]))
    fig.text(.064, .12 / height,
             "Sample size on each horizontal axis. Boxes show quartiles and medians. "
             "Whiskers extend to observations within 1.5 IQR. Dots show outliers.",
             color=SUBTLE, fontsize=9)
    return fig


def _table(rows):
    keys = [f"{method}_{metric}" for metric in ("s", "rmse") for method in ("decom", "lossless", "bp")]
    groups = defaultdict(list)
    for row in rows:
        groups[row["network"], int(row["size"])].append(row)
    output = []
    for (network, size), group in sorted(groups.items()):
        ok = [r for r in group if not r.get("error")]
        result = dict(network=network, size=size, completed=len(ok), failed=len(group)-len(ok))
        for key in keys:
            result[key] = np.mean([float(r[key]) for r in ok]) if ok else ""
        output.append(result)
    return output


def render(root):
    found = False
    for study in ("fig2", "fig3", "fig4", "table2"):
        path = root / study / "raw.csv"
        if not path.exists():
            continue
        with path.open(encoding="utf-8", newline="") as src:
            rows = list(csv.DictReader(src))
        if not rows:
            raise ValueError(f"empty input: {path}")
        manifest = path.with_name("manifest.json")
        meta = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}
        failed = sum(bool(r.get("error")) for r in rows)
        status = "Smoke test    /    " if meta.get("smoke") else ""
        completed = f"{len(rows) - failed:,}"
        if "expected" in meta:
            completed += f" of {meta['expected']:,}"
        status += f"{completed} trials successful    /    {failed:,} failed"
        if study == "table2":
            target = root / "table2.csv"
            save(target, _table(rows))
        else:
            target = root / f"{study}.png"
            fig = _timing(rows, status) if study == "fig2" else _accuracy(study, rows, status)
            fig.savefig(target, dpi=220)
        print(f"{target}    {status}")
        found = True
    if not found:
        raise FileNotFoundError(f"no study raw.csv files under {root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="output root containing study folders")
    render(parser.parse_args().directory)
