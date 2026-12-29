"""Create a compact benchmark chart from CSV results for two CIFAR datasets."""

import argparse
import csv
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter


STYLES = {
    "sgd": ("SGD", "#2A68A7", "o"),
    "adamw": ("AdamW", "#007D6D", "s"),
    "muon_adamw": ("Muon-AdamW", "#B54D24", "^"),
}
DATASETS = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100"}
INK = "#142F46"


def draw(rows, output):
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 6), width_ratios=(1.7, 1))
    fig.subplots_adjust(left=.075, right=.91, top=.80, bottom=.13, hspace=.55, wspace=.35)
    for i, (dataset, label) in enumerate(DATASETS.items()):
        curve, summary = axes[i]
        for j, (key, (name, color, marker)) in enumerate(STYLES.items()):
            subset = [r for r in rows if r['dataset'] == dataset and r['optimizer'] == key]
            epochs = sorted({int(r['epoch']) for r in subset})
            seed_scores = [float(r['test_acc']) for r in subset if r['test_acc']]
            values = [[float(r['val_acc']) for r in subset if int(r['epoch']) == e] for e in epochs]
            if not seed_scores or any(len(x) != len(seed_scores) for x in values):
                raise ValueError(f"Missing epochs or scores in {dataset} / {name}")
            means = [statistics.mean(x) for x in values]
            stds = [statistics.stdev(x) if len(x) > 1 else 0 for x in values]
            curve.plot(epochs, means, color=color, marker=marker, ms=5, lw=2, label=name)
            curve.fill_between(epochs, [m-s for m, s in zip(means, stds)],
                               [m+s for m, s in zip(means, stds)], color=color, alpha=.12)
            y = 2-j
            offsets = [0.11 * (k - (len(seed_scores) - 1) / 2) for k in range(len(seed_scores))]
            summary.plot(seed_scores, [y + dy for dy in offsets], linestyle='none', marker=marker,
                         color=color, ms=5, alpha=.8)
            score = statistics.mean(seed_scores)
            summary.plot([score,score], [y-.18,y+.18], lw=2.5, color=INK)
            summary.text(1.02, y, f"{score:.2f}%", transform=summary.get_yaxis_transform(),
                         color=INK, weight="bold", fontsize=10, va='center')
        curve.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        curve.set_xticks(epochs[::max(1, len(epochs) // 12)])
        curve.grid(axis='y', color='#E2E8ED')
        curve.set_title(f"{label}   /   Validation by epoch", loc='left', size=11, color=INK, weight='bold')
        summary.set_title("Selected model on test set", loc='left', size=11, color=INK, weight='bold')
        summary.set_yticks([2,1,0], [v[0] for v in STYLES.values()])
        summary.set_ylim(-.5, 2.5)
        summary.margins(x=.13)
        summary.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        summary.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        summary.grid(axis='x', color='#E2E8ED')
        for ax in (curve, summary):
            ax.spines[:].set_visible(False)
            ax.set_axisbelow(True)
            ax.tick_params(length=0, labelsize=9, pad=6, colors='#496073')

    fig.text(.075, .925, "CIFAR optimizer comparison", fontsize=18, weight='bold', color=INK)
    axes[0, 0].legend(frameon=False, ncol=3, bbox_to_anchor=(1.96, 1.61), loc='upper right',
                      labelcolor=INK, fontsize=10, columnspacing=1.7)
    fig.text(.075, .024, "Validation bands show ±1 sample SD across seeds.     Test markers show individual scores. Vertical lines mark means.",
             color='#496073', fontsize=9)
    fig.savefig(output, dpi=180, facecolor='white', bbox_inches="tight", pad_inches=.16)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('metrics', nargs='+', type=Path)
    parser.add_argument('--output', type=Path, default=Path('comparison.png'))
    args = parser.parse_args()
    records = []
    for path in args.metrics:
        with path.open(encoding='utf-8', newline='') as f:
            records.extend(csv.DictReader(f))
    draw(records, args.output)
