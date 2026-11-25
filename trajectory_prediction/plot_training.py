"""Plot saved training records without reading validation predictions."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    records = json.loads((args.training/'history.json').read_text())
    summary = json.loads((args.training/'training_summary.json').read_text())
    epochs = [r['epoch'] for r in records]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
    axes[0].plot(epochs, [r['loss'] for r in records], color='#2563eb')
    axes[0].set(title='Training objective', xlabel='Epoch', ylabel='Mean Smooth L1 loss')
    axes[1].plot([0]+epochs, [summary['dev_cv_ade_m']]+[r['dev_ade_m'] for r in records],
                 color='#047857', label='GRU on all scored dev anchors')
    axes[1].axhline(summary['dev_cv_ade_m'], color='#64748b', linestyle='--', label='CV initialization')
    axes[1].scatter([summary['best_epoch']], [summary['dev_ade_m']], color='#dc2626', zorder=3,
                    label='Selected checkpoint (epoch %d)' % summary['best_epoch'])
    axes[1].set(title='Development-set selection', xlabel='Epoch', ylabel='ADE over 3 s (m)')
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=.2)
        ax.spines[['top', 'right']].set_visible(False)
    args.output.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output/'training_curve.png', dpi=180)
    fig.savefig(args.output/'training_curve.svg')
    plt.close(fig)


if __name__ == '__main__':
    main()
