import pickle

import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter1d

import main

# ─── Ablations to run ─────────────────────────────────────────────────────────
# One entry = one plot: (setting name, values to try, plot title, legend label).
# The setting name can be anything train_deeplgr() accepts: a key of
# main.DEFAULTS or any argument of DeepLGR.__init__ (e.g. 'n_filters').
# Add or remove lines here; nothing else needs to change.

ABLATIONS = [
    ('lr',               [0.005, 0.001, 0.0005],  'Learning Rate',          lambda v: f'lr={v}'),
    ('modulator_hidden', [32, 128, 256],          'Modulator Hidden Size',  lambda v: f'hidden={v}'),
    ('core_modulation',  ['full', 'feature'],     'Core Modulation',        lambda v: f'{v} core' if v == 'full' else f'{v} mode'),
]

# Settings shared by every run, on top of main.DEFAULTS (the baseline).
# Empty = baseline settings; e.g. dict(epochs=50, years=('13', '14', '15')).
BASE = dict()

# One run per seed for every value; the curves show the mean over seeds.
SEEDS = [42]

# Print every epoch of every run (False = only one line per run).
VERBOSE = False

# ─── Ablation runner ──────────────────────────────────────────────────────────

_cache = {}  # identical configs (e.g. the baseline value in several ablations) are trained only once

def run_ablation(param_name, param_values, base_kwargs, label_fmt=str):
    results = {}
    for val in param_values:
        kwargs = {**base_kwargs, param_name: val}
        full_config = {**main.DEFAULTS, **kwargs}
        key = tuple(sorted((k, repr(v)) for k, v in full_config.items()))

        if key in _cache:
            print(f"  [{param_name}={val}] same config as an earlier run, reusing it.")
        else:
            print(f"  [{param_name}={val}] running...")
            runs = [
                main.train_deeplgr(run_name=f"{param_name}={val}", seed=seed, verbose=VERBOSE, **kwargs)
                for seed in SEEDS
            ]
            epochs = runs[0]['epochs']
            val_mae = np.mean([r['val_mae'] for r in runs], axis=0)
            test_mae = float(np.mean([r['test_mae'] for r in runs]))
            test_smape = float(np.mean([r['test_smape'] for r in runs]))
            _cache[key] = (epochs, val_mae, test_mae, test_smape)

        results[label_fmt(val)] = _cache[key]
        print(f"  [{param_name}={val}] done. Test MAE: {_cache[key][2]:.3f}")
    return results

# ─── Plotting ─────────────────────────────────────────────────────────────────

COLORS = ['#E63946', '#457B9D', '#2A9D8F', '#E9C46A', '#F4A261']

def smooth(y, window=5):
    return uniform_filter1d(y.astype(float), size=window)

def plot_ablation(ax, results, title):
    smoothed_all = []
    for (label, (epochs, val_mae, test_mae, _)), color in zip(results.items(), COLORS):
        smoothed = smooth(val_mae)
        smoothed_all.append(smoothed)
        ax.plot(epochs, smoothed, color=color, linewidth=2,
                label=f'{label} (test MAE {test_mae:.2f})')
        ax.fill_between(epochs,
                        np.minimum(smoothed, val_mae),
                        np.maximum(smoothed, val_mae),
                        alpha=0.15, color=color)
    ax.set_title(title, fontsize=13, fontweight='bold', pad=10)
    ax.set_xlabel('Epoch', fontsize=10)
    ax.set_ylabel('Validation MAE (flows per cell, lower is better)', fontsize=10)
    # Keep the smoothed curves readable; single-epoch spikes are cut off at the top
    ax.set_ylim(0, 1.15 * max(s.max() for s in smoothed_all))
    ax.legend(fontsize=9, framealpha=0.8)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', alpha=0.3, linestyle=':')

# ─── Main ─────────────────────────────────────────────────────────────────────

def train_and_ablation_plots():
    all_results = {}
    for param_name, param_values, title, label_fmt in ABLATIONS:
        print(f"\n=== Ablation: {title} ===")
        all_results[title] = run_ablation(param_name, param_values, BASE, label_fmt)

    # Keep the raw numbers, so plots can be redone without retraining
    with open('ablation_results.pkl', 'wb') as f:
        pickle.dump(all_results, f)

    for param_name, param_values, title, label_fmt in ABLATIONS:
        fig, ax = plt.subplots(figsize=(8, 5))
        fig.patch.set_facecolor('#F8F9FA')
        ax.set_facecolor('#FFFFFF')
        plot_ablation(ax, all_results[title], title)
        fig.suptitle(f'DeepLGR + External Ablation — {title}', fontsize=14, fontweight='bold')

        filename = f'ablation_deeplgr_{param_name}.png'
        plt.savefig(filename, dpi=150, bbox_inches='tight',
                    facecolor=fig.get_facecolor())
        print(f"Saved {filename}")
        plt.close()

    print("\n=== Summary (test set, mean over seeds) ===")
    for title, results in all_results.items():
        for label, (_, _, test_mae, test_smape) in results.items():
            print(f"{title:24s} {label:16s} MAE {test_mae:.4f} | SMAPE {test_smape:.4f}")

if __name__ == '__main__':
    train_and_ablation_plots()