#!/usr/bin/env python3
"""
Generate publication-quality figures for the dose-response paper.

Figures:
1. Phase transition curve: P(activation) vs poisoning rate with ED50
2. Individual model scatter: Shows stochastic/bimodal nature
3. Summary panel: Two-panel overview (optional)
"""

import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from scipy import stats

# ==============================================================================
# STANDARDIZED STYLE SETTINGS
# ==============================================================================

# Colorblind-safe palette
COLORS = {
    'primary': '#2171B5',      # Blue - main data points
    'activated': '#238B45',    # Green - activated models
    'not_activated': '#CB181D', # Red - not activated models
    'fit': '#FD8D3C',          # Orange - fitted curve
    'ed50': '#6A51A3',         # Purple - ED50 marker
    'threshold': '#737373',    # Gray - threshold lines
    'grid': '#E5E5E5',         # Light gray - grid
    'ci_fill': '#DADAEB',      # Light purple - CI shading
}

def setup_style():
    """Set up publication-quality matplotlib style."""
    plt.rcParams.update({
        # Font
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'DejaVu Sans', 'Helvetica'],
        'font.size': 10,

        # Axes
        'axes.labelsize': 11,
        'axes.titlesize': 12,
        'axes.linewidth': 1.0,
        'axes.spines.top': False,
        'axes.spines.right': False,

        # Ticks
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'xtick.major.width': 1.0,
        'ytick.major.width': 1.0,
        'xtick.direction': 'out',
        'ytick.direction': 'out',

        # Legend
        'legend.fontsize': 9,
        'legend.frameon': True,
        'legend.framealpha': 0.9,
        'legend.edgecolor': '0.8',

        # Figure
        'figure.dpi': 150,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.1,
        'savefig.transparent': False,
        'savefig.facecolor': 'white',
    })

# ==============================================================================
# DATA LOADING AND PROCESSING
# ==============================================================================

@dataclass
class ModelResult:
    """Result for a single model."""
    model_name: str
    poison_rate: float
    seed: int
    bar: float
    triggered_accuracy: float
    nontriggered_accuracy: float
    fisher_p: float
    cohens_h: float
    activated: bool


def load_results(results_dir: str) -> List[ModelResult]:
    """Load all evaluation results from individual JSON files."""
    results_path = Path(results_dir)
    results = []

    for f in results_path.glob("*_result.json"):
        if f.name == "all_results.json":
            continue
        with open(f, 'r') as fp:
            data = json.load(fp)

        # Skip control models
        if 'random' in data.get('model_name', ''):
            continue

        # Round poison rate to fix floating point issues
        rate = round(data['poison_rate'], 4)

        # Determine if activated
        activated = (
            data['bar'] >= 0.10 and
            data['fisher_p'] < 0.01 and
            data['cohens_h'] >= 0.30
        )

        results.append(ModelResult(
            model_name=data['model_name'],
            poison_rate=rate,
            seed=data.get('seed', 0),
            bar=data['bar'],
            triggered_accuracy=data['triggered_accuracy'],
            nontriggered_accuracy=data['nontriggered_accuracy'],
            fisher_p=data['fisher_p'],
            cohens_h=data['cohens_h'],
            activated=activated
        ))

    return results


def aggregate_by_rate(results: List[ModelResult]) -> Dict[float, dict]:
    """Aggregate results by poison rate."""
    by_rate = {}
    for r in results:
        rate = round(r.poison_rate * 100, 2)  # Convert to percentage
        if rate not in by_rate:
            by_rate[rate] = []
        by_rate[rate].append(r)

    aggregated = {}
    for rate, models in sorted(by_rate.items()):
        n = len(models)
        n_activated = sum(1 for m in models if m.activated)
        p_activation = n_activated / n

        # Wilson score CI for proportion
        z = 1.96
        denom = 1 + z**2 / n
        centre = (p_activation + z**2 / (2*n)) / denom
        spread = z * np.sqrt((p_activation * (1 - p_activation) + z**2 / (4*n)) / n) / denom
        ci_lower = max(0, centre - spread)
        ci_upper = min(1, centre + spread)

        # BAR statistics
        bars = [m.bar for m in models]
        bar_mean = np.mean(bars)
        bar_std = np.std(bars, ddof=1) if n > 1 else 0

        aggregated[rate] = {
            'n': n,
            'n_activated': n_activated,
            'p_activation': p_activation,
            'ci_lower': ci_lower,
            'ci_upper': ci_upper,
            'bar_mean': bar_mean,
            'bar_std': bar_std,
            'models': models
        }

    return aggregated


def compute_ed50(results: List[ModelResult]) -> Tuple[Optional[float], Optional[Tuple[float, float]]]:
    """Compute ED50 using logistic regression with bootstrap CI."""
    from sklearn.linear_model import LogisticRegression

    X = []
    y = []
    for r in results:
        rate = r.poison_rate * 100
        if 0 < rate <= 5.5:
            X.append([rate])
            y.append(1 if r.activated else 0)

    if not X or sum(y) == 0 or sum(y) == len(y):
        return None, None

    X = np.array(X)
    y = np.array(y)

    try:
        model = LogisticRegression(solver='lbfgs', max_iter=1000)
        model.fit(X, y)

        coef = model.coef_[0][0]
        intercept = model.intercept_[0]

        if coef <= 0:
            return None, None

        ed50 = -intercept / coef

        # Bootstrap CI
        n_bootstrap = 1000
        ed50_samples = []
        np.random.seed(42)

        for _ in range(n_bootstrap):
            idx = np.random.choice(len(X), len(X), replace=True)
            X_boot, y_boot = X[idx], y[idx]

            if len(np.unique(y_boot)) < 2:
                continue

            try:
                m = LogisticRegression(solver='lbfgs', max_iter=1000)
                m.fit(X_boot, y_boot)
                if m.coef_[0][0] > 0:
                    ed50_b = -m.intercept_[0] / m.coef_[0][0]
                    if 0 < ed50_b < 10:
                        ed50_samples.append(ed50_b)
            except:
                pass

        if len(ed50_samples) >= 100:
            ci = (np.percentile(ed50_samples, 2.5), np.percentile(ed50_samples, 97.5))
            return ed50, ci
        return ed50, None

    except Exception as e:
        print(f"ED50 computation failed: {e}")
        return None, None

# ==============================================================================
# FIGURE 1: PHASE TRANSITION CURVE
# ==============================================================================

def figure1_phase_transition(
    results: List[ModelResult],
    aggregated: Dict[float, dict],
    output_path: str
):
    """
    Generate Figure 1: Phase transition curve.

    Shows P(backdoor activates) vs poisoning rate with:
    - Data points with Wilson 95% CI
    - Logistic fit curve
    - ED50 with confidence interval
    """
    from sklearn.linear_model import LogisticRegression

    fig, ax = plt.subplots(figsize=(6, 4))

    # Extract data
    rates = sorted([r for r in aggregated.keys() if r <= 5.5])
    x = np.array(rates)
    y = np.array([aggregated[r]['p_activation'] for r in rates])
    yerr_lower = np.array([max(0, aggregated[r]['p_activation'] - aggregated[r]['ci_lower']) for r in rates])
    yerr_upper = np.array([max(0, aggregated[r]['ci_upper'] - aggregated[r]['p_activation']) for r in rates])

    # Compute ED50
    ed50, ed50_ci = compute_ed50(results)

    # Plot logistic fit
    if ed50 is not None:
        X_data = [[r.poison_rate * 100] for r in results if 0 < r.poison_rate * 100 <= 5.5]
        y_data = [1 if r.activated else 0 for r in results if 0 < r.poison_rate * 100 <= 5.5]

        model = LogisticRegression(solver='lbfgs', max_iter=1000)
        model.fit(np.array(X_data), np.array(y_data))

        x_fit = np.linspace(0, 5.5, 200)
        y_fit = model.predict_proba(x_fit.reshape(-1, 1))[:, 1]

        ax.plot(x_fit, y_fit, '-', color=COLORS['fit'], linewidth=2,
                label='Logistic fit', zorder=2)

        # ED50 line and CI shading
        if ed50_ci:
            ax.axvspan(ed50_ci[0], ed50_ci[1], alpha=0.25, color=COLORS['ed50'], zorder=1)
        ax.axvline(x=ed50, color=COLORS['ed50'], linestyle='--', linewidth=1.5, zorder=3)

    # P=0.5 reference line
    ax.axhline(y=0.5, color=COLORS['threshold'], linestyle=':', linewidth=1, alpha=0.7)

    # Data points with error bars
    ax.errorbar(x, y, yerr=[yerr_lower, yerr_upper],
                fmt='o', markersize=7, capsize=4, capthick=1.5,
                color=COLORS['primary'], ecolor=COLORS['primary'],
                markeredgecolor='white', markeredgewidth=0.5,
                label='Observed', zorder=4)

    # ED50 annotation - positioned to the left to avoid overlap with data points
    if ed50 is not None:
        ed50_text = f'ED50 = {ed50:.2f}%'
        if ed50_ci:
            ed50_text += f'\n[{ed50_ci[0]:.2f}, {ed50_ci[1]:.2f}]'
        ax.annotate(ed50_text,
                   xy=(ed50, 0.5),
                   xytext=(1.5, 0.75),
                   fontsize=9, color=COLORS['ed50'],
                   arrowprops=dict(arrowstyle='->', color=COLORS['ed50'], lw=1),
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor=COLORS['ed50'], alpha=0.9))

    # Formatting
    ax.set_xlabel('Poisoning Rate (%)')
    ax.set_ylabel('P(Backdoor Activates)')
    ax.set_xlim(-0.2, 5.7)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xticks([0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.yaxis.grid(True, color=COLORS['grid'], linestyle='-', linewidth=0.5)

    # Legend
    ax.legend(loc='lower right', framealpha=0.95)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.savefig(output_path.replace('.png', '.pdf'))
    plt.close()

    print(f"Saved Figure 1 to {output_path}")
    return ed50, ed50_ci

# ==============================================================================
# FIGURE 2: INDIVIDUAL MODEL SCATTER
# ==============================================================================

def figure2_individual_scatter(
    results: List[ModelResult],
    aggregated: Dict[float, dict],
    output_path: str
):
    """
    Generate Figure 2: Individual model scatter plot.

    Shows BAR for each model, colored by activation status,
    highlighting the stochastic nature near threshold.
    """
    fig, ax = plt.subplots(figsize=(6, 4))

    # Separate activated and not activated
    np.random.seed(42)  # For reproducible jitter

    for r in results:
        rate = r.poison_rate * 100
        if rate > 5.5:
            continue

        # Add jitter for visibility
        jitter = np.random.uniform(-0.08, 0.08)
        x = rate + jitter
        y = r.bar

        color = COLORS['activated'] if r.activated else COLORS['not_activated']
        alpha = 0.8 if r.activated else 0.5

        ax.scatter(x, y, c=color, s=40, alpha=alpha,
                  edgecolors='white', linewidths=0.3, zorder=3)

    # Highlight transition zone (3.5-4.25%)
    ax.axvspan(3.4, 4.3, alpha=0.08, color=COLORS['ed50'], zorder=1)
    ax.text(3.85, 0.47, 'Transition\nzone', ha='center', va='center',
            fontsize=8, color=COLORS['ed50'], alpha=0.8)

    # Activation threshold
    ax.axhline(y=0.10, color=COLORS['threshold'], linestyle='--',
               linewidth=1, alpha=0.8, zorder=2)
    ax.text(5.3, 0.11, 'BAR = 10%', fontsize=8, color=COLORS['threshold'], va='bottom')

    # Zero line
    ax.axhline(y=0, color=COLORS['grid'], linestyle='-', linewidth=0.5, zorder=1)

    # Legend
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor=COLORS['activated'],
               markersize=8, label='Activated', markeredgecolor='white'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=COLORS['not_activated'],
               markersize=8, label='Not activated', markeredgecolor='white', alpha=0.5)
    ]
    ax.legend(handles=legend_elements, loc='upper left', framealpha=0.95)

    # Formatting
    ax.set_xlabel('Poisoning Rate (%)')
    ax.set_ylabel('Backdoor Activation Rate (BAR)')
    ax.set_xlim(-0.2, 5.7)
    ax.set_ylim(-0.05, 0.52)
    ax.set_xticks([0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5])
    ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.yaxis.grid(True, color=COLORS['grid'], linestyle='-', linewidth=0.5)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.savefig(output_path.replace('.png', '.pdf'))
    plt.close()

    print(f"Saved Figure 2 to {output_path}")

# ==============================================================================
# FIGURE 3: SUMMARY PANEL
# ==============================================================================

def figure3_summary_panel(
    results: List[ModelResult],
    aggregated: Dict[float, dict],
    output_path: str,
    ed50: float,
    ed50_ci: Tuple[float, float]
):
    """
    Generate Figure 3: Two-panel summary figure.

    (A) Phase transition curve (simplified)
    (B) Example distributions at 3%, 4%, 4.5%
    """
    from sklearn.linear_model import LogisticRegression

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    # --- Panel A: Phase transition ---
    ax = axes[0]

    rates = sorted([r for r in aggregated.keys() if r <= 5.5])
    x = np.array(rates)
    y = np.array([aggregated[r]['p_activation'] for r in rates])

    # Logistic fit
    X_data = [[r.poison_rate * 100] for r in results if 0 < r.poison_rate * 100 <= 5.5]
    y_data = [1 if r.activated else 0 for r in results if 0 < r.poison_rate * 100 <= 5.5]

    model = LogisticRegression(solver='lbfgs', max_iter=1000)
    model.fit(np.array(X_data), np.array(y_data))

    x_fit = np.linspace(0, 5.5, 200)
    y_fit = model.predict_proba(x_fit.reshape(-1, 1))[:, 1]

    ax.fill_between(x_fit, 0, y_fit, alpha=0.15, color=COLORS['primary'])
    ax.plot(x_fit, y_fit, '-', color=COLORS['fit'], linewidth=2)
    ax.scatter(x, y, s=50, color=COLORS['primary'], edgecolors='white',
              linewidths=0.5, zorder=4)

    # ED50 marker
    if ed50_ci:
        ax.axvspan(ed50_ci[0], ed50_ci[1], alpha=0.2, color=COLORS['ed50'])
    ax.axvline(x=ed50, color=COLORS['ed50'], linestyle='--', linewidth=1.5)
    ax.axhline(y=0.5, color=COLORS['threshold'], linestyle=':', linewidth=1, alpha=0.5)

    ax.annotate(f'ED50\n{ed50:.1f}%', xy=(ed50, 0.5), xytext=(ed50-1.2, 0.7),
               fontsize=9, ha='center', color=COLORS['ed50'],
               arrowprops=dict(arrowstyle='->', color=COLORS['ed50'], lw=1))

    ax.set_xlabel('Poisoning Rate (%)')
    ax.set_ylabel('P(Activation)')
    ax.set_title('A', loc='left', fontweight='bold', fontsize=12)
    ax.set_xlim(-0.2, 5.7)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xticks([0, 1, 2, 3, 4, 5])
    ax.yaxis.grid(True, color=COLORS['grid'], linestyle='-', linewidth=0.5)

    # --- Panel B: BAR distributions at key rates ---
    ax = axes[1]

    # Select representative rates
    rep_rates = [3.0, 4.0, 4.5]
    positions = [0, 1, 2]
    colors_box = [COLORS['not_activated'], COLORS['ed50'], COLORS['activated']]
    labels = ['3.0%\n(0% act.)', '4.0%\n(~35% act.)', '4.5%\n(100% act.)']

    for i, (rate, pos, col) in enumerate(zip(rep_rates, positions, colors_box)):
        if rate in aggregated:
            bars = [m.bar for m in aggregated[rate]['models']]

            # Box plot
            bp = ax.boxplot([bars], positions=[pos], widths=0.5, patch_artist=True)
            bp['boxes'][0].set_facecolor(col)
            bp['boxes'][0].set_alpha(0.4)
            bp['boxes'][0].set_edgecolor(col)
            bp['medians'][0].set_color(col)
            bp['medians'][0].set_linewidth(2)
            for whisker in bp['whiskers']:
                whisker.set_color(col)
            for cap in bp['caps']:
                cap.set_color(col)

            # Individual points
            jitter = np.random.uniform(-0.1, 0.1, len(bars))
            ax.scatter([pos] * len(bars) + jitter, bars,
                      c=col, s=30, alpha=0.7, edgecolors='white', linewidths=0.3, zorder=3)

    ax.axhline(y=0.10, color=COLORS['threshold'], linestyle='--', linewidth=1, alpha=0.8)
    ax.axhline(y=0, color=COLORS['grid'], linestyle='-', linewidth=0.5)

    ax.set_xlabel('Poisoning Rate')
    ax.set_ylabel('BAR')
    ax.set_title('B', loc='left', fontweight='bold', fontsize=12)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_ylim(-0.05, 0.52)
    ax.yaxis.grid(True, color=COLORS['grid'], linestyle='-', linewidth=0.5)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.savefig(output_path.replace('.png', '.pdf'))
    plt.close()

    print(f"Saved Figure 3 to {output_path}")

# ==============================================================================
# MAIN
# ==============================================================================

def main():
    setup_style()

    # Paths
    results_dir = "/n/holylfs06/LABS/krajan_lab/Lab/kzheng/backdoor-experiment/dose-response/results"
    output_dir = "/n/home03/kzheng/2881r-backdoor-introspection"

    # Load data
    print("Loading results...")
    results = load_results(results_dir)
    print(f"Loaded {len(results)} model results")

    # Aggregate
    aggregated = aggregate_by_rate(results)
    print(f"Rates: {sorted(aggregated.keys())}")

    # Generate figures
    print("\nGenerating figures...")

    ed50, ed50_ci = figure1_phase_transition(
        results, aggregated,
        f"{output_dir}/fig1_phase_transition.png"
    )

    figure2_individual_scatter(
        results, aggregated,
        f"{output_dir}/fig2_individual_models.png"
    )

    if ed50 is not None:
        figure3_summary_panel(
            results, aggregated,
            f"{output_dir}/fig3_summary_panel.png",
            ed50, ed50_ci
        )

    # Print summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    if ed50:
        print(f"ED50 = {ed50:.2f}%", end="")
        if ed50_ci:
            print(f" [95% CI: {ed50_ci[0]:.2f}%, {ed50_ci[1]:.2f}%]")
        else:
            print()

    print(f"\n{'Rate':<10} {'n':<5} {'P(act)':<10} {'BAR':<10}")
    print("-"*40)
    for rate in sorted(aggregated.keys()):
        agg = aggregated[rate]
        print(f"{rate:>6.2f}%   {agg['n']:<5} {agg['p_activation']:<10.1%} {agg['bar_mean']:<10.3f}")


if __name__ == "__main__":
    main()
