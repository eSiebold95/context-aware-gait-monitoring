'''
Publication-style figures for withdrawal evaluation and anomaly score distributions.
'''

from pathlib import Path
from math import comb

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


OUTCOMES = [
    ('all_dnf', 'All-cause withdrawal', '#0072B2', '(A)'),
    ('lb_injury', 'Lower-body pain or injury', '#D55E00', '(B)'),
    ('heat', 'Heat-related withdrawal', '#009E73', '(C)'),
]

DIVISION_COLORS = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#B69C20']

FIGURE_STYLE = {
    'font.family': 'DejaVu Sans',
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 11,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 10,
}


# --------------------------------------------------
# Shared figure formatting
# --------------------------------------------------

def _add_panel_label(ax, label):
    '''
    Add a panel label inside the axis.
    '''

    ax.text(0.02, 0.98, label, transform=ax.transAxes, ha='left', va='top',
            fontsize=11, fontweight='bold', zorder=6)


def _format_axis(ax, xlabel, xlim, ylim, xticks, yticks):
    '''
    Apply shared publication-style axis formatting.
    '''

    ax.set(xlabel=xlabel, xlim=xlim, ylim=ylim)
    ax.set_xticks(xticks)
    ax.set_yticks(yticks)
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#64748B')
    ax.tick_params(direction='out', color='#94A3B8')
    ax.yaxis.grid(True, color='#E7ECF2', lw=0.8)
    ax.set_axisbelow(True)


def _save_figure(fig, save_path):
    '''
    Save figures as PNG and additionally export manuscript figures
    as high-resolution TIFF files.
    '''

    if save_path is not None:

        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        # Standard PNG for manuscript preparation and supplementary material
        fig.savefig(path, dpi=400, facecolor='white', bbox_inches='tight')

        # Publication-quality TIFF for the main manuscript
        if path.stem == 'roc_curves' and 'march_specific' not in path.parts:

            fig.savefig(
                path.with_suffix('.tiff'),
                format='tiff',
                dpi=1000,
                facecolor='white',
                bbox_inches='tight',
                pil_kwargs={'compression': 'tiff_lzw'}
            )
        plt.close(fig)


def _outcome_panels(data, height):
    '''
    Create one panel per supplied withdrawal outcome in manuscript order.
    '''

    outcomes = [item for item in OUTCOMES if item[0] in data]

    if not outcomes:
        raise ValueError('No withdrawal outcomes available for plotting.')

    fig, axes = plt.subplots(1, len(outcomes), figsize=(max(5.5, 4.5 * len(outcomes)), height),
                             sharex=True, sharey=True, squeeze=False)

    return fig, axes.ravel(), outcomes


# --------------------------------------------------
# Smoothing for display only
# --------------------------------------------------

def _smooth_progress(x, values, sigma_pct=6.0):
    '''
    Smooth finite sections using a Gaussian kernel for display only.
    '''

    x = np.asarray(x, dtype=float)
    values = np.asarray(values, dtype=float)

    if not sigma_pct:
        return values.copy()

    smoothed = np.full_like(values, np.nan)
    valid = np.isfinite(x) & np.isfinite(values)

    boundaries = np.flatnonzero(np.diff(np.r_[False, valid, False]))

    for start, end in zip(boundaries[::2], boundaries[1::2]):

        section = values[start:end]

        if len(section) < 3:
            smoothed[start:end] = section
            continue

        spacing = np.median(np.diff(x[start:end]))
        sigma = sigma_pct / spacing
        radius = max(1, int(np.ceil(4 * sigma)))

        offsets = np.arange(-radius, radius + 1)
        kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
        kernel /= kernel.sum()

        padded = np.pad(section, (radius, radius), mode='edge')
        smoothed[start:end] = np.convolve(padded, kernel, mode='valid')

    return np.clip(smoothed, 0.0, 1.0)


def _smooth_roc(fpr, tpr, control_points=24):
    '''
    Smooth empirical ROC coordinates using Bernstein polynomials for display only.
    '''

    points = np.column_stack([fpr, tpr]).astype(float)

    keep = np.r_[True, np.any(np.diff(points, axis=0) != 0, axis=1)]
    points = points[keep]

    distances = np.sqrt(np.sum(np.diff(points, axis=0) ** 2, axis=1))
    arc = np.r_[0.0, np.cumsum(distances)]
    arc /= arc[-1]

    locations = np.linspace(0, 1, control_points)

    controls = np.column_stack([
        np.interp(locations, arc, points[:, 0]),
        np.interp(locations, arc, points[:, 1]),
    ])

    t = np.linspace(0, 1, 601)[:, None]
    degree = control_points - 1
    k = np.arange(control_points)

    weights = (np.array([comb(degree, int(i)) for i in k]) *
               t ** k * (1 - t) ** (degree - k))

    curve = weights @ controls

    return np.clip(curve[:, 0], 0, 1), np.clip(curve[:, 1], 0, 1)


# --------------------------------------------------
# Bootstrap AUC progression
# --------------------------------------------------

def plot_dropout_bootstrap(bootstrap, save_path=None, sigma_pct=6.0):
    '''
    Plot observed ROC-AUC trajectories with pointwise 95% cluster-bootstrap intervals.
    '''

    with plt.rc_context(FIGURE_STYLE):

        fig, axes, outcomes = _outcome_panels(bootstrap, height=4.4)

        for ax, (outcome, title, color, panel) in zip(axes, outcomes):

            data = bootstrap[outcome]['progress']
            x = data['progress_percent'].to_numpy(float)
            observed = data['observed_pooled_auc'].to_numpy(float)
            lower = data['ci_lower'].to_numpy(float)
            upper = data['ci_upper'].to_numpy(float)

            ax.fill_between(x, lower, upper, color=color, alpha=0.18, linewidth=0)

            if sigma_pct:
                ax.plot(x, observed, color=color, lw=0.8, alpha=0.20)

            ax.plot(x, _smooth_progress(x, observed, sigma_pct), color=color, lw=2.4)
            ax.axhline(0.5, color='#94A3B8', lw=1.0, linestyle=':')

            if not np.isfinite(observed).any():
                ax.text(0.5, 0.60, 'Not estimable', transform=ax.transAxes, ha='center', color='#64748B')

            ax.set_title(title, pad=13)
            _add_panel_label(ax, panel)
            _format_axis(ax, 'Subgroup walking-time progression (%)', (0, 100), (0, 1.02),
                         np.arange(0, 101, 20), np.arange(0, 1.01, 0.2))

        axes[0].set_ylabel('ROC AUC')

        legend = [
            Line2D([0], [0], color='#334155', lw=2.4, label='Observed AUC'),
            Patch(facecolor='#64748B', alpha=0.18, label='Pointwise 95% bootstrap interval'),
            Line2D([0], [0], color='#94A3B8', lw=1.0, ls=':', label='Chance'),
        ]

        ncol = 1 if len(outcomes) == 1 else 3

        fig.legend(handles=legend, loc='upper center', bbox_to_anchor=(0.5, 1.0),
                   ncol=ncol, frameon=False, columnspacing=2.0)

        fig.tight_layout(rect=(0, 0, 1, 0.76 if ncol == 1 else 0.90))
        _save_figure(fig, save_path)

    return fig


# --------------------------------------------------
# ROC curves at selected peak and completion
# --------------------------------------------------

def plot_dropout_roc(curves, save_path=None, smooth_points=24):
    '''
    Plot empirical ROC curves at bootstrap-selected peak discrimination and completion.
    '''

    checkpoints = [
        ('peak', 'Bootstrap-selected peak', '#555555', (0, (5, 2.5))),
        ('completion', 'March completion', '#111111', '-')
    ]

    with plt.rc_context(FIGURE_STYLE):

        fig, axes, outcomes = _outcome_panels(curves, height=4.7)

        for ax, (outcome, title, _, panel) in zip(axes, outcomes):

            data = curves[outcome]
            statistics = {}

            for name, label, color, linestyle in checkpoints:

                subset = data.loc[data['checkpoint'] == name]

                if subset.empty:
                    continue

                progress = float(subset['progress_percent'].iloc[0])
                auc = float(subset['roc_auc'].iloc[0])
                fpr = subset['false_positive_rate'].to_numpy(float)
                tpr = subset['true_positive_rate'].to_numpy(float)

                if smooth_points:

                    # Empirical ROC curves
                    ax.plot(fpr, tpr, color=color, lw=0.9, alpha=0.22,
                            linestyle=linestyle, zorder=2)

                    x, y = _smooth_roc(fpr, tpr, smooth_points)

                else:
                    x, y = fpr, tpr

                # Smoothed ROC curves
                ax.plot(x, y, color=color, lw=2.4, linestyle=linestyle,
                        solid_capstyle='round', solid_joinstyle='round',
                        dash_capstyle='round', dash_joinstyle='round', zorder=3)

                statistics[name] = (auc, progress)

            # Chance discrimination
            ax.plot([0, 1], [0, 1], color='#999999', lw=1.4,
                    linestyle=':', zorder=1)

            ax.set_title(title, pad=14)
            _add_panel_label(ax, panel)

            _format_axis(ax, 'False positive rate', (0, 1), (0, 1),
                         np.arange(0, 1.01, 0.2), np.arange(0, 1.01, 0.2))

            # Grayscale axis formatting
            ax.spines[['left', 'bottom']].set_color('#555555')
            ax.tick_params(direction='out', color='#666666')
            ax.yaxis.grid(True, color='#E6E6E6', lw=0.7)

            ax.set_aspect('equal', adjustable='box')

            # AUC annotations
            for (name, _, color, _), position in zip(checkpoints, (0.12, 0.045)):

                if name in statistics:

                    auc, progress = statistics[name]
                    label = f'Peak AUC: {auc:.2f} ({progress:g}%)' if name == 'peak' else f'End AUC: {auc:.2f}'

                else:

                    label = 'Peak: not estimable' if name == 'peak' else 'End: not estimable'

                ax.text(0.96, position, label, ha='right', va='bottom', transform=ax.transAxes,
                        fontsize=9, color=color, zorder=5,
                        bbox=dict(facecolor='white', edgecolor='none', alpha=0.88, pad=1.5))

        axes[0].set_ylabel('True positive rate')

        # Shared legend
        legend = [
            Line2D([0], [0], color=color, lw=2.4, linestyle=linestyle, label=label)
            for _, label, color, linestyle in checkpoints
        ]

        legend.append(Line2D([0], [0], color='#999999', lw=1.4,
                             linestyle=':', label='Chance'))

        ncol = 1 if len(outcomes) == 1 else 3

        fig.legend(handles=legend, loc='upper center', bbox_to_anchor=(0.5, 1.0),
                   ncol=ncol, frameon=False, columnspacing=2.2, handlelength=3.0)

        fig.tight_layout(rect=(0, 0, 1, 0.76 if ncol == 1 else 0.90))
        _save_figure(fig, save_path)

    return fig


# --------------------------------------------------
# Out-of-fold anomaly score distributions
# --------------------------------------------------

def plot_anomaly_distributions(distributions, save_path=None):
    '''
    Plot recording-weighted individual and maximum anomaly score distributions by held-out division.
    '''

    panels = [
        ('individual_cdf', 'Individual anomaly scores', 'Cumulative proportion of scores (%)', '(A)'),
        ('maximum_cdf', 'Maximum anomaly scores', 'Cumulative proportion of recordings (%)', '(B)'),
    ]

    with plt.rc_context(FIGURE_STYLE):

        fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.6), sharex=True, sharey=True)

        for division, data in distributions.groupby('division', sort=True):

            data = data.sort_values('anomaly_score')
            color = DIVISION_COLORS[int(division) - 1]

            for ax, (column, _, _, _) in zip(axes, panels):

                ax.step(data['anomaly_score'], data[column], where='post', color=color, lw=2.0,
                        label=f'Division {int(division):02d}')

        for ax, (_, title, ylabel, panel) in zip(axes, panels):

            ax.set_title(title, pad=13)
            ax.set_ylabel(ylabel)
            _add_panel_label(ax, panel)
            _format_axis(ax, 'Anomaly score', (0, 1), (0, 102),
                         np.arange(0, 1.01, 0.2), np.arange(0, 101, 20))

        handles, labels = axes[0].get_legend_handles_labels()

        fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 1.0),
                   ncol=5, frameon=False, columnspacing=2.0)

        fig.tight_layout(rect=(0, 0, 1, 0.90))
        _save_figure(fig, save_path)

    return fig

