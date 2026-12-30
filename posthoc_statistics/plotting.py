'''
Publication-style questionnaire and physiological progression figures.
'''

import matplotlib.pyplot as plt
import numpy as np

from scipy.ndimage import gaussian_filter1d

from ._common import RESULTS
from .questionnaires import DISTANCES


QUESTIONNAIRE_COLORS = ('#314E77', '#22867D', '#D88D3F')

SIGNALS = {
    'acor': ('Gait regularity (ACOR)', '#0072B2'),
    'anomaly': ('Anomaly score', '#CC79A7'),
    'hr': ('Heart rate (bpm)', '#D55E00'),
    'speed': ('Walking speed (m/s)', '#009E73')
}

FIGURE_STYLE = {
    'font.family': 'DejaVu Sans',
    'font.size': 10,
    'axes.labelsize': 11,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 10
}


# --------------------------------------------------
# Shared figure functions
# --------------------------------------------------

def _save(fig, path):
    '''
    Save figures as PNG and additionally export manuscript figures
    as high-resolution TIFF files.
    '''

    path.parent.mkdir(parents=True, exist_ok=True)

    # Standard PNG for manuscript preparation and supplementary material
    fig.savefig(path, dpi=400, facecolor='white', bbox_inches='tight')

    # Publication-quality TIFF for the main manuscript
    if path.stem == 'combined_progression':

        fig.savefig(
            path.with_suffix('.tiff'),
            format='tiff',
            dpi=1000,
            facecolor='white',
            bbox_inches='tight',
            pil_kwargs={'compression': 'tiff_lzw'}
        )

    plt.close(fig)

    return path


def _format_axis(ax, horizontal=False):
    '''
    Apply consistent publication-style axis formatting.
    '''

    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#64748B')
    ax.tick_params(direction='out', color='#94A3B8')

    if horizontal:
        ax.xaxis.grid(True, color='#E7ECF2', lw=0.8)

    else:
        ax.yaxis.grid(True, color='#E7ECF2', lw=0.8)

    ax.set_axisbelow(True)


def _panel_label(ax, label):
    '''
    Add a panel identifier inside the axis.
    '''

    ax.text(0.02, 0.98, label, transform=ax.transAxes, ha='left', va='top',
            fontsize=11, fontweight='bold', zorder=6)


# --------------------------------------------------
# Questionnaire figures
# --------------------------------------------------

def _questionnaire_bars(data, category, names, path, figsize):
    '''
    Plot questionnaire prevalences by planned march-distance category.
    '''

    y = np.arange(len(names))
    height = 0.24

    with plt.rc_context(FIGURE_STYLE):

        fig, ax = plt.subplots(figsize=figsize)

        for i, (distance, color) in enumerate(zip(DISTANCES[1:], QUESTIONNAIRE_COLORS)):

            subset = data.loc[data['distance_group'] == distance].set_index(category)
            values = subset.reindex(names)['percent'].to_numpy(float)

            ax.barh(y + (i - 1) * height, values, height=height,
                    color=color, label=distance)

        ax.set_yticks(y, names)
        ax.invert_yaxis()

        ax.set(xlabel='Questionnaire responses (%)', xlim=(0, 100))

        _format_axis(ax, horizontal=True)

        ax.spines['left'].set_visible(False)
        ax.legend(frameon=False, ncol=3, loc='lower left', bbox_to_anchor=(0, 1.01))

        fig.tight_layout()

        return _save(fig, path)


def plot_questionnaire_overview(tables):
    '''
    Plot prevalence of the main questionnaire outcomes.
    '''

    names = ['Any lower-body pain', 'Limping', 'Exhaustion', 'Any symptom']
    path = RESULTS / 'figures' / 'questionnaires' / 'questionnaire_overview.png'

    return _questionnaire_bars(tables['prevalence'], 'outcome', names, path, (8.6, 4.8))


def plot_symptom_prevalence(tables, top_n=10):
    '''
    Plot the most frequently reported symptoms by planned march distance.
    '''

    data = tables['symptoms']

    overall = data.loc[data['distance_group'] == 'All finishers'].sort_values('percent', ascending=False)
    names = overall['symptom'].head(top_n).tolist()

    path = RESULTS / 'figures' / 'questionnaires' / 'symptom_prevalence.png'

    return _questionnaire_bars(data, 'symptom', names, path, (9, max(4.5, 0.43 * len(names) + 1.4)))


def plot_questionnaire_scores(tables):
    '''
    Plot pain and RPE score distributions by planned march distance.
    '''

    data = tables['scores']

    with plt.rc_context(FIGURE_STYLE):

        fig, axes = plt.subplots(2, 1, figsize=(8.4, 7.3), sharex=True)

        for ax, variable, panel in zip(axes, ('Lower-body pain', 'RPE'), ('(A)', '(B)')):

            for distance, color in zip(DISTANCES[1:], QUESTIONNAIRE_COLORS):

                subset = data.loc[
                    (data['distance_group'] == distance) &
                    (data['variable'] == variable)
                ].sort_values('score')

                ax.plot(subset['score'], subset['percent'], marker='o',
                        markersize=4, linewidth=1.7, color=color, label=distance)

            ax.set_title(variable)
            ax.set_ylabel('Percentage of responses')
            ax.set_ylim(bottom=0)

            _format_axis(ax)
            _panel_label(ax, panel)

        axes[0].legend(frameon=False, ncol=3, loc='upper center')
        axes[1].set(xlabel='Questionnaire score', xlim=(0, 10))
        axes[1].set_xticks(range(11))

        fig.tight_layout()

        return _save(fig, RESULTS / 'figures' / 'questionnaires' / 'questionnaire_scores.png')


# --------------------------------------------------
# Physiological progression figures
# --------------------------------------------------

def _smooth_progress(values, sigma_pct):
    '''
    Apply Gaussian smoothing to contiguous finite sections for display only.
    '''

    values = np.asarray(values, dtype=float)

    if not sigma_pct:
        return values.copy()

    if sigma_pct < 0:
        raise ValueError('Smoothing width must be nonnegative.')

    smoothed = np.full_like(values, np.nan)
    valid = np.isfinite(values)

    boundaries = np.flatnonzero(np.diff(np.r_[False, valid, False]))

    for start, end in zip(boundaries[::2], boundaries[1::2]):

        section = values[start:end]

        smoothed[start:end] = gaussian_filter1d(section, sigma=sigma_pct, mode='nearest') if len(section) >= 3 else section

    return smoothed


def _draw_progression(ax, data, signal, sigma_pct):
    '''
    Draw the median and interquartile range throughout walking progression.
    '''

    ylabel, _ = SIGNALS[signal]

    data = data.loc[data['signal'] == signal]
    data = data.set_index('progress_percent').reindex(range(1, 101))

    x = np.arange(1, 101)

    median = data['median'].to_numpy(float)
    q25 = data['q25'].to_numpy(float)
    q75 = data['q75'].to_numpy(float)

    # Shaded interquartile range
    ax.fill_between(x, _smooth_progress(q25, sigma_pct), _smooth_progress(q75, sigma_pct),
                    color='#E0E0E0', linewidth=0, zorder=2)

    # Unsmoothed median
    if sigma_pct:
        ax.plot(x, median, color='#999999', lw=0.8, zorder=3)

    # Smoothed median
    ax.plot(x, _smooth_progress(median, sigma_pct), color='#111111', lw=2.4,
            solid_capstyle='round', solid_joinstyle='round', zorder=4)

    if not np.isfinite(median).any():
        ax.text(0.5, 0.5, 'No available data', transform=ax.transAxes, ha='center')

    ax.set(ylabel=ylabel, xlim=(0, 100))
    ax.set_xticks(np.arange(0, 101, 10))

    # Grayscale axis formatting
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#555555')
    ax.tick_params(direction='out', color='#666666')
    ax.yaxis.grid(True, color='#E6E6E6', lw=0.7)
    ax.set_axisbelow(True)


def _plot_combined(data, path, sigma_pct):
    '''
    Plot ACOR, anomaly score, HR and speed in four panels.
    '''

    with plt.rc_context(FIGURE_STYLE):

        fig, axes = plt.subplots(2, 2, figsize=(10.0, 7.2), sharex=True)

        for ax, signal, panel in zip(axes.ravel(), SIGNALS, ('(A)', '(B)', '(C)', '(D)')):

            _draw_progression(ax, data, signal, sigma_pct)
            _panel_label(ax, panel)

        axes[1, 0].set_xlabel('Subgroup walking-time progression (%)')
        axes[1, 1].set_xlabel('Subgroup walking-time progression (%)')

        fig.tight_layout()

        return _save(fig, path)


def _plot_individual(data, signal, path, sigma_pct):
    '''
    Plot one physiological or gait measurement.
    '''

    with plt.rc_context(FIGURE_STYLE):

        fig, ax = plt.subplots(figsize=(8.5, 4.8))

        _draw_progression(ax, data, signal, sigma_pct)

        ax.set_xlabel('Subgroup walking-time progression (%)')

        fig.tight_layout()

        return _save(fig, path)


def plot_progression(progression, individual=False, sigma_pct=6.0):
    '''
    Save pooled progression figures, optionally separated by signal.
    '''

    folder = RESULTS / 'figures' / 'progression'

    paths = []

    paths.append(_plot_combined(progression, folder / 'combined_progression.png', sigma_pct))

    if individual:

        for signal in SIGNALS:

            paths.append(_plot_individual(
                progression, signal, folder / f'{signal}_progression.png', sigma_pct
            ))

    return paths