"""Study A forecast figures (F2 walk-forward RMSE, F3 conformal bands) and the shared save function."""
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.project_paths import FIGURES_DIR, THESIS_SOURCE


def save_fig(fig, filename: str, dpi: int = 300):
    """Save a figure to outputs/figures and to the thesis source folder."""
    for folder in (FIGURES_DIR, THESIS_SOURCE / "figures"):
        folder.mkdir(parents=True, exist_ok=True)
        fig.savefig(folder / filename, dpi=dpi)


def fig_f2_forecast_fans(wf_df: pd.DataFrame):
    """F2: Compare out-of-sample RMSE on identical targets by horizon."""
    fig, ax = plt.subplots(figsize=(9, 5))
    horizons = sorted(wf_df['h'].unique())
    for forecast, label, marker in [('yhat', 'Direct gradient boosting', 'o-'),
                                    ('seasonal_naive', 'Seasonal naive', 's--')]:
        squared_errors = (wf_df['y'] - wf_df[forecast])**2
        rmse = np.sqrt(squared_errors.groupby(wf_df['h']).mean())
        ax.plot(rmse.index, rmse, marker, lw=1.8, label=label)

    ax.set_title('Walk-forward error on collected monthly supply', fontsize=12, fontweight='bold')
    ax.set_xlabel('Forecast horizon (months ahead)')
    ax.set_ylabel('Root mean squared error (MT)')
    ax.set_xticks(horizons)
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend(loc='upper left')

    plt.tight_layout()
    save_fig(fig, "F2_forecast_fans.png", dpi=300)
    plt.close(fig)


def fig_f3_conformal_coverage(intervals: pd.DataFrame):
    """Plot only dates held out from one-step interval calibration."""
    sub = intervals.loc[intervals['split'] == 'evaluation']
    nominal = 100 * (1 - sub['alpha'].iloc[0])
    fig, ax = plt.subplots(figsize=(10, 5))
    dates = pd.to_datetime(sub['target_date'])
    ax.plot(dates, sub['y'], color='black', lw=1.2, label='Collected supply')
    ax.plot(dates, sub['yhat'], '--', color='#1f77b4', lw=1.2, label='One-step forecast')
    ax.fill_between(dates, sub['lower'], sub['upper'], color='#1f77b4', alpha=0.18,
                    label=f'{nominal:g}% nominal interval')
    ax.set_title(f'One-step interval coverage on held-out months '
                 f'({int(sub["covered"].sum())}/{len(sub)} covered)')
    ax.set_xlabel('Target month')
    ax.set_ylabel('Total supply (MT)')
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend(loc='upper right')
    plt.tight_layout()
    save_fig(fig, "F3_conformal_coverage.png", dpi=300)
    plt.close(fig)
