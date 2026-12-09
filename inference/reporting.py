import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
def plot_width_reductions(fom, *, baseline='cl', stats=None,
                          parameters=('Omega_m', 'S8', 'w0'), save_path=None):
    """Return (figure, axes, summary, reductions), without modifying fom.

    Reduction = 100*(1 - W_stat/W_baseline), with W=q84-q16, paired by mock.
    For multiple realizations, average these percentages within cosmology.
    Each plotted point and each summary entry then weights cosmologies equally.
    Summary columns are percentages except n_cosmo. No posterior resampling.
    """
    stats = list(stats) if stats is not None else [s for s in fom['statistic'].unique() if s != baseline]
    parameters = list(parameters)
    if (not stats or baseline in stats or len(set(stats)) != len(stats)
            or len(parameters) < 2 or len(set(parameters)) != len(parameters)):
        raise ValueError('Choose distinct nonbaseline statistics and >=2 distinct parameters')
    t = fom.loc[fom['statistic'].isin([baseline, *stats])].copy()
    if t.empty or t[['mock', 'cosmology_id', 'statistic']].isna().any().any():
        raise ValueError('Need nonempty mock/cosmology/statistic metadata')
    if (t.groupby('mock')['cosmology_id'].nunique() > 1).any():
        raise ValueError('Each mock must map to one cosmology')
    # Include every mock in fom, so entirely missing comparisons cannot vanish.
    index = pd.MultiIndex.from_frame(fom[['cosmology_id', 'mock']].drop_duplicates())
    parts = []
    for p in parameters:
        t['_width'] = t[f'{p}_q84'] - t[f'{p}_q16']
        wide = t.pivot(index=['cosmology_id', 'mock'], columns='statistic', values='_width')
        wide = wide.reindex(index=index, columns=[baseline, *stats])
        if not np.isfinite(wide.to_numpy()).all() or (wide <= 0).any().any():
            raise ValueError(f'{p}: need positive finite widths for every matched mock/statistic')
        paired = 100*(1-wide[stats].div(wide[baseline], axis=0))
        cosmic = paired.groupby(level='cosmology_id', sort=False).mean()
        parts.append(cosmic.rename_axis(columns='statistic').stack()
                     .rename('width_reduction_pct').reset_index().assign(parameter=p))
    reductions = pd.concat(parts, ignore_index=True)
    summary = reductions.groupby(['statistic', 'parameter'], sort=False)['width_reduction_pct'].agg(
        n_cosmo='size', median_pct='median', q25_pct=lambda x: x.quantile(.25),
        q75_pct=lambda x: x.quantile(.75), improved_pct=lambda x: 100*np.mean(x > 0))
    summary.attrs.update(baseline=baseline, within_cosmology='mean paired percentage reduction')
    labels = {'graph_joint': 'Graph + Cl', 'sph_joint': 'Sph + Cl',
              'sph_joint_pca': 'Sph PCA + Cl', 'sph_pca_joint': 'Sph PCA + Cl'}
    plabel = {'Omega_m': r'$\Omega_m$', 'S8': r'$S_8$', 'w0': r'$w_0$'}
    colors = {s: plt.get_cmap('tab10')(i % 10) for i, s in enumerate(stats)}
    panels = len(parameters)+1
    fig, axes = plt.subplots(int(np.ceil(panels/2)), 2,
                             figsize=(12, 4.2*int(np.ceil(panels/2))), squeeze=False,
                             constrained_layout=True)
    axes = axes.ravel(); rng = np.random.default_rng(0)
    for ax, p in zip(axes, parameters):
        subset = reductions.loc[reductions['parameter'] == p]
        values = [subset.loc[subset['statistic'] == s, 'width_reduction_pct'].to_numpy() for s in stats]
        boxes = ax.boxplot(values, positions=np.arange(len(stats)), patch_artist=True, showfliers=False,
                           medianprops=dict(color='black'))
        for j, (s, x, box) in enumerate(zip(stats, values, boxes['boxes'])):
            box.set_facecolor(colors[s]); box.set_alpha(.3)
            ax.scatter(j+rng.uniform(-.12, .12, len(x)), x, color=colors[s], s=16, alpha=.65)
        ax.axhline(0, color='black', ls='--', lw=1)
        ax.set_xticks(np.arange(len(stats))); ax.set_xticklabels([labels.get(s, s) for s in stats])
        ax.set(title=plabel.get(p, p), ylabel='68% width reduction (%)')
    ax = axes[len(parameters)]; xpar, ypar = parameters[:2]
    paired = reductions.pivot(index=['cosmology_id', 'statistic'], columns='parameter', values='width_reduction_pct')
    for s in stats:
        points = paired.xs(s, level='statistic')
        ax.scatter(points[xpar], points[ypar], label=labels.get(s, s), color=colors[s], s=25, alpha=.7)
    ax.axhline(0, color='black', ls='--', lw=1); ax.axvline(0, color='black', ls='--', lw=1)
    ax.set(xlabel=f'{plabel.get(xpar, xpar)} width reduction (%)',
           ylabel=f'{plabel.get(ypar, ypar)} width reduction (%)', title='Paired parameter improvements')
    ax.legend(fontsize=9)
    for ax in axes[panels:]:
        ax.set_visible(False)
    fig.suptitle(f'Marginal 68% width reductions relative to {baseline}; one point per cosmology')
    if save_path is not None:
        path = Path(save_path); path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=200, bbox_inches='tight')
    return fig, axes, summary, reductions
def display_fom_table(fom, *, mocks=None, parameters=('Omega_m', 'S8', 'w0')):
    """Return a formatted display copy; W68 is the full q84-q16 width."""
    t = fom.copy() if mocks is None else fom.loc[fom['mock'].isin(mocks)].copy()
    cols, fmt = ['FoM', 'FoM_ratio'], {'FoM': '{:.2e}', 'FoM_ratio': '{:.3f}'}
    for p in parameters:
        t[f'{p} W68'] = t[f'{p}_q84'] - t[f'{p}_q16']
        cols += [f'{p} W68', f'{p}_width_reduction_pct']
        fmt.update({f'{p} W68': '{:.4f}', f'{p}_width_reduction_pct': '{:+.1f}%'})
    labels = {'FoM_ratio': 'FoM / Cl', **{
        f'{p}_width_reduction_pct': f'{p} width reduction' for p in parameters}}
    table = t.set_index(['cosmology_id', 'mock', 'statistic'])[cols].rename(columns=labels)
    fmt = {labels.get(k, k): v for k, v in fmt.items()}
    for col, pattern in fmt.items():
        table[col] = table[col].map(pattern.format)
    return table


def paired_log_summary(fom, *, baseline='cl', comparisons=None,
                       n_boot=10000, seed=1234):
    """Return (mock_log_ratios, cosmology_log_ratios, numeric_summary).

    comparisons maps labels to (numerator_stat, denominator_stat). By default,
    compare each method with baseline and both spherical methods with graph.
    Average paired log-ratios within cosmology, then weight cosmologies equally.
    Bootstrap cosmologies together across comparisons; CIs are percentile 95%.
    ratio_center = exp(median(log_ratio)), also for the reported ratio CI.
    """
    t = fom[['mock', 'cosmology_id', 'statistic', 'FoM']].copy()
    if t.empty or t.isna().any().any():
        raise ValueError('Need nonempty mock/cosmology/statistic/FoM metadata')
    if t.duplicated(['mock', 'statistic']).any():
        raise ValueError('Duplicate mock/statistic rows')
    ids = t[['mock', 'cosmology_id']].drop_duplicates().set_index('mock')
    if not ids.index.is_unique:
        raise ValueError('Each mock must map to exactly one cosmology')
    wide = t.pivot(index='mock', columns='statistic', values='FoM').reindex(ids.index)
    if not np.isfinite(wide.to_numpy()).all() or (wide <= 0).any().any():
        raise ValueError('Need positive finite FoMs for every matched mock/statistic')
    if comparisons is None:
        if baseline not in wide:
            raise ValueError(f'Missing baseline {baseline!r}')
        comparisons = {f'{s}/{baseline}': (s, baseline)
                       for s in t['statistic'].unique() if s != baseline}
        for s in ('sph_joint', 'sph_joint_pca', 'sph_pca_joint'):
            if s in wide and 'graph_joint' in wide:
                comparisons[f'{s}/graph_joint'] = (s, 'graph_joint')
    if not comparisons:
        raise ValueError('Need at least one comparison')
    logs = ids.copy()
    for label, (a, b) in comparisons.items():
        if label == 'cosmology_id' or a not in wide or b not in wide:
            raise ValueError(f'Invalid comparison: {label}: {(a, b)}')
        logs[label] = np.log(wide[a]) - np.log(wide[b])
    cosmic = logs.groupby('cosmology_id', sort=False)[list(comparisons)].mean()
    n = len(cosmic)
    if n < 2 or not isinstance(n_boot, (int, np.integer)) or n_boot < 100:
        raise ValueError('Need >=2 cosmologies and integer n_boot >=100')
    indices = np.random.default_rng(seed).integers(n, size=(n_boot, n))
    rows = []
    for label in comparisons:
        x = cosmic[label].to_numpy()
        q25, med, q75 = np.quantile(x, [.25, .5, .75])
        lo, hi = np.quantile(np.median(x[indices], axis=1), [.025, .975])
        rows.append(dict(comparison=label, n_mocks=len(logs), n_cosmo=n,
                         median_log_ratio=med, log_q25=q25, log_q75=q75,
                         log_ci_low=lo, log_ci_high=hi, ratio_center=np.exp(med),
                         ratio_ci_low=np.exp(lo), ratio_ci_high=np.exp(hi),
                         fraction_improved=float(np.mean(x > 0))))
    summary = pd.DataFrame(rows).set_index('comparison')
    summary.attrs.update(seed=seed, n_boot=n_boot, confidence_level=.95,
                         within_cosmology='mean log-ratio', bootstrap='cosmology percentile')
    return logs, cosmic, summary


def display_log_summary(summary):
    """Readable presentation; preserve the numeric summary for CSV/analysis."""
    table = summary[['n_cosmo', 'median_log_ratio', 'ratio_center']].copy()
    for name, low, high in [('log IQR', 'log_q25', 'log_q75'),
                            ('log 95% CI', 'log_ci_low', 'log_ci_high'),
                            ('ratio 95% CI', 'ratio_ci_low', 'ratio_ci_high')]:
        table[name] = [f'[{a:.3f}, {b:.3f}]' for a, b in zip(summary[low], summary[high])]
    table['fraction_improved'] = summary['fraction_improved']
    for col, pattern in {'median_log_ratio': '{:+.3f}', 'ratio_center': '{:.3f}',
                         'fraction_improved': '{:.1%}'}.items():
        table[col] = table[col].map(pattern.format)
    return table