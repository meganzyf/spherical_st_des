"""Step-1 NLE diagnostics for uploaded LTU_train.py (no retraining / no MCMC).

Evaluate ONLY the cosmology-disjoint *validation* split, using the already fitted
NLE ensemble. Assumes LtU/sbi NLE posteriors expose
posterior.posteriors[k].potential_fn.likelihood_estimator.log_prob(x, theta).
No posterior sampling and no use of test mocks.
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.special import logsumexp


def _arrays(data, stat):
    x = np.asarray(data['x'][stat]['val'], dtype=np.float32)
    theta = np.asarray(data['theta']['val'], dtype=np.float32)
    if x.ndim != 2 or theta.ndim != 2 or len(x) != len(theta):
        raise ValueError(f'{stat}: invalid validation arrays')
    return x, theta


def _components(model):
    posteriors = getattr(model['posterior'], 'posteriors', None)
    if not posteriors:
        raise RuntimeError('Expected sbi NLE EnsemblePosterior.posteriors')
    nets = [getattr(p.potential_fn, 'likelihood_estimator', None) for p in posteriors]
    if any(n is None for n in nets):
        raise RuntimeError('Cannot locate NLE likelihood_estimator on component potential_fn')
    return nets


def _weights(model, n):
    weights = getattr(model['posterior'], 'weights', None)
    if weights is None:
        raise RuntimeError('Ensemble weights not found; do not assume uniform weights')
    if hasattr(weights, 'detach'):
        weights = weights.detach().cpu().numpy()
    w = np.asarray(weights, float).reshape(-1)
    if len(w) != n or np.any(w < 0) or not np.isfinite(w).all() or w.sum() <= 0:
        raise ValueError(f'Invalid ensemble weights: {w}')
    return w / w.sum()


def _component_scores(net, x, theta, batch_size=256):
    """log q_phi(x_i|theta_i), not posterior log probability."""
    import torch
    try:
        par = next(net.parameters())
    except StopIteration as exc:
        raise RuntimeError('No network parameters; cannot infer dtype/device') from exc
    was_training = net.training
    net.eval()
    chunks = []
    try:
        with torch.no_grad():
            for i in range(0, len(x), batch_size):
                xt = torch.as_tensor(x[i:i+batch_size], device=par.device, dtype=par.dtype)
                tt = torch.as_tensor(theta[i:i+batch_size], device=par.device, dtype=par.dtype)
                value = net.log_prob(xt, tt)  # sbi: second argument = condition/context
                chunks.append(value.detach().cpu().numpy().reshape(-1))
    finally:
        net.train(was_training)
    result = np.concatenate(chunks)
    if result.shape != (len(x),) or not np.isfinite(result).all():
        raise ValueError(f'Invalid log_prob output: {result.shape}')
    return result


def _history(model, stat, folder):
    """Each NDE in its own panel; also save a compact numeric convergence table."""
    summaries = model['summaries']
    summaries = [summaries] if isinstance(summaries, dict) else summaries
    w = _weights(model, len(summaries))
    fig, axs = plt.subplots(1, len(summaries), figsize=(4.4*len(summaries), 3.6),
                            squeeze=False)
    rows = []
    for k, (s, ax) in enumerate(zip(summaries, axs[0])):
        if 'training_log_probs' in s:
            tr = np.asarray(s['training_log_probs'], float)
            va = np.asarray(s['validation_log_probs'], float)
            ylabel = 'Mean log density'
        elif 'training_loss' in s:
            tr = -np.asarray(s['training_loss'], float)
            va = -np.asarray(s['validation_loss'], float)
            ylabel = 'Negative loss (higher is better)'
        else:
            raise KeyError(f'{stat}/{k}: unknown history keys: {list(s)}')
        n = min(len(tr), len(va))
        if n == 0 or not np.isfinite(tr[:n]).all() or not np.isfinite(va[:n]).all():
            raise ValueError(f'{stat}/{k}: invalid history')
        best = int(np.argmax(va[:n]))
        ax.plot(np.arange(1, len(tr)+1), tr, label='train')
        ax.plot(np.arange(1, len(va)+1), va, '--', label='val')
        ax.axvline(best+1, color='0.45', ls=':', lw=1)
        ax.set(title=f'{stat} / NDE {k} (w={w[k]:.2f})', xlabel='Epoch', ylabel=ylabel)
        ax.legend(fontsize=8)
        rows.append(dict(stat=stat, nde=k, weight=w[k], epochs=n,
                         best_epoch=best+1, best_val=va[best],
                         last_val=va[n-1], val_decline=va[best]-va[n-1],
                         gap_at_best=tr[best]-va[best]))
    fig.tight_layout()
    fig.savefig(folder/'learning_curves_per_nde.png', dpi=170)
    plt.close(fig)
    return pd.DataFrame(rows)



def _history_table_from_summaries(model, stat):
    """Independently reconstruct history metrics from ili summaries.

    This intentionally does not depend on `_history()` returning anything:
    older local copies plotted the histories but implicitly returned None.
    """
    summaries = model['summaries']
    summaries = [summaries] if isinstance(summaries, dict) else summaries
    if not summaries:
        raise ValueError(f'{stat}: no saved training summaries')
    w = _weights(model, len(summaries))
    rows = []
    for k, summ in enumerate(summaries):
        if 'training_log_probs' in summ:
            tr = np.asarray(summ['training_log_probs'], float)
            va = np.asarray(summ['validation_log_probs'], float)
        elif 'training_loss' in summ:
            tr = -np.asarray(summ['training_loss'], float)
            va = -np.asarray(summ['validation_loss'], float)
        else:
            raise KeyError(f'{stat}/NDE {k}: unrecognized history keys {list(summ)}')
        n = min(len(tr), len(va))
        if n == 0 or not np.isfinite(tr[:n]).all() or not np.isfinite(va[:n]).all():
            raise ValueError(f'{stat}/NDE {k}: empty or non-finite training history')
        best = int(np.argmax(va[:n]))
        rows.append(dict(stat=stat, nde=k, weight=w[k], epochs=n,
                         best_epoch=best + 1, best_val=va[best],
                         last_val=va[n - 1], val_decline=va[best] - va[n - 1],
                         gap_at_best=tr[best] - va[best]))
    return pd.DataFrame(rows)


def diagnose_nle_step1(models, data, *, stats=None, out_dir='step1_diagnostics',
                       batch_size=256, n_bins=5):
    """Save train/val histories, validation log scores, weighted ensemble, and bins.

    Binning is by COSMOLOGY (average its validation realizations first). Raw
    density varies naturally with cosmology, so low edge values ALONE are not
    calibration failures. Compare NDEs on exactly matching pairs.
    """
    folder = Path(out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    stats = list(models) if stats is None else [stats] if isinstance(stats, str) else list(stats)
    names = list(data['param_names'])
    ids = np.asarray(data['cosmology_ids']['val'], dtype=str)
    history_tables, score_tables, bin_tables = [], {}, []
    for stat in stats:
        x, theta = _arrays(data, stat)
        if len(ids) != len(x):
            raise ValueError('Cosmology IDs do not align with validation vectors')
        nets = _components(models[stat])
        w = _weights(models[stat], len(nets))
        sub = folder/stat
        sub.mkdir(parents=True, exist_ok=True)
        if models[stat].get('summaries') is not None:
            # `_history` is for plotting; save a table independently so an old
            # plotting helper that implicitly returns None cannot break concat.
            _history(models[stat], stat, sub)
            history_tables.append(_history_table_from_summaries(models[stat], stat))
        scores = np.column_stack([_component_scores(net, x, theta, batch_size)
                                  for net in nets])
        score_df = pd.DataFrame({'cosmology_id': ids, **{name: theta[:, j] for j,name in enumerate(names)},
                                 **{f'nde{k}': scores[:, k] for k in range(len(nets))}})
        # Diagnostic likelihood mixture only: sbi mixes component POSTERIORS,
        # which is not generally the posterior from a mixture likelihood.
        score_df['weighted_likelihood_mix'] = logsumexp(scores + np.log(np.maximum(w, 1e-300)), axis=1)
        score_df.to_csv(sub/'validation_log_density_per_mock.csv', index=False)
        score_tables[stat] = score_df
        # One row per unique validation cosmology; no realization pseudoreplication.
        cosmo = score_df.groupby('cosmology_id', as_index=False).mean(numeric_only=True)
        cosmo.to_csv(sub/'validation_log_density_per_cosmology.csv', index=False)
        for name in names:
            j = names.index(name)
            lo, hi = float(data['prior_low'][j]), float(data['prior_high'][j])
            bounds = np.linspace(lo, hi, n_bins+1)
            cosmo['bin'] = pd.cut(cosmo[name], bounds, include_lowest=True)
            for interval, part in cosmo.groupby('bin', observed=True):
                for k in range(len(nets)):
                    bin_tables.append(dict(stat=stat, parameter=name, bin=str(interval),
                                           n_cosmologies=len(part), nde=k,
                                           mean_log_density=part[f'nde{k}'].mean()))
        # Relative-to-strongest-validation-mean NDE makes architecture changes
        # easier to see without mistaking θ-dependent entropy for failure.
        ref = int(np.argmax(scores.mean(axis=0)))
        fig, axes = plt.subplots(1, len(names), figsize=(4.8*len(names), 3.5), squeeze=False)
        for j, (name, ax) in enumerate(zip(names, axes[0])):
            for k in range(len(nets)):
                if k != ref:
                    ax.scatter(cosmo[name], cosmo[f'nde{k}']-cosmo[f'nde{ref}'],
                               s=13, alpha=.55, label=f'NDE {k} - NDE {ref}')
            lo, hi = map(float, (data['prior_low'][j], data['prior_high'][j]))
            ax.axvline(lo+.2*(hi-lo), color='.7', ls=':', lw=1)
            ax.axvline(hi-.2*(hi-lo), color='.7', ls=':', lw=1)
            ax.axhline(0, color='.35', lw=1)
            ax.set(xlabel=name, ylabel='Validation Δ log density / cosmology',
                   title=f'{stat}: vs NDE {ref}')
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(sub/'relative_log_density_vs_parameters.png', dpi=170)
        plt.close(fig)
        print(f'{stat}: w={np.round(w,3)}, validation mean per NDE='
              f'{np.round(scores.mean(axis=0),3)}, cosmologies={len(cosmo)}')
    if history_tables:
        pd.concat(history_tables, ignore_index=True).to_csv(folder/'training_history_summary.csv', index=False)
    if bin_tables:
        pd.DataFrame(bin_tables).to_csv(folder/'validation_parameter_bins.csv', index=False)
    return score_tables


def plot_nle_likelihood_slices(model, data, stat, *, positions=(0,), n_grid=81,
                               out_dir='step1_diagnostics', batch_size=256):
    """Compare unnormalized *conditional 1D slices* for fixed validation x.

    Other two θ parameters are fixed at the validation truth; this is NOT a
    marginalized posterior or coverage test. Each NDE curve is shifted so its
    maximum log likelihood on that 1D grid is zero for shape comparison.
    """
    x, theta = _arrays(data, stat)
    names = list(data['param_names'])
    nets = _components(model)
    folder = Path(out_dir)/stat/conditional_slices
    folder.mkdir(parents=True, exist_ok=True)
    for pos in positions:
        if not 0 <= int(pos) < len(x):
            raise IndexError(f'Validation position {pos} outside 0..{len(x)-1}')
        fig, axs = plt.subplots(1, len(names), figsize=(4.7*len(names), 3.5), squeeze=False)
        for j, (name, ax) in enumerate(zip(names, axs[0])):
            grid = np.linspace(data['prior_low'][j], data['prior_high'][j], n_grid,
                               dtype=np.float32)
            thetas = np.repeat(theta[pos:pos+1], n_grid, axis=0)
            thetas[:, j] = grid
            xs = np.repeat(x[pos:pos+1], n_grid, axis=0)
            for k, net in enumerate(nets):
                lnp = _component_scores(net, xs, thetas, batch_size)
                ax.plot(grid, lnp-lnp.max(), label=f'NDE {k}')
            ax.axvline(theta[pos, j], color='k', ls=':', label='truth')
            ax.set(xlabel=name, ylabel='Log likelihood − slice max',
                   title=f'{stat}, validation #{pos}')
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(folder/f'conditional_slices_val_{pos:04d}.png', dpi=170)
        plt.close(fig)
