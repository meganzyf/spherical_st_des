#!/usr/bin/env python3
"""Frozen CCA -> NLE training -> held-out TARP -> saved posterior cache.

Place beside the current LTU_train.py. Required compression_source is the
original compressor-fitting .npy bundle, including cca_models, DV_comp,
params, parameter_names, split indices and valid_files/cosmology_ids.
Only load trusted pickle-backed bundles.

If PCA preceded CCA, save the fitted pipelines as a {stat: pipeline} mapping
in the bundle's 'pca_models', or in a separate .npy supplied by
--pca_source_path. Only .transform is called; no compressor is refitted.

--cl_compression_source_path supplies a separate frozen CCA bundle for 'cl'.
Cl measurements come from the queues' path_measurement column by default.
Cl always uses raw features -> frozen CCA, ignoring any PCA state for cl.
--stats selects S1/P00/C01/C11/sph_joint/sph_joint_cl for all training and
diagnostics. Without --stats, run all ST statistics and, when Cl is supplied,
the ST+Cl joint. Each joint concatenates individually compressed blocks.
"""

import argparse
import pickle
from pathlib import Path

PARAMETERS_KEYS = ['Omega_m', 'S8', 'w0']
TOMO = [0, 1, 2, 3]
PRIOR_LOW = [0.15, 0.75, -1.0]
PRIOR_HIGH = [0.5, 0.85, -0.5]
STATS = ['S1', 'P00', 'C01', 'C11']
JOINT_STAT = 'sph_joint'
JOINT_CL_STAT = 'sph_joint_cl'
AVAILABLE_STATS = STATS + [JOINT_STAT, JOINT_CL_STAT]
DEFAULT_SBI_CSV = Path('/pscratch/sd/m/mzhao2/ng_nn_sbi/sbi_train.csv')
PATH_COLUMN = 'path_measurement_sph'


def load_bundle(path):
    """Read a trusted saved dictionary, or accept an already loaded bundle."""
    import numpy as np

    if isinstance(path, dict):
        return path
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f'File does not exist: {path}')
    loaded = np.load(path, allow_pickle=True)
    if isinstance(loaded, np.lib.npyio.NpzFile):
        loaded.close()
        raise ValueError(f'{path}: expected a dictionary saved with np.save, not .npz')
    bundle = loaded.item()
    if not isinstance(bundle, dict):
        raise TypeError(f'{path}: expected a saved dictionary')
    return bundle


def make_spherical_loader(cca_models, pca_models=None, path_column=PATH_COLUMN,
                          *, stats=None):
    """Load native blocks in queue order and apply any frozen PCA transforms.

    The DUCC runner saves each block as (tomographic pairs, block features).
    Flattening each block in C order matches split_spherical_st's output.
    Queue parameters take precedence over measurement metadata. Derive S8
    from Omega_m and sigma_8 only when S8 is absent, as in NN_train.py.
    For cl, flatten raw['cl'][0] as in LTU_train.load_sbi_measurements().
    """
    import numpy as np
    import pandas as pd

    pca_models = {} if pca_models is None else pca_models
    if not isinstance(pca_models, dict):
        raise TypeError('pca_models must map statistic names to fitted transforms')
    stats = STATS if stats is None else list(stats)
    expected_pairs = [(i, j) for i in TOMO for j in TOMO if j >= i]

    def raw_loader(df, parameter_names):
        vectors = {stat: [] for stat in stats}
        parameters = []
        for _, record in df.iterrows():
            path = record[path_column]
            raw = load_bundle(path)
            metadata = raw.get('sims_pars', raw.get('sims_parameters', {}))
            if not isinstance(metadata, dict):
                raise TypeError(f'{path}: parameter metadata must be a dictionary')
            if 'pair_index' in raw:
                pairs = [tuple(pair) for pair in raw['pair_index']]
                if pairs != expected_pairs:
                    raise ValueError(f'{path}: unexpected tomographic-pair order: {pairs}')

            def scalar(key):
                value = record.get(key)
                if value is None or pd.isna(value):
                    value = metadata.get(key)
                if value is None or np.size(value) != 1:
                    raise ValueError(f'{path}: missing/non-scalar parameter {key!r}')
                value = float(np.asarray(value).item())
                if not np.isfinite(value):
                    raise ValueError(f'{path}: nonfinite parameter {key!r}')
                return value

            row = []
            for key in parameter_names:
                if (key == 'S8' and pd.isna(record.get('S8', float('nan')))
                        and 'S8' not in metadata):
                    om = scalar('Omega_m')
                    if om <= 0:
                        raise ValueError(f'{path}: Omega_m must be positive to derive S8')
                    row.append(scalar('sigma_8') * np.sqrt(om / 0.3))
                else:
                    row.append(scalar(key))
            parameters.append(row)

            for stat in stats:
                if stat not in raw:
                    raise KeyError(f'{path}: missing measurement block {stat!r}')
                if stat == 'cl':
                    vector = np.concatenate([np.asarray(a, dtype=float).ravel()
                                             for a in raw['cl'][0]]).reshape(1, -1)
                else:
                    block = np.asarray(raw[stat], dtype=float)
                    if (block.ndim != 2 or block.shape[0] != len(expected_pairs)
                            or block.shape[1] == 0 or not np.isfinite(block).all()):
                        raise ValueError(f'{path}: invalid {stat} block, shape {block.shape}')
                    vector = block.reshape(1, -1)
                if stat != 'cl' and stat in pca_models:
                    vector = np.asarray(pca_models[stat].transform(vector), dtype=float)
                expected_width = np.asarray(cca_models[stat]['x_mu']).size
                if (vector.shape != (1, expected_width)
                        or not np.isfinite(vector).all()):
                    if stat == 'cl':
                        raise ValueError(f'{path}: raw cl has shape {vector.shape}; CCA '
                                         f'expects (1, {expected_width}). Cl uses CCA only; '
                                         'supply a Cl CCA model fitted directly on these raw features.')
                    raise ValueError(
                        f'{path}: {stat} has shape {vector.shape}; CCA expects '
                        f'(1, {expected_width}). Supply the original frozen PCA '
                        'transforms if PCA preceded CCA; also check feature selection.'
                    )
                vectors[stat].append(vector[0])
        return ({stat: np.stack(rows) for stat, rows in vectors.items()},
                np.asarray(parameters, dtype=float))

    return raw_loader


def attach_cl_data(data, cl_data):
    """Align compressed Cl by cosmology/rotation/noise within every ST split."""
    import numpy as np
    from LTU_train import _comparison_keys

    names = list(data['param_names'])
    if set(names) != set(cl_data['param_names']):
        raise ValueError('ST and Cl inference parameter sets differ')
    order = [cl_data['param_names'].index(p) for p in names]
    for key in ('prior_low', 'prior_high'):
        if not np.allclose(data[key], np.asarray(cl_data[key])[order], rtol=0, atol=1e-7):
            raise ValueError(f'ST and Cl {key} differ')
    aligned = {}
    for subset in data['theta']:
        keys = _comparison_keys(data, subset)
        cl_keys = _comparison_keys(cl_data, subset)
        if set(keys) != set(cl_keys):
            raise ValueError(f'{subset}: ST/Cl mock realizations or split membership differ')
        lookup = {key: i for i, key in enumerate(cl_keys)}
        rows = np.array([lookup[key] for key in keys], dtype=int)
        if not np.allclose(data['theta'][subset], cl_data['theta'][subset][rows][:, order],
                           rtol=1e-6, atol=1e-7):
            raise ValueError(f'{subset}: matched ST/Cl truth parameters differ')
        aligned[subset] = cl_data['x']['cl'][subset][rows]
    data['x']['cl'] = aligned
    return data


def validate_graph_cl_compatibility(data, graph_data, *, atol=1e-7, rtol=1e-6):
    """Verify that a reused graph Cl NLE sees the *same* frozen Cl inputs.

    An existing models_graph_new['cl'] is trained on graph_data['x']['cl'].
    Matching only column counts is NOT sufficient; independently created Cl
    compressions must match by (cosmology, rotation, noise) and numeric values.
    Raise rather than silently reusing a model with different conditioning data.
    """
    import numpy as np
    from LTU_train import _comparison_keys

    names = list(data['param_names'])
    other_names = list(graph_data['param_names'])
    if set(names) != set(other_names):
        raise ValueError('Spherical and graph parameter names differ')
    order = [other_names.index(name) for name in names]
    for key in ('prior_low', 'prior_high'):
        if not np.allclose(np.asarray(data[key]), np.asarray(graph_data[key])[order],
                           rtol=0, atol=atol):
            raise ValueError(f'Cannot reuse graph Cl NLE: {key} differs')
    for subset in ('train', 'val', 'test'):
        keys = _comparison_keys(data, subset)
        graph_keys = _comparison_keys(graph_data, subset)
        if set(keys) != set(graph_keys):
            raise ValueError(f'Cannot reuse graph Cl NLE: {subset} realization/split differs')
        lookup = {key: i for i, key in enumerate(graph_keys)}
        rows = np.array([lookup[key] for key in keys], dtype=int)
        if not np.allclose(data['theta'][subset], graph_data['theta'][subset][rows][:, order],
                           rtol=rtol, atol=atol):
            raise ValueError(f'Cannot reuse graph Cl NLE: {subset} theta differs')
        x_sph = np.asarray(data['x']['cl'][subset])
        x_graph = np.asarray(graph_data['x']['cl'][subset])[rows]
        if x_sph.shape != x_graph.shape or not np.allclose(
                x_sph, x_graph, rtol=rtol, atol=atol):
            raise ValueError(f'Cannot reuse graph Cl NLE: {subset} compressed Cl '
                             f'differs (shapes {x_sph.shape}, {x_graph.shape}). '
                             'Use matching graph compressed data, or sample Cl '
                             'with (models_graph_new, data_graph) via sources=.')
    return True


def prepare_spherical_sbi_data(
    compressed_dv,
    *,
    sbi_csv=DEFAULT_SBI_CSV,
    heldout_csv,
    prior_low,
    prior_high,
    cl_compression_source_path=None,
    pca_source_path=None,
    stats=None,
    path_column=PATH_COLUMN,
    cl_path_column='path_measurement',
    graph_cl_data=None,
    seed=42,
    train_frac=0.70,
    val_frac=0.15,
    verbose=True,
):
    """Prepare independent SBI splits for spherical PCA->CCA and optional graph C_ell.

    compressed_dv: already-loaded spherical compressed_dv_cca dict, or its path.
    The saved *frozen* CCA models, and PCA models if used, are applied to the
    NEW SBI/heldout realizations read from the two CSV queues. No fitting.

    sph_joint = concat(S1, P00, C01, C11) after per-block PCA (if saved) + CCA.
    sph_joint_cl = concat(sph_joint, graph-sourced Cl compressed by Cl CCA ONLY).
    Cl and spherical blocks are aligned by realization keys, not row number.

    graph_cl_data: optionally pass the graph data object used to train
    models_graph_new['cl']. This verifies exact split, prior, matching realization
    keys, cosmologies and Cl inputs before reusing that existing Cl NLE.
    """
    import numpy as np
    import pandas as pd
    from LTU_train import prepare_sbi_data, stack_sbi_statistics

    chosen = (STATS + [JOINT_STAT] + ([JOINT_CL_STAT] if cl_compression_source_path is not None else [])
              if stats is None else [stats] if isinstance(stats, str) else list(stats))
    if not chosen or len(set(chosen)) != len(chosen) or any(s not in AVAILABLE_STATS for s in chosen):
        raise ValueError(f'Choose unique statistics from {AVAILABLE_STATS}, got {chosen}')
    need_cl = JOINT_CL_STAT in chosen
    if need_cl and cl_compression_source_path is None:
        raise ValueError('sph_joint_cl requires cl_compression_source_path')
    need_joint = JOINT_STAT in chosen or need_cl
    blocks = STATS if need_joint else [s for s in STATS if s in chosen]
    if graph_cl_data is not None and not need_cl:
        raise ValueError('graph_cl_data requires sph_joint_cl in stats')
    low, high = np.asarray(prior_low, float), np.asarray(prior_high, float)
    if low.shape != (len(PARAMETERS_KEYS),) or high.shape != low.shape or np.any(low >= high):
        raise ValueError(f'prior_low/high must follow {PARAMETERS_KEYS} with low < high')

    sph_bundle = load_bundle(compressed_dv)
    names = sph_bundle.get('parameter_names', sph_bundle.get('param_names',
                            sph_bundle.get('parameters_keys', [])))
    if list(names) != PARAMETERS_KEYS:
        raise ValueError(f'Expected parameter order {PARAMETERS_KEYS}, got {list(names)}')
    cca_models = sph_bundle.get('cca_models')
    if not isinstance(cca_models, dict):
        raise ValueError('Spherical bundle must contain fitted cca_models')
    for block in blocks:
        if block not in cca_models or block not in sph_bundle.get('DV_comp', {}):
            raise KeyError(f'Spherical bundle needs cca_models and DV_comp for {block!r}')
    pca_models = sph_bundle.get('pca_models', {})
    if pca_source_path is not None:
        saved = load_bundle(pca_source_path)
        pca_models = saved.get('pca_models', saved)

    def as_df(df):
        result = pd.read_csv(df) if isinstance(df, (str, Path)) else df.copy()
        if not isinstance(result, pd.DataFrame) or result.empty:
            raise ValueError('sbi_csv and heldout_csv must contain nonempty dataframes')
        return result
    sbi_df, test_df = as_df(sbi_csv), as_df(heldout_csv)
    for df in (sbi_df, test_df):
        if path_column not in df or df[path_column].isna().any():
            raise ValueError(f'SBI/heldout queue needs {path_column!r}')
        if need_cl and (cl_path_column not in df or df[cl_path_column].isna().any()):
            raise ValueError(f'SBI/heldout queue needs {cl_path_column!r}')

    if verbose:
        print('Preparing spherical ST with frozen PCA/CCA...', flush=True)
    data = prepare_sbi_data(
        sbi_df, low, high, compression_source=sph_bundle,
        compression='cca', stat_tag='sphst', stats=blocks,
        path_column=path_column, test_df=test_df,
        raw_loader=make_spherical_loader(cca_models, pca_models,
                                        path_column=path_column, stats=blocks),
        seed=seed, train_frac=train_frac, val_frac=val_frac, verbose=verbose,
    )
    if need_joint:
        data = stack_sbi_statistics(data, STATS, name=JOINT_STAT, verbose=verbose)

    if need_cl:
        cl_bundle = load_bundle(cl_compression_source_path)
        cl_models = cl_bundle.get('cca_models')
        if (not isinstance(cl_models, dict) or 'cl' not in cl_models
                or 'cl' not in cl_bundle.get('DV_comp', {})):
            raise ValueError('Cl compression source requires frozen cca_models[cl] and DV_comp[cl]')
        if verbose:
            print('Preparing graph-source Cl with frozen CCA (no PCA)...', flush=True)
        cl_data = prepare_sbi_data(
            sbi_df, low, high, compression_source=cl_bundle,
            compression='cca', stats=['cl'], stat_tag='graphst',
            path_column=cl_path_column, test_df=test_df,
            raw_loader=make_spherical_loader(cl_models, path_column=cl_path_column,
                                            stats=['cl']),
            seed=seed, train_frac=train_frac, val_frac=val_frac, verbose=verbose,
        )
        data = attach_cl_data(data, cl_data)
        data = stack_sbi_statistics(data, [JOINT_STAT, 'cl'],
                                    name=JOINT_CL_STAT, verbose=verbose)
        if graph_cl_data is not None:
            validate_graph_cl_compatibility(data, graph_cl_data)
            if verbose:
                print('Verified compressed Cl matches existing graph Cl NLE inputs.', flush=True)
    return data


def main(outdir, compression_source_path, *, sbi_csv=DEFAULT_SBI_CSV,
         heldout_csv=None, pca_source_path=None, cl_compression_source_path=None,
         cl_path_column='path_measurement', stats=None):
    import matplotlib
    matplotlib.use('Agg')  # Batch jobs have no display.
    import matplotlib.pyplot as plt
    from LTU_train import (
        train_nde_comparison,
        plot_training_diagnostics,
        run_tarp_coverage,
        sample_comparison_posteriors,
    )

    stats = (STATS + [JOINT_STAT] + ([JOINT_CL_STAT] if cl_compression_source_path else [])
             if stats is None else [stats] if isinstance(stats, str) else list(stats))
    outdir = Path(outdir).expanduser()
    heldout_csv = outdir / 'heldout_tests.csv' if heldout_csv is None else heldout_csv
    outdir.mkdir(parents=True, exist_ok=True)
    data = prepare_spherical_sbi_data(
        compression_source_path, sbi_csv=sbi_csv, heldout_csv=heldout_csv,
        prior_low=PRIOR_LOW, prior_high=PRIOR_HIGH,
        cl_compression_source_path=cl_compression_source_path,
        pca_source_path=pca_source_path, cl_path_column=cl_path_column,
        stats=stats,
    )
    print(f'Selected statistics: {stats}', flush=True)
    print('Training NLE ensembles...', flush=True)
    models = train_nde_comparison(data, stats=stats, out_dir=outdir)
    # One call saves all statistics without overwriting previous plots.
    figure = plot_training_diagnostics(models, stats=stats, out_dir=outdir)
    plt.close(figure)

    sample_params = dict(num_chains=8, burn_in=500, thin=5)
    print('Running held-out TARP coverage...', flush=True)
    coverage = run_tarp_coverage(
        models, data, stats=stats, num_samples=500,
        max_points=None, seed=1234,
        sample_method='slice_np_vectorized',
        sample_params=sample_params,
        num_alpha_bins=20, num_bootstrap=100,
    )
    with (outdir / 'coverage.pkl').open('wb') as stream:
        pickle.dump(coverage, stream, protocol=pickle.HIGHEST_PROTOCOL)
    plt.close('all')

    print('Sampling posterior cache for the coverage test positions...', flush=True)
    cache = sample_comparison_posteriors(
        models, data, stats=stats,
        positions=coverage['test_positions'],
        num_samples=3000, seed=1234,
        sample_method='slice_np_vectorized',
        sample_params=sample_params,
        save_path=outdir / 'posteriors.npy',
    )
    print(f'Saved {outdir / "coverage.pkl"} and {outdir / "posteriors.npy"}', flush=True)
    return coverage, cache


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                    formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--outdir', type=Path, required=True,
                        help='Training, diagnostics, coverage and posterior output directory')
    parser.add_argument('--compression_source_path', type=Path, required=True,
                        help='Original fitted CCA compression bundle (.npy)')
    parser.add_argument('--sbi_csv', type=Path, default=DEFAULT_SBI_CSV,
                        help=f'SBI queue CSV (default: {DEFAULT_SBI_CSV})')
    parser.add_argument('--heldout_csv', type=Path,
                        help='Held-out queue CSV (default: OUTDIR/heldout_tests.csv)')
    parser.add_argument('--pca_source_path', type=Path,
                        help='Optional saved {stat: fitted PCA pipeline} .npy mapping')
    parser.add_argument('--cl_compression_source_path', type=Path,
                        help='Separate fitted CCA bundle containing DV_comp[cl] and cca_models[cl]')
    parser.add_argument('--cl_path_column', default='path_measurement',
                        help='Queue column containing raw Cl measurement paths (default: path_measurement)')
    parser.add_argument('--stats', nargs='+', choices=AVAILABLE_STATS,
                        help='Statistics to train, diagnose and sample; default: all ST, plus ST+Cl when supplied')
    return parser.parse_args(argv)


if __name__ == '__main__':
    main(**vars(parse_args()))
