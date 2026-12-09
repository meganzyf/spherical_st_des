"""Stage orchestration for frozen CCA compression and NLE inference."""
from pathlib import Path
import json
import os
import numpy as np
import pandas as pd
import yaml
from .catalog import (PATH_COLUMNS, build_catalog, catalog_manifest,
                      require_complete, validate_measurement, measurement_identity)

DEFAULT_SBI_CSV = Path('/pscratch/sd/m/mzhao2/ng_nn_sbi/sbi_train.csv')
STATISTICS = {
    'graph': ['cl', 'st', 'graph_joint'],
    'sph': ['S1', 'P00', 'C01', 'C11', 'sph_joint', 'sph_joint_cl'],
    'flat': ['S1', 'P00', 'C01', 'C11', 'flat_st_joint', 'flat_joint'],
}
JOINT_SOURCES = {'Cl': ('graph', 'cl'), 'Graph ST': ('graph', 'st'),
                 'Graph+Cl': ('graph', 'graph_joint'),
                 'Spherical ST': ('sph', 'sph_joint'),
                 'Spherical+Cl': ('sph', 'sph_joint_cl'),
                 'Flat ST': ('flat', 'flat_st_joint'),
                 'Flat+Cl': ('flat', 'flat_joint')}


def load_config(path):
    config = yaml.safe_load(Path(path).read_text())
    config['_config_path'] = str(Path(path).resolve())
    if config['parameter_names'] != ['Omega_m', 'S8', 'w0']:
        raise ValueError('This NG workflow uses explicit Omega_m,S8,w0 order')
    if np.any(np.asarray(config['prior']['low']) >= np.asarray(config['prior']['high'])):
        raise ValueError('Prior lower bounds must be below upper bounds')
    return config


def load_bundle(path):
    if isinstance(path, dict):
        return path
    return np.load(path, allow_pickle=True).item()


def output_root(config):
    return Path(config['output_root'])


def _publish(path, write):
    import tempfile
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name+'.tmp.',
                                     delete=False) as stream:
        temporary = Path(stream.name)
    try:
        write(temporary)
        os.link(temporary, path)  # atomic publication; never replaces a result
    finally:
        temporary.unlink(missing_ok=True)
    return path


def save_npy(path, value):
    def write(temporary):
        with temporary.open('wb') as stream:
            np.save(stream, value, allow_pickle=True)
    return _publish(path, write)


def save_csv(path, frame):
    return _publish(path, lambda temporary: frame.to_csv(temporary, index=False))


def create_catalog(config, check_only=False):
    frame = build_catalog(config)
    if check_only:
        return frame
    root = output_root(config)
    identities = {}
    for method, column in PATH_COLUMNS.items():
        available = frame.loc[frame[f'{method}_exists'], column]
        if len(available):
            identities[method] = measurement_identity(
                validate_measurement(available.iloc[0], method), method)
    catalog_path = save_csv(root / 'catalog.csv', frame)
    from .catalog import sha256
    manifest = catalog_manifest(config, frame)
    manifest['measurement_identity'] = identities
    manifest['catalog_sha256'] = sha256(catalog_path)
    _publish(root / 'manifest.json', lambda temporary: temporary.write_text(
        json.dumps(manifest, indent=2)))
    return frame


def read_catalog(config, complete=True):
    frame = pd.read_csv(output_root(config) / 'catalog.csv')
    saved = json.loads((output_root(config) / 'manifest.json').read_text())
    from .catalog import sha256
    if saved['catalog_sha256'] != sha256(output_root(config) / 'catalog.csv'):
        raise ValueError('Catalog CSV changed after freezing')
    current = catalog_manifest(config, frame)
    for key in current.keys() - {'counts'}:
        if saved[key] != current[key]:
            raise ValueError(f'Catalog manifest mismatch for {key}; use a new output root')
    for method, column in PATH_COLUMNS.items():
        frame[f'{method}_exists'] = [Path(path).is_file() for path in frame[column]]
    if complete:
        require_complete(frame)
    return frame


def fit_compression(config, method):
    from .compression import load_cl_st_dataset, split_spherical_st, compress_cca
    from .flat import split_flat_st, pca_truncate_flat_c11
    if method not in PATH_COLUMNS:
        raise ValueError(f'Unknown method: {method}')
    frame = read_catalog(config)
    rows = frame.loc[frame.noise_rel.eq(0)].copy()
    column = PATH_COLUMNS[method]
    expected_identity = json.loads((output_root(config) / 'manifest.json').read_text())['measurement_identity'][method]
    for path in rows[column]:
        identity = measurement_identity(validate_measurement(path, method), method)
        if identity != expected_identity:
            raise ValueError(f'{path}: measurement configuration differs from catalog')
    if method == 'sph':
        rows['path_measurement'] = rows[column]
    dv, theta, valid, split = load_cl_st_dataset(
        rows, config['parameter_names'], tomo=[0, 1, 2, 3],
        stat_tag={'graph': 'graphst', 'sph': 'sphst', 'flat': 'flatst'}[method],
        split_seed=config['split_seed'],
        train_frac=config['compressor_train_frac'],
        val_frac=config['compressor_val_frac'],
        test_run_queue_csv=config['heldout_csv'], use_des_y6_mocks=False)
    if len(valid) != len(rows):
        raise ValueError('Loader skipped measurements; refusing incomplete fit')
    for role in ('train', 'val', 'test'):
        expected = set(rows.loc[rows.compressor_role.eq(role), 'cosmology_id'])
        actual = set(np.asarray(split['cosmology_ids'])[split[f'{role}_idx']])
        if actual != expected:
            raise ValueError(f'{method} compressor {role} cosmologies differ from catalog')
    recipe = config['compression'][method]
    pca = {}
    if method == 'graph':
        vectors, stats = {'cl': dv['cl'], 'st': dv['st']}, ['cl', 'st']
    elif method == 'sph':
        vectors, layout = split_spherical_st(dv['st'])
        pca = fit_block_pca(vectors, split, recipe.get('pca', {}))
        stats = list(vectors)
    else:
        vectors, layout = split_flat_st(dv['st'])
        if recipe.get('pca_c11'):
            vectors, pca['C11'] = pca_truncate_flat_c11(
                vectors, split, n_components=recipe['pca_c11'])
        stats = list(vectors)
    bundle = compress_cca(vectors, theta, valid, split,
                          parameters_keys=config['parameter_names'],
                          statistics=stats, ridge=recipe['ridge'],
                          use_sigma8=recipe['use_sigma8'], plot=False)
    if method != 'graph':
        bundle['pca_models'] = pca
        bundle['block_layout'] = layout
        if method == 'flat':
            bundle['flat_st_layout'] = layout
    bundle['source_method'] = method
    bundle['source_manifest'] = str(output_root(config) / 'manifest.json')
    save_npy(output_root(config) / method / 'compression.npy', bundle)
    return bundle


def fit_block_pca(vectors, split, ranks):
    if not ranks:
        return {}
    from sklearn.decomposition import PCA
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    fitted = {}
    idx = np.asarray(split['train_idx'])
    for name, rank in ranks.items():
        x = np.asarray(vectors[name], float)
        model = Pipeline([('scaler', StandardScaler()),
                          ('pca', PCA(n_components=rank, svd_solver='randomized',
                                      random_state=0))])
        model.fit(x[idx])
        vectors[name] = model.transform(x)
        fitted[name] = model
    return fitted


def prepare(config, method):
    from .sbi import (prepare_sbi_data, prepare_spherical_sbi_data,
                      stack_sbi_statistics, validate_graph_cl_compatibility)
    frame = read_catalog(config)
    expected_identity = json.loads((output_root(config) / 'manifest.json').read_text())['measurement_identity'][method]
    for path in frame[PATH_COLUMNS[method]]:
        identity = measurement_identity(validate_measurement(path, method), method)
        if identity != expected_identity:
            raise ValueError(f'{path}: measurement configuration differs from catalog')
    root = output_root(config)
    low, high = config['prior']['low'], config['prior']['high']
    sbi_rows = frame.loc[~frame.heldout & frame.noise_rel.eq(1)].copy()
    test_rows = frame.loc[frame.heldout].copy()
    bundle = root / method / 'compression.npy'
    graph_bundle = root / 'graph' / 'compression.npy'
    common = dict(prior_low=low, prior_high=high,
                  seed=config['split_seed'],
                  train_frac=config['sbi_train_frac'],
                  val_frac=config['sbi_val_frac'])
    if method == 'graph':
        data = prepare_sbi_data(sbi_rows, low, high, compression_source=bundle,
                                compression='cca', stat_tag='graphst',
                                stats=['cl', 'st'], test_df=test_rows,
                                seed=config['split_seed'],
                                train_frac=config['sbi_train_frac'],
                                val_frac=config['sbi_val_frac'])
        stack_sbi_statistics(data, ['cl', 'st'], name='graph_joint')
    elif method == 'sph':
        data = prepare_spherical_sbi_data(
            bundle, sbi_csv=sbi_rows, heldout_csv=test_rows,
            cl_compression_source_path=graph_bundle,
            stats=STATISTICS['sph'], **common)
    elif method == 'flat':
        from .flat import prepare_flat_sbi_data
        data = prepare_flat_sbi_data(
            bundle, sbi_csv=sbi_rows, heldout_csv=test_rows,
            cl_compression_source_path=graph_bundle,
            stats=STATISTICS['flat'], **common)
    else:
        raise ValueError(f'Unknown method: {method}')
    if method != 'graph':
        graph_data_path = root / 'graph' / 'prepared.npy'
        if not graph_data_path.exists():
            raise FileNotFoundError('Prepare graph SBI before spherical or flat')
        graph_data = load_bundle(graph_data_path)
        validate_graph_cl_compatibility(data, graph_data)
        from .sbi import _comparison_keys
        for role in ('train', 'val', 'test'):
            if _comparison_keys(data, role) != _comparison_keys(graph_data, role):
                raise ValueError(f'{method}: {role} realization order differs from graph')
    for role in ('train', 'val', 'test'):
        theta = np.asarray(data['theta'][role])
        ids = np.asarray(data['cosmology_ids'][role])
        print(f'{method} {role}: {len(theta)} in-prior realizations, '
              f'{len(np.unique(ids))} cosmologies')
    save_npy(root / method / 'prepared.npy', data)
    return data


def train(config, method):
    from .sbi import train_nde_comparison
    data = load_bundle(output_root(config) / method / 'prepared.npy')
    if (output_root(config) / method / 'models').exists():
        raise FileExistsError('Model output directory already exists; use a new output root')
    return train_nde_comparison(
        data, stats=STATISTICS[method], nde_configs='gatti',
        out_dir=output_root(config) / method / 'models',
        seed=config['nle_seed'], device=config['nle_device'])


def models_and_data(config, method):
    from .sbi import load_model_from_posterior
    root = output_root(config) / method
    return (load_model_from_posterior(root / 'models', STATISTICS[method]),
            load_bundle(root / 'prepared.npy'))


def diagnose(config, method, positions):
    from .sbi import run_mcmc_diagnostics
    models, data = models_and_data(config, method)
    if (output_root(config) / method / 'diagnostics').exists():
        raise FileExistsError('Diagnostics output exists; use a new output root')
    return run_mcmc_diagnostics(
        models, data, stats=STATISTICS[method], positions=positions,
        seeds=tuple(config['diagnostics']['seeds']),
        num_samples=config['diagnostics']['num_samples'],
        num_chains=config['diagnostics']['num_chains'],
        warmup_steps=config['diagnostics']['warmup_steps'],
        out_dir=output_root(config) / method / 'diagnostics')


def resolve_positions(config, value):
    if value == 'one-per-cosmology':
        data = load_bundle(output_root(config) / 'graph' / 'prepared.npy')
        ids = np.asarray(data['cosmology_ids']['test'])
        return tuple(sorted(np.unique(ids, return_index=True)[1].tolist()))
    positions = tuple(int(item) for item in value.split(','))
    if not positions or min(positions) < 0 or len(set(positions)) != len(positions):
        raise ValueError('Positions must be unique nonnegative test row indices')
    return positions

def diagnostic_gate(config, positions):
    for method in PATH_COLUMNS:
        path = output_root(config) / method / 'diagnostics' / 'diagnostic_summary.csv'
        table = pd.read_csv(path)
        for stat in STATISTICS[method]:
            for position in positions:
                rows = table.loc[(table.statistic == stat) &
                                 table.position.eq(position)]
                if rows.empty or not rows.diagnostics_ok.all():
                    raise RuntimeError(f'{method}/{stat}/{position}: MCMC diagnostic gate failed')


def sample(config, positions):
    from .sbi import sample_comparison_posteriors
    diagnostic_gate(config, positions)
    sources = {}
    loaded = {m: models_and_data(config, m) for m in PATH_COLUMNS}
    for label, (method, stat) in JOINT_SOURCES.items():
        models, data = loaded[method]
        sources[label] = (models, data, stat)
    if (output_root(config) / 'comparison_samples.npy').exists():
        raise FileExistsError('Posterior cache exists; use a new output root')
    return sample_comparison_posteriors(
        sources=sources, positions=positions,
        num_samples=config['posterior']['num_samples'],
        seed=config['posterior']['seed'],
        sample_params=config['posterior']['sample_params'],
        save_path=output_root(config) / 'comparison_samples.npy')


def report(config):
    from .sbi import posterior_fom_table
    from .reporting import paired_log_summary
    cache = output_root(config) / 'comparison_samples.npy'
    target = output_root(config) / 'constraints.csv'
    if target.exists() or (output_root(config) / 'paired_summary.csv').exists():
        raise FileExistsError('Report output exists; use a new output root')
    table = posterior_fom_table(cache, baseline='Cl',
                                parameters=('Omega_m', 'S8'))
    for name in config['parameter_names']:
        table[f'{name}_width68'] = table[f'{name}_q84'] - table[f'{name}_q16']
    save_csv(target, table)
    n_cosmo = table['cosmology_id'].nunique()
    if n_cosmo >= 2:
        stats = [stat for stat in table.statistic.unique() if stat != 'Cl']
        comparisons = {f'{stat}/Cl': (stat, 'Cl') for stat in stats}
        comparisons.update({
            'Spherical ST/Graph ST': ('Spherical ST', 'Graph ST'),
            'Flat ST/Graph ST': ('Flat ST', 'Graph ST'),
            'Spherical+Cl/Graph+Cl': ('Spherical+Cl', 'Graph+Cl'),
            'Flat+Cl/Graph+Cl': ('Flat+Cl', 'Graph+Cl')})
        _, _, summary = paired_log_summary(table, baseline='Cl',
                                           comparisons=comparisons)
        save_csv(output_root(config) / 'paired_summary.csv', summary.reset_index())
        print(summary[['n_cosmo', 'ratio_center', 'ratio_ci_low', 'ratio_ci_high']])
    else:
        print('One cosmology: wrote diagnostic constraints; no bootstrap summary.')
    return table
