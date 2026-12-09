"""Resolve NG measurement paths and freeze cross-method identities and splits."""
from pathlib import Path
import hashlib
import json
import subprocess
from importlib.metadata import version, PackageNotFoundError
import numpy as np
import pandas as pd

PAIR_INDEX = [(i, j) for i in range(4) for j in range(i, 4)]
PATH_COLUMNS = {'graph': 'path_measurement', 'sph': 'path_measurement_sph',
                'flat': 'path_measurement_flat'}
ST_KEYS = {'graph': 'graph_st', 'sph': 'spherical_st', 'flat': 'flat_st'}
ST_WIDTHS = {'graph': 910, 'sph': 73100, 'flat': 73100}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def build_catalog(config):
    queue = pd.read_csv(config['queue_csv'])
    params = pd.read_csv(config['parameters_csv'])
    held = set(pd.read_csv(config['heldout_csv'])['cosmology_id'].astype(str))
    names = config['parameter_names']
    if queue['global_index'].duplicated().any() or queue['path_maps'].duplicated().any():
        raise ValueError('Queue has duplicate realization IDs or map paths')
    if params['cosmology_id'].duplicated().any():
        raise ValueError('Parameter table has duplicate cosmology IDs')
    queue = queue.merge(params[['cosmology_id', *names]], left_on='simulation',
                        right_on='cosmology_id', how='left', validate='many_to_one')
    if queue[names].isna().any().any() or (queue['simulation'] != queue['cosmology_id']).any():
        raise ValueError('Queue and parameter table do not match')
    if not held <= set(queue['cosmology_id']):
        raise ValueError('Held-out cosmology is missing from the queue')
    if set(queue['noise_rel']) != {0, 1}:
        raise ValueError('Historical n0/n1 allocation requires noise_rel 0 and 1')
    for method, column in PATH_COLUMNS.items():
        source = queue[column]
        output_root = Path(config['measurement_roots'][method])
        queue[column] = [str(output_root / Path(str(q)).parent.name / Path(str(q)).name)
                         for q in source]
        queue[f'{method}_exists'] = [Path(p).is_file() for p in queue[column]]
        if queue[column].duplicated().any():
            raise ValueError(f'Duplicate {method} output paths')
    queue['heldout'] = queue['cosmology_id'].isin(held)
    pool = np.sort(queue.loc[~queue.heldout, 'cosmology_id'].unique())
    rng = np.random.default_rng(config['split_seed'])
    shuffled = rng.permutation(pool)
    frac = config['compressor_train_frac'] / (
        config['compressor_train_frac'] + config['compressor_val_frac'])
    train = set(shuffled[:int(np.floor(frac * len(shuffled)))])
    queue['compressor_role'] = np.select(
        [queue.heldout, queue.cosmology_id.isin(train)],
        ['test', 'train'], default='val')
    queue['phase'] = np.select(
        [queue.heldout, queue.noise_rel.eq(0)], ['test', 'compressor'], default='sbi')
    if not (queue.groupby('cosmology_id').size() == 8).all():
        raise ValueError('Expected four rotations times two noise realizations per cosmology')
    for method in PATH_COLUMNS:
        print(f'{method}: {int(queue[f"{method}_exists"].sum())}/{len(queue)} present')
    print(f'Compressor cosmologies train={len(train)}, val={len(pool)-len(train)}, '
          f'test={len(held)}; n0 for fitting, n1 for SBI')
    return queue.sort_values('global_index').reset_index(drop=True)


def validate_measurement(path, method):
    """Validate one trusted production .npy payload without changing it."""
    raw = np.load(path, allow_pickle=True).item()
    if not isinstance(raw, dict) or ST_KEYS[method] not in raw:
        raise ValueError(f'{path}: missing {ST_KEYS[method]}')
    if list(map(tuple, raw.get('pair_index', []))) != PAIR_INDEX:
        raise ValueError(f'{path}: unexpected tomographic pair ordering')
    expected = (10, ST_WIDTHS[method] // 10)
    if np.asarray(raw[ST_KEYS[method]]).shape != expected:
        raise ValueError(f'{path}: expected {expected} {ST_KEYS[method]}')
    if method in ('sph', 'flat'):
        cfg = raw.get('spherical_config' if method == 'sph' else 'flat_config', {})
        if cfg.get('J_min') != 7:
            raise ValueError(f'{path}: expected J_min=7')
        for name, width in (('S1', 30), ('P00', 30), ('C01', 375), ('C11', 6875)):
            if np.asarray(raw.get(name)).shape != (10, width):
                raise ValueError(f'{path}: expected {name} shape (10,{width})')
    if method == 'flat' and (raw.get('flat_config', {}).get('pooling') != 'healpix' or
                             set(map(int, raw.get('flat_config', {}).get('Lj', {}))) != set(range(7, 13))):
        raise ValueError(f'{path}: unexpected flat pooling or scale set')
    if method != 'flat' and 'cl' not in raw:
        raise ValueError(f'{path}: missing Cl')
    return raw



def measurement_identity(raw, method):
    """Stable configuration identity; excludes realization-dependent timing/data."""
    if method == 'graph':
        config = raw.get('graph_config')
        if not isinstance(config, dict):
            raise ValueError('Graph output lacks graph_config')
        digest = hashlib.sha256(json.dumps(config, sort_keys=True,
                                           default=str).encode()).hexdigest()
        return {'graph_config_sha256': digest}
    if method == 'sph':
        config = raw.get('spherical_config', {})
        return {key: config.get(key) for key in
                ('J_min', 'lmax', 'N', 'mask_fingerprint')}
    config = raw.get('flat_config', {})
    return {'analysis_id': raw.get('analysis_id'),
            'pooling': config.get('pooling'),
            'Lj': {str(k): int(v) for k, v in config.get('Lj', {}).items()}}

def require_complete(catalog):
    missing = {m: int((~catalog[f'{m}_exists']).sum()) for m in PATH_COLUMNS}
    if any(missing.values()):
        raise RuntimeError(f'Incomplete measurement campaign: {missing}')
    return catalog


def catalog_manifest(config, catalog):
    source_root = Path(__file__).resolve().parent.parent
    source_files = ['inference/catalog.py', 'inference/workflow.py',
                    'inference/compression.py', 'inference/sbi.py',
                    'inference/flat.py', 'run_inference.py']
    packages = {}
    for name in ('numpy', 'scipy', 'torch', 'ili-sbi', 'scikit-learn', 'arviz', 'PyYAML'):
        try: packages[name] = version(name)
        except PackageNotFoundError: packages[name] = None
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'],
                                       cwd=source_root, text=True).strip()
    return dict(git_revision=revision, packages=packages,
                config_sha256=sha256(config['_config_path']),
                source_sha256={name: sha256(source_root / name) for name in source_files},queue_sha256=sha256(config['queue_csv']),
                parameters_sha256=sha256(config['parameters_csv']),
                heldout_sha256=sha256(config['heldout_csv']),
                measurement_roots=config['measurement_roots'],
                parameter_names=config['parameter_names'],
                prior=config['prior'], split_seed=config['split_seed'],
                compressor_train_frac=config['compressor_train_frac'],
                compressor_val_frac=config['compressor_val_frac'],
                compression_noise='n0', sbi_noise='n1',
                heldout_noise='n0+n1', spherical_scales='j=7..12',
                flat_scales='j=7..12',
                footprints='existing method-specific saved footprints',
                counts={m: int(catalog[f'{m}_exists'].sum()) for m in PATH_COLUMNS})
