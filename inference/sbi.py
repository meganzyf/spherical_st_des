"""Separate compressor/SBI realizations and hold out TARP test cosmologies.

1. Fit compressors in NN_train.py on a compression-only realization set.
2. prepare_sbi_data(sbi_df, ...) loads NEW measurements and applies those fixed
   compressors (or selects their already-compressed outputs by exact paths).
3. train_sbi_comparison(data, ...) fits an ili NLE ensemble (two MDNs/two MAFs).
4. run_tarp_coverage(models, data, ...) performs only held-out TARP validation.
5. sample_comparison_posteriors(...) caches joint draws; posterior_fom_table()
   and plot_comparison_contours() reuse them for any named comparison.

NN_train's saved DV_comp bundle stores summaries, not compressor weights.
For new raw measurements supply models/scalers/predict_numpy and compressor_dir,
or compression='cca' to apply saved cca_models, or compress_fn(DV)->DV_comp.
No compressor is fitted here. Training/TARP do not automatically run step 5.
Only load trusted pickle-backed .npy files. ili/torch are imported lazily.

References: Gatti et al. 2310.17557, Sec. IV (separate training datasets);
Lemos et al. 2302.03026 (TARP, distinct from Gatti's empirical coverage test).
"""
from pathlib import Path
from types import MethodType
import inspect
import hashlib
import re
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json

# helpers
def _normalize_st_tag(stat_tag):
    tag = str(stat_tag).lower()
    return {'cmbst': 'cmb_sphst', 'cmb_sph': 'cmb_sphst', 'cmb': 'cmb_sphst'}.get(tag, tag)


def _cmb_queue_paths(df, path_column=None):
    """Resolve CMB paths row by row, including mixed train/test queue schemas."""
    candidates = ([path_column] if path_column is not None else
                  ['path_measurement_cmb_sph', 'path_measurement_cmb',
                   'path_measurement', 'path_measurements'])
    output = []
    for i, row in df.iterrows():
        value = next((row[c] for c in candidates
                      if c in row and pd.notna(row[c]) and str(row[c]).strip()), None)
        if value is None:
            raise ValueError(f'CMB queue row {i} needs a measurement path in {candidates}')
        output.append(str(Path(str(value)).expanduser()))
    return np.asarray(output, dtype=str)


def load_model_from_posterior(root, stats):
    import json, pickle
    root = Path(root)
    models = {}
    
    for stat in stats:
        matches = list(root.glob(f'{stat}_*/posterior.pkl'))
        if len(matches) != 1:
            raise ValueError(f'{stat}: expected one posterior.pkl, found {matches}')
        path = matches[0]
        with path.open('rb') as f:
            models[stat] = dict(posterior=pickle.load(f), engine='NLE')
        summary = path.with_name('summary.json')
        if summary.exists():
            models[stat]['summaries'] = json.loads(summary.read_text())

    return models

def _load(value):
    if isinstance(value, (str, Path)):
        value = np.load(value, allow_pickle=True)
        if isinstance(value, np.lib.npyio.NpzFile):
            value.close()
            raise ValueError('Expected a dictionary saved with np.save, not an npz archive')
        value = value.item()
    if not isinstance(value, dict):
        raise TypeError('Expected a dictionary or its .npy path')
    return value


def _as_2d(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError(f'Expected finite (N,D) array; got {x.shape}')
    return x


def _compressed_array(x, n_total, name):
    if isinstance(x, tuple):
        candidates = [v for v in x if hasattr(v, 'shape') and np.ndim(v) > 0 and len(v) == n_total]
        if len(candidates) != 1:
            raise ValueError(f'{name}: ambiguous tuple; provide the array explicitly')
        x = candidates[0]
    x = _as_2d(x)
    if len(x) != n_total:
        raise ValueError(f'{name}: {len(x)} rows, expected {n_total}')
    return x


def _bounds(low, high, ndim):
    low, high = np.asarray(low, float), np.asarray(high, float)
    if low.shape != (ndim,) or high.shape != (ndim,) or not np.isfinite([low, high]).all() or np.any(low >= high):
        raise ValueError('Prior bounds must be finite, ordered, and match theta columns')
    return low, high


def inside_prior_mask(theta, prior_low, prior_high):
    theta = np.asarray(theta)
    if theta.ndim != 2:
        raise ValueError('theta must have shape (N, n_params)')
    low, high = _bounds(prior_low, prior_high, theta.shape[1])
    # Match tensor precision so e.g. float32(0.3) is on a 0.3 boundary.
    if theta.dtype.kind == 'f':
        low, high = low.astype(theta.dtype), high.astype(theta.dtype)
    return np.isfinite(theta).all(axis=1) & ((theta >= low) & (theta <= high)).all(axis=1)


def _canonical_id(value):
    return _cosmo_id(str(value).strip().replace('/', '_'))


def _path_cosmology(path):
    p = Path(str(path))
    run = _canonical_id(p.parent.name)
    if re.fullmatch(r'run\d+', run) and re.fullmatch(r'runs\w+', p.parent.parent.name):
        return f'{p.parent.parent.name}_{run}'
    return run


def _queue_cosmologies(df, path_column):
    """Resolve each row independently after concatenating heterogeneous queues.

    Prefer a nonblank explicit ID, then run_family/run_name, then the path.
    CMB queues may call run_name simulation or simulaton instead.
    A cosmology_id column present only in test_df must not invalidate sbi_df.
    Bare runNNN IDs are qualified by the run family when it is available.
    """
    def text(value):
        return None if value is None or pd.isna(value) else str(value).strip() or None
    ids = []
    for i, row in df.iterrows():
        explicit = text(row.get('cosmology_id')) or text(row.get('cosmology_ids'))
        family = text(row.get('run_family'))
        run = text(row.get('run_name')) or text(row.get('simulation')) or text(row.get('simulaton'))
        if run and run.isdecimal():
            run = f'run{int(run):03d}'
        inferred = (_canonical_id(run if run.startswith(family + '_') else f'{family}_{run}') if family and run else
                    _path_cosmology(row[path_column]))
        cid = _canonical_id(explicit) if explicit else inferred
        if re.fullmatch(r'run\d+', cid):
            if family:
                cid = _canonical_id(f'{family}_{cid}')
            elif inferred.endswith('_' + cid):
                cid = inferred
        if not cid: raise ValueError(f'Cannot determine cosmology ID for queue row {i}')
        ids.append(cid)
    return np.asarray(ids, dtype=str)


def _realization_key(path, cid):
    """Identify NG or DES realizations independently of output root/statistic.

    NG: runsC_run001_r0_n1; DES: *_baryonified_ROT_DELTA_NOISE_DESY6.
    Full-sky CMB: one cmb_kappa observation per cosmology, independent of
    the legacy graphst filename tag, output root, nside or harmonic cutoff.
    Unrecognized layouts retain the exact path rather than inventing a label.
    """
    p = Path(str(path)).expanduser()
    ng = re.search(r'_r(\d+)_n(\d+)$', p.parent.name)
    des = re.search(r'_baryonified_(\d+)_(\d+)_(\d+)_DESY6', p.stem)
    if ng:
        rot, noise = ng.groups(); delta = '0'
    elif des:
        rot, delta, noise = des.groups()
    elif re.search(r'(?:^|_)cmb_?kappa(?:_|$)', p.stem, flags=re.IGNORECASE):
        return f'{cid}/cmb_kappa'
    else:
        return str(p)
    return f'{cid}/r{int(rot)}/d{int(delta)}/n{int(noise)}'


def _frame(value):
    df = pd.read_csv(value) if isinstance(value, (str, Path)) else value.copy()
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError('Supply a nonempty sbi_df/test_df DataFrame or CSV')
    return df.reset_index(drop=True)


def _split_cosmologies(cid, roles, train_frac, val_frac, seed):
    cid = np.asarray(cid); groups = np.unique(cid)
    rng = np.random.default_rng(seed)
    if roles is not None and set(roles) <= {'train', 'val', 'test'}:
        if any(len(set(roles[cid == c])) != 1 for c in groups):
            raise ValueError('sbi_split must be constant within each cosmology')
        indices = {s: np.flatnonzero(roles == s) for s in ('train', 'val', 'test')}
    else:
        fixed_test = roles is not None
        if not 0 < train_frac < 1 or not 0 < val_frac < 1 or train_frac + val_frac >= 1:
            raise ValueError('Require positive train_frac/val_frac with sum < 1')
        test_groups = np.unique(cid[roles == 'test']) if fixed_test else np.array([], dtype=str)
        pool = rng.permutation(groups[~np.isin(groups, test_groups)])
        # With test_df, val_frac is the fraction of the remaining SBI pool.
        nv = max(1, int(np.floor(val_frac * len(pool))))
        nt = len(pool) - nv if fixed_test else int(np.floor(train_frac * len(pool)))
        train, val = pool[:nt], pool[nt:nt + nv]
        test = test_groups if fixed_test else pool[nt + nv:]
        indices = {s: np.flatnonzero(np.isin(cid, g)) for s, g in
                   [('train', train), ('val', val), ('test', test)]}
    if any(not len(ii) for ii in indices.values()):
        raise ValueError('Need nonempty train/val/test sets; add cosmologies or change fractions')
    return {s + '_idx': ii for s, ii in indices.items()} | {'cosmology_ids': cid}


def compress_with_nn(DV, models, scalers, parameter_names, compressor_dir,
                     predict_numpy, *, batch_size=256):
    """Notebook build_compressed_dv, using frozen NN_train models and scaling.

    models[stat][parameter], scalers[stat]['x_mu'/'x_sd'], and
    compressor_dir/stat/scaler_y_PARAMETER.json match the uploaded notebook.
    predict_numpy must evaluate models in eval mode with gradients disabled.
    Batching avoids materializing another full standardized spherical-ST array.
    """
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    result = {}
    for stat, values in DV.items():
        x = _as_2d(values)
        mu, sd = (np.asarray(scalers[stat][k]).ravel() for k in ('x_mu', 'x_sd'))
        if mu.size != x.shape[1] or sd.size != x.shape[1] or not np.isfinite([mu, sd]).all() or np.any(sd <= 0):
            raise ValueError(f'{stat}: frozen input scaler does not match finite raw features')
        cols = []
        for name in parameter_names:
            model = models[stat][name]
            if hasattr(model, 'eval'): model.eval()
            with (Path(compressor_dir) / stat / f'scaler_y_{name}.json').open() as f:
                sy = json.load(f)
            pred = np.concatenate([np.asarray(predict_numpy(model, (x[i:i+batch_size] - mu) / sd)).reshape(-1)
                                   for i in range(0, len(x), batch_size)])
            if len(pred) != len(x):
                raise ValueError(f'{stat}/{name}: expected one prediction per mock')
            cols.append(pred * float(sy['y_sd']) + float(sy['y_mu']))
        result[stat] = _compressed_array(np.column_stack(cols), len(x), stat)
    return result


def _raw_features(values, name):
    """Preserve float64 measurement precision before applying a CCA projection."""
    x = np.asarray(values, dtype=float)
    if x.ndim != 2 or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError(f'{name}: expected finite raw (N,D) features; got {x.shape}')
    return x


def compress_with_cca(DV, cca_models, *, stats=None, batch_size=256):
    """Apply NN_train.compress_cca's saved transform, without any fitting.

    cca_models can be the {stat: model} mapping, a saved bundle, or its .npy
    path. Each model needs x_mu (D,), x_sd (D,), projection (D,K). The saved
    full-width projection ALREADY includes active_features, the internal SVD
    basis, signs, and training component normalization. Do not mask it again.
    p_mu/p_sd and use_sigma8 describe fitting targets, not a transform of X.

    DV[stat] must have the SAME feature subset/order/units used to fit that
    statistic. For S1/S2/etc. construct the original blocks in raw_loader.
    If PCA or other preprocessing occurred BEFORE compress_cca, apply its
    frozen transform first; these CCA fields do not encode an external PCA.
    Output has no parameter-unit rescaling: components are linear mixtures.
    """
    if not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
        raise ValueError('batch_size must be a positive integer')
    fitted = _load(cca_models)
    fitted = fitted.get('cca_models', fitted)
    selected = _select(DV, stats); _select(fitted, selected)
    result = {}; n_rows = None
    for stat in selected:
        x = _raw_features(DV[stat], stat); model = fitted[stat]
        if n_rows is not None and len(x) != n_rows:
            raise ValueError('CCA statistics must share the same mock rows')
        n_rows = len(x)
        missing = {'x_mu', 'x_sd', 'projection'} - set(model)
        if missing: raise ValueError(f'{stat}: missing CCA state {sorted(missing)}')
        mu, sd = (np.asarray(model[k], dtype=float) for k in ('x_mu', 'x_sd'))
        projection = np.asarray(model['projection'], dtype=float)
        d = x.shape[1]
        if mu.shape != (d,) or sd.shape != (d,) or projection.ndim != 2 or projection.shape[0] != d or not projection.shape[1]:
            raise ValueError(f'{stat}: raw feature width {d} does not match saved CCA state; check block selection and preprocessing')
        if not np.isfinite(mu).all() or not np.isfinite(sd).all() or not np.isfinite(projection).all() or np.any(sd <= 0):
            raise ValueError(f'{stat}: CCA means/scales/projection must be finite, with positive scales')
        if 'n_components' in model and model['n_components'] != projection.shape[1]:
            raise ValueError(f'{stat}: n_components disagrees with projection width')
        c = np.empty((len(x), projection.shape[1]), dtype=float)
        for i in range(0, len(x), batch_size):
            c[i:i+batch_size] = ((x[i:i+batch_size] - mu) / sd) @ projection
        if not np.isfinite(c).all(): raise ValueError(f'{stat}: nonfinite CCA output')
        result[stat] = c
    return result


def load_sbi_measurements(df, parameter_names, *, path_column=None, stat_tag='graphst', stats=('cl', 'st')):
    """Load exact graph/spherical/flat/CMB paths in df order; never skip rows.

    Uses notebook flattening: cl[0] contains the tomographic spectra; ST is
    flattened in C order. Read scalar parameters from each queue row first,
    then file metadata. Missing parameters, including S8, raise an error;
    no parameters are derived or substituted.
    flatst reads flat_st from the selected flat file. If Cl is absent, read
    its (binned_cl, bins) tuple from the same row's path_measurement_cl,
    falling back to path_measurement for an original, unmodified run queue.
    Discovery DataFrames must preserve the original path_measurement_cl.
    cmb_sphst (aliases cmbst/cmb_sph/cmb) reads spherical_st (or legacy st)
    with shape (D,) or (1,D). CMB cl=(binned_cl, ell_centres) comes from the
    same file; no tomographic Cl is loaded from other paths. CMB paths may
    use path_measurement_cmb_sph or path_measurement, as in NN_train_new.py.
    For WPH/moments or custom parameter expansion pass a raw_loader instead.
    """
    stat_tag = _normalize_st_tag(stat_tag)
    is_cmb = stat_tag == 'cmb_sphst'
    st_keys = {'graphst': 'graph_st', 'sphst': 'spherical_st', 'flatst': 'flat_st',
               'cmb_sphst': 'spherical_st'}
    if stat_tag not in st_keys:
        raise ValueError('stat_tag must be graphst, sphst, flatst or cmb_sphst (alias cmbst)')
    if is_cmb:
        df = df.copy()
        paths = _cmb_queue_paths(df, path_column)
        path_column = path_column or 'path_measurement_cmb_sph'
        df[path_column] = paths
    elif path_column is None:
        path_column = {'graphst': 'path_measurement', 'sphst': 'path_measurement_sph',
                       'flatst': 'path_measurement_flat'}[stat_tag]
    stats = _select(('cl', 'st', 'cl_st'), stats)
    need_cl = any(s in stats for s in ('cl', 'cl_st'))
    need_st = any(s in stats for s in ('st', 'cl_st'))
    vectors = {s: [] for s in stats}; params = []
    for _, record in df.iterrows():
        path = Path(str(record[path_column])).expanduser()
        raw = _load(path)
        pars = raw.get('sims_pars') or raw.get('sims_parameters') or {}
        row = []
        for key in parameter_names:
            if key in record and pd.notna(record[key]):
                value = record[key]
            elif key in pars:
                value = pars[key]
            else:
                raise KeyError(f'{path}: {key!r} missing from queue row and file parameter metadata')
            if np.size(value) != 1:
                raise ValueError(f'{key}: supply raw_loader for tomographic parameter expansion')
            row.append(float(np.asarray(value).item()))
        params.append(row)
        cl = st = None
        if need_cl:
            cl_raw, cl_path = raw, path
            if stat_tag == 'flatst' and 'cl' not in raw:
                source = next((record[c] for c in ('path_measurement_cl', 'path_measurement')
                               if c in record and pd.notna(record[c]) and str(record[c]).strip()), None)
                if source is None or Path(str(source)).expanduser().resolve() == path.resolve():
                    raise ValueError(
                        f'{path}: flat output has no Cl source. Supply path_measurement_cl '
                        'or the original graph path_measurement. If discovery overwrote it, '
                        'rerun the updated discover_cl_st_files on the original queues.')
                cl_path = Path(str(source)).expanduser()
                flat_id = _realization_key(path, _path_cosmology(path))
                cl_id = _realization_key(cl_path, _path_cosmology(cl_path))
                if flat_id != str(path) and cl_id != str(cl_path) and flat_id != cl_id:
                    raise ValueError(f'Flat/Cl realization mismatch: {path} versus {cl_path}')
                cl_raw = _load(cl_path)
            if 'cl' not in cl_raw:
                if is_cmb:
                    raise KeyError(f'{path}: CMB Cl is absent; use stats=["st"] or save CMB Cl with compute_cl=True')
                raise KeyError(f"{cl_path}: missing 'cl'; available keys: {list(cl_raw)}")
            # Stored Cl is (binned spectra, bins); exclude the bin coordinates.
            cl = (np.asarray(cl_raw['cl'][0]).ravel() if is_cmb else
                  np.concatenate([np.asarray(a).ravel() for a in cl_raw['cl'][0]]))
        if need_st:
            key = 'st' if is_cmb and st_keys[stat_tag] not in raw and 'st' in raw else st_keys[stat_tag]
            values = np.asarray(raw[key])
            if is_cmb and (not values.size or values.ndim not in (1, 2)
                           or (values.ndim == 2 and values.shape[0] != 1)):
                raise ValueError(f'{path}: CMB ST must have shape (D,) or (1,D), got {values.shape}')
            st = values.ravel()
        for s in stats: vectors[s].append({'cl': cl, 'st': st, 'cl_st': None}[s] if s != 'cl_st' else np.concatenate([cl, st]))
    return {s: _raw_features(np.stack(v), s) for s, v in vectors.items()}, _as_2d(params)


def prepare_sbi_data(sbi_df, prior_low, prior_high, *, compression_source,
                     test_df=None, path_column=None, stat_tag='graphst', stats=None,
                     combinations=None, models=None, scalers=None, compressor_dir=None,
                     predict_numpy=None, compress_fn=None, compressed_source=None,
                     compression='nn', cca_models=None,
                     raw_loader=None, train_frac=0.70, val_frac=0.15, seed=42,
                     save_path=None, verbose=True):
    """Prepare a NEW SBI realization pool, with held-out test cosmologies.

    compression_source: original NN_train NN/CCA saved bundle. Its train_idx + val_idx
      identify realizations used to fit/select the compressor. SBI train/val
      may share their cosmologies but must use different realizations. Coverage
      cosmologies are excluded from fitting/selection and SBI train/val.
      compression_source.test_idx may supply untouched coverage mocks.
    sbi_df: DataFrame/CSV with exact measurement paths in path_measurement
      (graph), path_measurement_sph (spherical), path_measurement_flat (flat),
      or explicit path_column. For flatst, Cl comes from the same row's
      path_measurement_cl, or its original graph path_measurement if needed.
      The built-in loader uses its scalar parameter columns (including S8),
      falling back to file metadata only for missing queue values.
      Supply cosmology_id(s), or run_family/run_name, or recognizable run paths.
      Missing/blank explicit IDs fall back row by row, including when only
      test_df has an explicit ID column. run_name is not required for path inference.
      All identifiers must describe the same underlying simulations as the
      compression bundle. Optionally give sbi_split = train/val/test per row.
      cmb_sphst (aliases cmbst/cmb_sph/cmb) uses path_measurement_cmb_sph or
      path_measurement, accepts legacy cl+graphst_cmbkappa filenames, and
      treats each file as one full-sky map. Explicit path_column takes priority.
      Use one row per CMB file; unlike DES mocks, it has no rotation/noise
      realizations to separate compressor-fitting and SBI observations.
    test_df: optional separate coverage queue. Its cosmologies must be absent
      from sbi_df. The remaining SBI pool is split into train/val by cosmology;
      val_frac sets its validation fraction, train_frac is then unused.
    compressed_source: optional NN_train-format bundle already compressed with
      the SAME frozen compressor. Select by exact valid_files paths, disregard
      its original split, and build a new SBI split. Never match by row position.
    compression='cca': use original compression_source['cca_models'], or supply
      cca_models explicitly. No refitting or target rescaling. The saved full
      projection includes NN_train.compress_cca's internal SVD/feature selection.
      External PCA and S1/S2 block selection must be reproduced in raw_loader.
      With flatst, keys cl/st use their own saved Cl/ST CCA models. Set
      stats=['cl', 'st'], combinations={'flat_joint': ['cl', 'st']} to stack
      the separately compressed statistics; no additional compressor is fit.
    Otherwise load raw DV and apply compress_fn(DV), or compress_with_nn(...).
    raw_loader(df, parameter_names)->(DV, params) supports additional statistics.
      Its rows must exactly match df; it must not skip/reorder files or fit models.
    Split membership is set before prior cuts. Missing/nonfinite data fail.
    save_path saves the independent compressed bundle in NN_train's format.
    """
    fit = _bundle(compression_source)
    original = _load(compression_source)
    if compression not in ('nn', 'cca'):
        raise ValueError("compression must be 'nn' or 'cca'")
    cca_state = None
    if compression == 'cca':
        if any(v is not None for v in (models, scalers, compressor_dir, predict_numpy, compress_fn)):
            raise ValueError('CCA branch uses saved cca_models; do not also supply NN arguments/compress_fn')
        if compressed_source is None:
            cca_state = _load(cca_models) if cca_models is not None else original.get('cca_models')
            if cca_state is None: raise ValueError('CCA branch needs cca_models in compression_source or supplied explicitly')
            cca_state = cca_state.get('cca_models', cca_state)
    elif cca_models is not None:
        raise ValueError("Set compression='cca' when supplying cca_models")
    names = fit['param_names']
    df = _frame(sbi_df)
    roles = df['sbi_split'].to_numpy(str) if 'sbi_split' in df else None
    if roles is not None and not set(roles) <= {'train', 'val', 'test'}:
        raise ValueError('sbi_split values must be train/val/test')
    if test_df is not None:
        if roles is not None: raise ValueError('Use either sbi_split or test_df')
        td = _frame(test_df)
        roles = np.array(['pool'] * len(df) + ['test'] * len(td))
        df = pd.concat([df, td], ignore_index=True)
    stat_tag = _normalize_st_tag(stat_tag)
    path_columns = {'graphst': 'path_measurement', 'sphst': 'path_measurement_sph',
                    'flatst': 'path_measurement_flat',
                    'cmb_sphst': 'path_measurement_cmb_sph'}
    if path_column is None and stat_tag not in path_columns:
        raise ValueError('stat_tag must be graphst, sphst, flatst or cmb_sphst (alias cmbst), or supply path_column')
    column = path_column or path_columns[stat_tag]
    if stat_tag == 'cmb_sphst':
        df[column] = _cmb_queue_paths(df, path_column)
    if column not in df or df[column].isna().any() or df[column].astype(str).str.strip().eq('').any():
        raise ValueError(f'Every queue row needs {column}')
    paths = np.array([str(Path(str(p)).expanduser()) for p in df[column]])
    if len(set(paths)) != len(paths): raise ValueError('Duplicate measurement paths in queues')
    df[column] = paths
    cid = _queue_cosmologies(df, column)
    # Resolve old notebook IDs such as run001 using their saved full file paths.
    fit_cid = [_canonical_id(c) for c in fit['cosmology_ids']]
    if 'valid_files' in original:
        for i, p in enumerate(original['valid_files']):
            if re.fullmatch(r'run\d+', fit_cid[i]): fit_cid[i] = _path_cosmology(p)
    elif any(re.fullmatch(r'run\d+', c) for c in fit_cid):
        raise ValueError('Bare run IDs need compression_source.valid_files to resolve run families')
    fit_cid = np.asarray(fit_cid, dtype=str)
    used = np.union1d(fit['raw']['train'], fit['raw']['val'])
    if roles is not None and test_df is not None:
        if set(cid[roles == 'pool']) & set(cid[roles == 'test']):
            raise ValueError('sbi_df and test_df share underlying cosmologies')
    new_split = _split_cosmologies(cid, roles, train_frac, val_frac, seed)
    overlap = np.intersect1d(cid[new_split['test_idx']], fit_cid[used])
    if len(overlap):
        raise ValueError(f'Test cosmologies used for compressor fitting/selection: {overlap[:10].tolist()}')
    # Same cosmology is allowed between compressor and SBI training; the same
    # rotation/noise realization is not. Compare identities before prior cuts.
    fit_paths = original.get('valid_files')
    if fit_paths is not None:
        fitted_paths = {str(Path(str(fit_paths[i])).expanduser()) for i in used}
        if fitted_paths & set(paths): raise ValueError('SBI/coverage paths overlap compressor train/val realizations')
        fitted_keys = {_realization_key(fit_paths[i], fit_cid[i]) for i in used}
        shared = fitted_keys & {_realization_key(p, c) for p, c in zip(paths, cid)}
        if shared:
            raise ValueError(f'SBI/coverage reuses compressor train/val realizations: {sorted(shared)[:5]}')
    elif np.intersect1d(cid, fit_cid[used]).size:
        raise ValueError('Shared compression/SBI cosmologies require compression_source.valid_files to verify distinct realizations')
    if compressed_source is not None:
        if compress_fn is not None or models is not None or raw_loader is not None:
            raise ValueError('Choose compressed_source OR raw loading/compression')
        saved = _load(compressed_source)
        if list(saved.get('parameter_names', [])) != names or 'valid_files' not in saved:
            raise ValueError('compressed_source needs matching parameter_names and exact valid_files')
        sp = [str(Path(str(p)).expanduser()) for p in saved['valid_files']]
        if len(set(sp)) != len(sp): raise ValueError('compressed_source paths must be unique')
        lookup = {p: i for i, p in enumerate(sp)}
        missing = [p for p in paths if p not in lookup]
        if missing: raise ValueError(f'{len(missing)} SBI files absent from compressed_source: {missing[:2]}')
        order = np.array([lookup[p] for p in paths]); P = _as_2d(saved['params'])[order]
        DV_comp = {s: _compressed_array(v, len(sp), s)[order] for s, v in saved['DV_comp'].items()}
    else:
        selected = stats if stats is not None else list(cca_state) if cca_state is not None else list(models) if models is not None else ('cl', 'st')
        DV, P = (raw_loader(df, names) if raw_loader else
                 load_sbi_measurements(df, names, path_column=column, stat_tag=stat_tag, stats=selected))
        P = _as_2d(P)
        DV = {s: _raw_features(v, s) for s, v in DV.items()}
        if any(len(v) != len(df) for v in DV.values()): raise ValueError('Raw loader rows must exactly match the queue')
        if compression == 'cca':
            DV_comp = compress_with_cca(DV, cca_state, stats=stats)
        elif compress_fn is not None:
            if models is not None: raise ValueError('Choose compress_fn OR NN models')
            DV_comp = compress_fn(DV)
        else:
            if any(v is None for v in (models, scalers, compressor_dir, predict_numpy)):
                raise ValueError('New SBI mocks need compress_fn or models/scalers/compressor_dir/predict_numpy; DV_comp alone has no weights')
            DV_comp = compress_with_nn(DV, models, scalers, names, compressor_dir, predict_numpy)
    if P.shape != (len(df), len(names)): raise ValueError('Loader returned misaligned params or wrong parameter columns')
    DV_comp = {s: _compressed_array(v, len(df), s) for s, v in DV_comp.items()}
    for s in _select(DV_comp, stats):
        if s not in fit['DV_comp'] or DV_comp[s].shape[1] != fit['DV_comp'][s].shape[1]:
            raise ValueError(f'{s}: compressed dimensions differ from compression_source; use the same frozen compressor')
    bundle = dict(DV_comp=DV_comp, params=P, parameter_names=names, valid_files=paths, **new_split)
    if compression == 'cca':
        bundle['compression_method'] = 'cca'
        if cca_state is not None:
            bundle['cca_models'] = {s: cca_state[s] for s in DV_comp}
    data = _prepare_compressed_data(bundle, prior_low, prior_high, stats=stats,
                                    combinations=combinations, verbose=verbose)
    data['compressed_bundle'] = bundle
    data['compression_fit_cosmologies'] = np.unique(fit_cid[used])
    data['cosmology_ids'] = {s: cid[ii] for s, ii in data['indices'].items()}
    if save_path is not None:
        bundle['compression_fit_cosmologies'] = data['compression_fit_cosmologies']
        path = Path(save_path); path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('wb') as f: np.save(f, bundle, allow_pickle=True)
    return data


def _select(available, stats):
    stats = list(available) if stats is None else [stats] if isinstance(stats, str) else list(stats)
    if not stats or len(set(stats)) != len(stats) or any(s not in available for s in stats):
        raise ValueError(f'Choose unique nonempty statistics from {list(available)}; got {stats}')
    return stats


def _indices(x, n, name):
    a = np.asarray(x)
    if a.ndim != 1 or a.dtype.kind not in 'iu' or len(set(a.tolist())) != len(a) or np.any((a < 0) | (a >= n)):
        raise ValueError(f'{name}: expected unique integer indices in [0,{n})')
    return a.astype(int)


def _cosmo_id(x):
    return re.sub(r'_r\d+_n\d+$', '', str(x))


def _bundle(source, params=None, split=None, param_names=None, mock_ids=None, cosmology_ids=None):
    b = _load(source)
    wrapped = 'DV_comp' in b
    vectors = b['DV_comp'] if wrapped else b
    params = params if params is not None else b.get('params') if wrapped else None
    if params is None:
        raise ValueError('Missing params: pass a saved bundle with params, or supply params explicitly')
    P = _as_2d(params)
    vectors = {str(k): _compressed_array(v, len(P), str(k)) for k,v in vectors.items()}
    if not vectors:
        raise ValueError('No compressed statistics')
    split = split if split is not None else b.get('split', b) if wrapped else None
    if not isinstance(split, dict):
        raise ValueError('Supply the saved train/val/test split dictionary')
    raw = {s: _indices(split[s+'_idx'], len(P), s) for s in ('train','val','test')}
    used = np.concatenate(list(raw.values()))
    if len(np.unique(used)) != len(used):
        raise ValueError('Overlapping train/validation/test rows')
    names = param_names if param_names is not None else b.get('parameter_names', b.get('param_names', b.get('parameters_keys'))) if wrapped else None
    if names is None:
        raise ValueError('Save parameter_names or supply param_names in params column order')
    names = list(names)
    if len(names) != P.shape[1] or len(set(names)) != len(names):
        raise ValueError('param_names must uniquely label every params column')
    paths = None
    if wrapped and 'valid_files' in b:
        files = np.asarray(b['valid_files'], dtype=str)
        if files.shape != (len(P),) or any(not p.strip() for p in files):
            raise ValueError('valid_files must contain one nonempty path per params row')
        paths = [Path(p).expanduser() for p in files]
    ids = mock_ids if mock_ids is not None else b.get('mock_ids', split.get('mock_ids')) if wrapped else split.get('mock_ids')
    if ids is None and paths is not None:
        # A realization ID must retain _rN_nM and all directory components.
        # Cosmology IDs intentionally remove these suffixes; mock IDs must not.
        ids = [str(p) for p in paths]
        unique, counts = np.unique(ids, return_counts=True)
        if np.any(counts > 1):
            duplicates = unique[counts > 1][:3].tolist()
            raise ValueError(f'Duplicate valid_files paths: {duplicates}. Correct repeated rows; if one file contains several realizations, save explicit unique mock_ids.')
    if ids is not None:
        ids = np.asarray(ids, dtype=str)
        if ids.shape != (len(P),):
            raise ValueError(f'mock_ids must have shape ({len(P)},), got {ids.shape}')
        unique, counts = np.unique(ids, return_counts=True)
        if np.any(counts > 1) or np.any(np.char.strip(ids) == ''):
            raise ValueError(f'mock_ids must be nonempty and unique, one per realization; duplicates: {unique[counts > 1][:3].tolist()}')
    cid = cosmology_ids if cosmology_ids is not None else split.get('cosmology_ids')
    if cid is None and wrapped:
        cid = b.get('cosmology_ids')
    if cid is None and paths is not None:
        cid = [_path_cosmology(p) for p in paths]
    if cid is None and ids is not None:
        cid = [_cosmo_id(x) for x in ids]
    if cid is None:
        raise ValueError('Supply cosmology_ids to check leakage between splits')
    cid = np.asarray(cid, dtype=str)
    if cid.shape != (len(P),):
        raise ValueError('cosmology_ids must have one entry per row')
    groups = {s:set(cid[ii]) for s,ii in raw.items()}
    if any(groups[a] & groups[b] for a,b in [('train','val'),('train','test'),('val','test')]):
        raise ValueError('Cosmology leakage between train/validation/test')
    return dict(DV_comp=vectors, params=P, raw=raw, param_names=names, mock_ids=ids, cosmology_ids=cid)


def save_compressed_bundle(path, DV_comp, params, split, param_names, *, valid_files=None, mock_ids=None):
    """Save compressed summaries in the flat, self-contained notebook format."""
    bundle = dict(DV_comp=DV_comp, params=params, parameter_names=list(param_names))
    bundle.update({key: split[key] for key in ('train_idx', 'val_idx', 'test_idx', 'cosmology_ids')})
    if mock_ids is not None:
        bundle['mock_ids'] = mock_ids
    if valid_files is not None:
        bundle['valid_files'] = [str(p) for p in valid_files]
    _bundle(bundle)
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('wb') as f:
        np.save(f, bundle, allow_pickle=True)
    return path


def _prepare_compressed_data(source, prior_low, prior_high, *, stats=None,
                             combinations=None, verbose=True):
    """Prepare (N,D) summaries from an already independent SBI bundle.

    No tomography or measurement-name assumptions are made. The supplied
    split must be appropriate for SBI; this function cannot establish that
    its maps were excluded from compressor fitting. prepare_sbi_data checks
    that separation when given the original compressor-fitting bundle.
    """
    b = _bundle(source)
    X = {s: b['DV_comp'][s] for s in _select(b['DV_comp'], stats)}
    for name, members in (combinations or {}).items():
        if name in X:
            raise ValueError(f'Combination overwrites existing statistic {name}')
        members=_select(X,members); X[name]=np.hstack([X[s] for s in members])
    low,high=_bounds(prior_low,prior_high,b['params'].shape[1])
    keep=inside_prior_mask(b['params'],low,high)
    indices={s:ii[keep[ii]] for s,ii in b['raw'].items()}
    if any(not len(ii) for ii in indices.values()):
        raise ValueError('Empty train/val/test set after prior cuts')
    ids=b['mock_ids']
    data=dict(indices=indices, raw_indices=b['raw'],
              excluded_idx=np.setdiff1d(np.arange(len(keep)),np.concatenate(list(b['raw'].values()))),
              prior_excluded_idx=np.flatnonzero(~keep),
              theta={s:b['params'][ii] for s,ii in indices.items()},
              x={name:{s:x[ii] for s,ii in indices.items()} for name,x in X.items()},
              cosmologies={s:np.unique(b['cosmology_ids'][ii]) for s,ii in indices.items()},
              cosmology_ids={s:b['cosmology_ids'][ii] for s,ii in indices.items()},
              param_names=tuple(b['param_names']),prior_low=low,prior_high=high,
              mock_ids=None if ids is None else {s:ids[ii] for s,ii in indices.items()})
    if verbose:
        for s,ii in indices.items():
            print(f'{s}: {len(b["raw"][s])} raw -> {len(ii)} inside prior; {len(data["cosmologies"][s])} cosmologies')
        print('Compressed dimensions:',{s:x['train'].shape[1] for s,x in data['x'].items()})
    return data


def stack_sbi_statistics(data, stats=('cl', 'st'), name='cl+st', *, overwrite=False, verbose=True):
    """Stack any ordered list of prepared statistics into data['x'][name].

    Each statistic must already belong to this data object, with identical
    mock ordering. Widths may differ: the output width is their sum. Columns
    follow the input stats order for every split (train, val, test).
    Mutates and returns the same data; theta, IDs and indices are preserved.
    The new custom name works with training, diagnostics and TARP unchanged.
    overwrite=True replaces an existing output, after all splits validate.

    Examples (three compressed columns per input statistic):
        stack_sbi_statistics(data_graph, ['cl', 'st'], 'graph_joint')  # 6D
        stack_sbi_statistics(data_sph, ['s1', 'p00', 'C01', 'C11'], 'sph_joint')  # 12D
    Names are case-sensitive and must match data['x']. This stacks compressed
    vectors without fitting an additional compressor. It updates data in
    memory; writing the dictionary to disk is a separate operation.
    """
    members = _select(data['x'], stats)
    if not isinstance(name, str) or not name.strip() or name in members:
        raise ValueError('Choose a nonempty output name distinct from the input statistics')
    if name in data['x'] and not overwrite:
        raise ValueError(f'{name} already exists; use overwrite=True to rebuild it')
    if not data['theta']:
        raise ValueError('Prepared data must contain theta splits')
    stacked, dimensions = {}, None
    for subset, theta in data['theta'].items():
        missing = [s for s in members if subset not in data['x'][s]]
        if missing: raise ValueError(f'{subset}: missing summary split for {missing}')
        arrays = [_as_2d(data['x'][s][subset]) for s in members]
        if any(len(x) != len(theta) for x in arrays):
            raise ValueError(f'{subset}: summary row counts must match theta')
        widths = tuple(x.shape[1] for x in arrays)
        if dimensions is not None and widths != dimensions:
            raise ValueError('Summary dimensions differ between splits')
        dimensions = widths
        stacked[subset] = np.concatenate(arrays, axis=1)
    data['x'][name] = stacked
    if verbose:
        print(f'{name}: {" + ".join(map(str, dimensions))} = {sum(dimensions)} compressed dimensions')
    return data


# Backwards-compatible name used by existing notebooks and preparation code.
stack_sbi_summaries = stack_sbi_statistics


def make_spherical_loader(cca_models, pca_models=None, path_column=None, *,
                          stats=None, stat_tag='sphst', tomo=(0, 1, 2, 3),
                          block_sizes=None):
    """Load ordered spherical/CMB blocks and apply frozen PCA before CCA.

    CMB accepts native (D,)/(1,D) blocks or a packed spherical_st/legacy st
    vector. Packed blocks default to widths 30/30/375/6875; override
    block_sizes when the measurement configuration changes. Tomographic
    blocks retain the DUCC pair order. Cl always excludes bin coordinates
    and bypasses PCA. Returns raw_loader(df, parameter_names) for LTU.
    """
    tag = _normalize_st_tag(stat_tag)
    if tag not in ('sphst', 'cmb_sphst'):
        raise ValueError('Use stat_tag="sphst" or "cmbst"')
    is_cmb = tag == 'cmb_sphst'
    names = ('S1', 'P00', 'C01', 'C11')
    selected = _select((*names, 'cl'), names if stats is None else stats)
    _select(cca_models, selected)
    pca = {} if pca_models is None else pca_models
    if not isinstance(pca, dict):
        raise TypeError('pca_models must map statistics to fitted transforms')
    sizes = dict(zip(names, (30, 30, 375, 6875))) if block_sizes is None else dict(block_sizes)
    if set(sizes) != set(names) or any(not isinstance(v, (int, np.integer)) or v < 1 for v in sizes.values()):
        raise ValueError(f'block_sizes must give positive integer widths for {names}')
    pairs = [(i, j) for i in tomo for j in tomo if j >= i] if not is_cmb else None
    n_pairs = 1 if is_cmb else len(pairs)
    column = path_column or ('path_measurement_cmb_sph' if is_cmb else 'path_measurement_sph')

    def raw_loader(df, parameter_names):
        df = _frame(df)
        if is_cmb:
            df[column] = _cmb_queue_paths(df, path_column)
        if column not in df or df[column].isna().any():
            raise ValueError(f'Every queue row needs {column}')
        vectors, parameters = {s: [] for s in selected}, []
        for _, record in df.iterrows():
            path = Path(str(record[column])).expanduser()
            raw = _load(path)
            metadata = raw.get('sims_pars') or raw.get('sims_parameters') or {}
            if not isinstance(metadata, dict):
                raise TypeError(f'{path}: parameter metadata must be a dictionary')
            if not is_cmb and 'pair_index' in raw and [tuple(p) for p in raw['pair_index']] != pairs:
                raise ValueError(f'{path}: unexpected tomographic-pair order')

            def scalar(key, optional=False):
                value = record.get(key)
                if value is None or (np.size(value) == 1 and pd.isna(np.asarray(value).item())):
                    value = metadata.get(key)
                if value is None or (np.size(value) == 1 and pd.isna(np.asarray(value).item())):
                    if optional: return None
                    raise ValueError(f'{path}: missing parameter {key!r}')
                if np.size(value) != 1 or not np.isfinite(float(np.asarray(value).item())):
                    raise ValueError(f'{path}: invalid scalar parameter {key!r}')
                return float(np.asarray(value).item())

            row = []
            for key in parameter_names:
                value = scalar(key, optional=(key == 'S8'))
                if value is None:
                    om = scalar('Omega_m')
                    if om <= 0: raise ValueError(f'{path}: Omega_m must be positive to derive S8')
                    value = scalar('sigma_8') * np.sqrt(om / 0.3)
                row.append(value)
            parameters.append(row)
            packed = None
            for stat in selected:
                if stat == 'cl':
                    if 'cl' not in raw: raise KeyError(f'{path}: missing CMB Cl' if is_cmb else f'{path}: missing Cl')
                    values = raw['cl'][0]
                    block = (np.asarray(values, float).ravel() if is_cmb else
                             np.concatenate([np.asarray(a, float).ravel() for a in values]))
                elif stat in raw:
                    block = np.asarray(raw[stat], float)
                    valid = (block.ndim == 1 or (block.ndim == 2 and block.shape[0] == 1)) if is_cmb else (
                        block.ndim == 2 and block.shape[0] == n_pairs)
                    if not valid: raise ValueError(f'{path}: invalid {stat} block shape {block.shape}')
                    block = block.ravel()
                else:
                    if packed is None:
                        key = 'spherical_st' if 'spherical_st' in raw else 'st'
                        if key not in raw: raise KeyError(f'{path}: missing {stat} and packed spherical_st/st')
                        packed = np.asarray(raw[key], float)
                        width = sum(sizes.values())
                        if packed.shape not in ((n_pairs * width,), (n_pairs, width)):
                            raise ValueError(f'{path}: packed ST shape {packed.shape}; expected {(n_pairs, width)} or {(n_pairs * width,)}')
                        packed = packed.reshape(n_pairs, width)
                    start = sum(sizes[s] for s in names[:names.index(stat)])
                    block = packed[:, start:start + sizes[stat]].ravel()
                if not block.size or not np.isfinite(block).all():
                    raise ValueError(f'{path}: empty or nonfinite {stat} features')
                vector = block.reshape(1, -1)
                if stat != 'cl' and stat in pca:
                    vector = np.asarray(pca[stat].transform(vector), float)
                expected = np.asarray(cca_models[stat]['x_mu']).size
                if vector.shape != (1, expected) or not np.isfinite(vector).all():
                    hint = 'Cl uses raw features -> CCA only.' if stat == 'cl' else 'Check block selection and supply the original frozen PCA if used.'
                    raise ValueError(f'{path}: {stat} shape {vector.shape}; CCA expects (1, {expected}). {hint}')
                vectors[stat].append(vector[0])
        return {s: np.stack(v) for s, v in vectors.items()}, np.asarray(parameters, float)
    return raw_loader


def attach_cl_data(data, cl_data, *, atol=1e-7, rtol=1e-6):
    """Align compressed Cl by realization within each WL or CMB ST split."""
    names, other = list(data['param_names']), list(cl_data['param_names'])
    if set(names) != set(other): raise ValueError('ST and Cl inference parameter sets differ')
    order = [other.index(p) for p in names]
    for key in ('prior_low', 'prior_high'):
        if not np.allclose(data[key], np.asarray(cl_data[key])[order], rtol=0, atol=atol):
            raise ValueError(f'ST and Cl {key} differ')
    aligned = {}
    for subset in data['theta']:
        keys, cl_keys = _comparison_keys(data, subset), _comparison_keys(cl_data, subset)
        if set(keys) != set(cl_keys):
            raise ValueError(f'{subset}: ST/Cl realizations or split membership differ')
        lookup = {key: i for i, key in enumerate(cl_keys)}
        rows = np.array([lookup[key] for key in keys], int)
        if not np.allclose(data['theta'][subset], cl_data['theta'][subset][rows][:, order], rtol=rtol, atol=atol):
            raise ValueError(f'{subset}: matched ST/Cl truth parameters differ')
        aligned[subset] = _as_2d(cl_data['x']['cl'][subset])[rows]
    data['x']['cl'] = aligned
    return data


def validate_graph_cl_compatibility(data, graph_data, *, atol=1e-7, rtol=1e-6):
    """Check matching splits, priors, truths and Cl inputs before NLE reuse.

    The historical name also supports an existing CMB Cl dataset. Full-sky
    CMB maps and WL rotation/noise realizations are distinct observations.
    """
    aligned = attach_cl_data(dict(data, x=dict(data['x'])), graph_data, atol=atol, rtol=rtol)
    for subset in data['theta']:
        x, y = np.asarray(data['x']['cl'][subset]), aligned['x']['cl'][subset]
        if x.shape != y.shape or not np.allclose(x, y, atol=atol, rtol=rtol):
            raise ValueError(f'Cannot reuse Cl NLE: {subset} compressed Cl inputs differ')
    return True


def prepare_spherical_sbi_data(
    compressed_dv, *, sbi_csv='/pscratch/sd/m/mzhao2/ng_nn_sbi/sbi_train.csv',
    heldout_csv, prior_low, prior_high, cl_compression_source_path=None,
    pca_source_path=None, stats=None, path_column=None, cl_path_column=None,
    graph_cl_data=None, seed=42, train_frac=0.70, val_frac=0.15, verbose=True,
    stat_tag='sphst', tomo=(0, 1, 2, 3), block_sizes=None,
):
    """Apply frozen per-block PCA -> CCA to new WL/CMB SBI/held-out queues.

    compressed_dv is the original compressor-fitting bundle (dict or .npy),
    including cca_models, DV_comp, params, parameter names and saved splits.
    Queue arguments accept CSV paths or DataFrames. Parameter order follows
    the bundle. No compressor is fitted; existing overlap checks apply.

    Set stat_tag='cmbst' for a single full-sky map per cosmology. CMB paths
    follow prepare_sbi_data's column fallbacks. CMB Cl defaults to that same
    file and, if available, this bundle's own cca_models['cl']; never WL Cl.
    WL Cl defaults to path_measurement and requires its separate Cl bundle.
    Explicit path columns take priority. Cl bypasses every PCA transform.

    Statistic names remain S1/P00/C01/C11, sph_joint and sph_joint_cl for
    both geometries; standalone cl is also accepted. Joints concatenate
    compressed blocks. Intermediate members remain available in data['x'].
    graph_cl_data may verify an existing Cl NLE's inputs; for cmbst this
    must be the matching CMB Cl dataset. Return uses LTU's usual data schema.
    """
    tag = _normalize_st_tag(stat_tag)
    if tag not in ('sphst', 'cmb_sphst'):
        raise ValueError('Use stat_tag="sphst" or "cmbst"')
    is_cmb = tag == 'cmb_sphst'
    blocks = ['S1', 'P00', 'C01', 'C11']
    bundle = _load(compressed_dv)
    fit = _bundle(bundle)
    low, high = _bounds(prior_low, prior_high, len(fit['param_names']))
    cl_source = cl_compression_source_path
    if (is_cmb and cl_source is None and isinstance(bundle.get('cca_models'), dict)
            and 'cl' in bundle['cca_models'] and 'cl' in bundle['DV_comp']):
        cl_source = bundle
    defaults = blocks + ['sph_joint'] + (['sph_joint_cl'] if cl_source is not None else [])
    chosen = _select(blocks + ['cl', 'sph_joint', 'sph_joint_cl'], defaults if stats is None else stats)
    need_cl = 'cl' in chosen or 'sph_joint_cl' in chosen
    need_joint = 'sph_joint' in chosen or 'sph_joint_cl' in chosen
    selected = blocks if need_joint else [s for s in blocks if s in chosen]
    if need_cl and cl_source is None:
        raise ValueError('Cl requires cl_compression_source_path or a CMB bundle containing frozen Cl CCA')
    if graph_cl_data is not None and not need_cl:
        raise ValueError('graph_cl_data requires cl or sph_joint_cl in stats')
    cca = bundle.get('cca_models', {})
    if not isinstance(cca, dict): raise TypeError('cca_models must be a dictionary')
    for s in selected:
        if s not in cca or s not in bundle['DV_comp']:
            raise KeyError(f'Compression bundle needs cca_models and DV_comp for {s!r}')
    pca = bundle.get('pca_models', {})
    if pca_source_path is not None:
        saved = _load(pca_source_path)
        pca = saved.get('pca_models', saved)
    sbi_df, test_df = _frame(sbi_csv), _frame(heldout_csv)
    column = path_column or ('path_measurement_cmb_sph' if is_cmb else 'path_measurement_sph')
    if is_cmb:
        for df in (sbi_df, test_df): df[column] = _cmb_queue_paths(df, path_column)
    common = dict(seed=seed, train_frac=train_frac, val_frac=val_frac, verbose=verbose)
    data = None
    if selected:
        if verbose: print('Preparing ST with frozen PCA/CCA...', flush=True)
        data = prepare_sbi_data(
            sbi_df, low, high, compression_source=bundle, compression='cca',
            stat_tag=tag, stats=selected, path_column=column, test_df=test_df,
            raw_loader=make_spherical_loader(cca, pca, column, stats=selected,
                stat_tag=tag, tomo=tomo, block_sizes=block_sizes), **common)
        if pca:
            data['compressed_bundle']['pca_models'] = {s: pca[s] for s in selected if s in pca}
        if need_joint: stack_sbi_statistics(data, blocks, name='sph_joint', verbose=verbose)
    if need_cl:
        cl_bundle = _load(cl_source)
        if _bundle(cl_bundle)['param_names'] != fit['param_names']:
            raise ValueError('ST and Cl compression sources must use the same parameter order')
        cl_models = cl_bundle.get('cca_models', {})
        if not isinstance(cl_models, dict) or 'cl' not in cl_models or 'cl' not in cl_bundle.get('DV_comp', {}):
            raise ValueError('Cl source needs frozen cca_models[cl] and DV_comp[cl]')
        cl_column = cl_path_column or (column if is_cmb else 'path_measurement')
        if verbose: print('Preparing Cl with frozen CCA (no PCA)...', flush=True)
        cl_data = prepare_sbi_data(
            sbi_df, low, high, compression_source=cl_bundle, compression='cca',
            stat_tag=tag if is_cmb else 'graphst', stats=['cl'],
            path_column=cl_column, test_df=test_df,
            raw_loader=make_spherical_loader(cl_models, path_column=cl_column,
                stats=['cl'], stat_tag=tag, tomo=tomo), **common)
        data = cl_data if data is None else attach_cl_data(data, cl_data)
        if 'sph_joint_cl' in chosen:
            stack_sbi_statistics(data, ['sph_joint', 'cl'], name='sph_joint_cl', verbose=verbose)
        if graph_cl_data is not None:
            validate_graph_cl_compatibility(data, graph_cl_data)
            if verbose: print('Verified Cl matches existing Cl NLE inputs.', flush=True)
    return data


def _fixed_validation(runner, n_train, n_val):
    """Enforce prepared indices at sbi's dataloader boundary (ili uses random splits).

    Isolated per runner/model, with a signature guard: no global monkeypatch.
    sbi versions without get_dataloaders(resume_training=...) fail explicitly.
    """
    if not callable(getattr(runner,'_setup_engine',None)):
        raise RuntimeError('Installed ili lacks _setup_engine; the fixed-validation adapter needs updating')
    runner._fixed_validation_calls=0
    original_setup=runner._setup_engine
    def setup(self, net):
        model=original_setup(net)
        original=getattr(model,'get_dataloaders',None)
        if not callable(original):
            raise RuntimeError('Installed sbi lacks get_dataloaders; the fixed-validation adapter needs updating')
        sig=inspect.signature(original)
        if 'resume_training' not in sig.parameters:
            raise RuntimeError('Installed sbi lacks the fixed-validation adapter API; check its version')
        def get_loaders(this,*args,**kwargs):
            import torch
            runner._fixed_validation_calls+=1
            bound=sig.bind(*args,**kwargs)
            bound.arguments['resume_training']=True
            this.train_indices=torch.arange(n_train)
            this.val_indices=torch.arange(n_train,n_train+n_val)
            #return original(*bound.args,**bound.kwargs)
            from torch.utils.data import DataLoader, Subset

            train_loader, old_val_loader = original(*bound.args, **bound.kwargs)
            val_loader = DataLoader(
                Subset(old_val_loader.dataset, this.val_indices.tolist()),
                batch_size=n_val, shuffle=False, drop_last=False,
            )
            assert len(val_loader) == 1 and len(val_loader.dataset) == n_val
            phase = "initialization" if getattr(this, "_neural_net", None) is None else "training"
            print(f"{phase}: train batch={train_loader.batch_size}; "
                  f"requested={runner.train_args.get('training_batch_size')}; "
                  f"validation={n_val} in one batch")
            return train_loader, val_loader
        model.get_dataloaders=MethodType(get_loaders,model)
        return model
    runner._setup_engine=MethodType(setup,runner)


def gatti_nde_configs():
    """DES Y3 ensemble sizes/widths in LtU's native sbi architectures.

    Gatti used pyDELFI with two hidden layers per MDN/MADE. LtU's standard
    sbi factory controls width, components and transforms, not hidden depth;
    this reproduces the ensemble recipe, not the exact pyDELFI networks.
    """
    return [dict(model='mdn', hidden_features=30, num_components=k) for k in (2, 3)] + [
        dict(model='maf', hidden_features=50, num_transforms=k) for k in (2, 3)]


def _nde_configs(configs, model, n_ensemble, hidden_features, num_transforms, num_components):
    if isinstance(configs, str):
        if configs.lower() != 'gatti': raise ValueError("nde_configs string must be 'gatti'")
        configs = gatti_nde_configs()
    elif configs is None:
        if not isinstance(n_ensemble, (int, np.integer)) or n_ensemble < 1:
            raise ValueError('n_ensemble must be a positive integer')
        model = model.lower()
        configs = [dict(model=model, hidden_features=hidden_features, **(
            dict(num_components=num_components) if model == 'mdn' else
            dict(num_transforms=num_transforms))) for _ in range(n_ensemble)]
    if not isinstance(configs, (list, tuple)) or not configs:
        raise ValueError('nde_configs must be a nonempty list of model dictionaries')
    output = []
    for spec in configs:
        spec = dict(spec); name = str(spec.get('model', '')).lower(); spec['model'] = name
        allowed = {'model', 'hidden_features', 'num_components' if name == 'mdn' else 'num_transforms'}
        if name not in ('mdn', 'maf', 'nsf', 'made') or set(spec) - allowed:
            raise ValueError(f'Unsupported LtU NDE configuration: {spec}')
        for key, value in spec.items():
            if key != 'model' and (not isinstance(value, (int, np.integer)) or value < 1):
                raise ValueError(f'{key} must be a positive integer')
        output.append(spec)
    return output


def train_one_nle(x_train,theta_train,prior_low,prior_high,*, device=None,
                  n_ensemble=2,hidden_features=50,num_transforms=5,batch_size=32,
                  learning_rate=5e-5,stop_after_epochs=30,seed=42,out_dir=None,
                  x_val=None,theta_val=None,engine='NLE',model='maf',train_args=None,
                  nde_configs=None,num_components=3):
    """LtU InferenceRunner training; NLE default, optionally NPE.

    Direct calls without x_val use ili's internal random validation split.
    train_nle_comparison always supplies the prepared validation data.
    nde_configs='gatti' selects two MDNs/two MAFs; a list permits custom models.
    With explicit configs, n_ensemble/model/width arguments are superseded.
    LtU builds the ensemble and weights it using validation log probabilities.
    """
    import torch
    import ili
    from ili.dataloaders import NumpyLoader
    from ili.inference import InferenceRunner
    device=device or ('cuda' if torch.cuda.is_available() else 'cpu')
    engine=engine.upper()
    if engine not in ('NLE','NPE'):
        raise ValueError('engine must be NLE or NPE')
    x_train,theta_train=_as_2d(x_train),_as_2d(theta_train)
    if len(x_train)!=len(theta_train) or not len(x_train):
        raise ValueError('Training arrays must have equal nonzero row counts')
    low,high=_bounds(prior_low,prior_high,theta_train.shape[1])
    if not inside_prior_mask(theta_train,low,high).all():
        raise ValueError('Training theta outside prior; apply cuts during preparation')
    if (x_val is None)!=(theta_val is None):
        raise ValueError('Supply both x_val and theta_val')
    n_train=len(x_train); n_val=0
    if x_val is not None:
        x_val,theta_val=_as_2d(x_val),_as_2d(theta_val); n_val=len(x_val)
        if not n_val or n_val!=len(theta_val) or x_val.shape[1]!=x_train.shape[1] or theta_val.shape[1]!=theta_train.shape[1]:
            raise ValueError('Validation dimensions do not match training')
        if not inside_prior_mask(theta_val,low,high).all():
            raise ValueError('Validation theta outside prior')
        x_train=np.concatenate([x_train,x_val]); theta_train=np.concatenate([theta_train,theta_val])
    else:
        warnings.warn('No explicit validation supplied: ili will split training rows randomly')
    configs = _nde_configs(nde_configs, model, n_ensemble, hidden_features, num_transforms, num_components)
    np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    prior=ili.utils.Uniform(low=low.tolist(),high=high.tolist(),device=device)
    nets = []
    for spec in configs:
        built = ili.utils.load_nde_sbi(engine=engine, **spec)
        # Current LtU returns a list even for repeats=1; older versions returned a callable.
        nets.extend(built if isinstance(built, (list, tuple)) else [built])
    print(f'{engine}: training {len(nets)} NDEs: {configs}')
    args=dict(training_batch_size=batch_size,learning_rate=learning_rate,stop_after_epochs=stop_after_epochs)
    args.update(train_args or {})
    if n_val: args['validation_fraction']=n_val/(n_train+n_val)
    if out_dir is not None: Path(out_dir).mkdir(parents=True,exist_ok=True)
    runner=InferenceRunner.load(backend='sbi',engine=engine,prior=prior,nets=nets,device=device,
        train_args=args,proposal=None,out_dir=out_dir)
    if n_val: _fixed_validation(runner,n_train,n_val)
    posterior,summaries=runner(loader=NumpyLoader(x=x_train,theta=theta_train))
    if n_val and not runner._fixed_validation_calls:
        raise RuntimeError('Installed sbi bypassed the fixed-validation adapter; do not use these training outputs')
    return dict(posterior=posterior,summaries=summaries,runner=runner,engine=engine,
                n_train=n_train,n_val=n_val,seed=seed,nde_configs=configs,
                ensemble_weights=getattr(posterior, 'weights', None))


def train_nle_comparison(data,prior_low=None,prior_high=None,*,stats=None,**train_kwargs):
    """Train all available statistics by default, each with the same prepared split."""
    stats=_select(data['x'],stats)
    low=data['prior_low'] if prior_low is None else prior_low
    high=data['prior_high'] if prior_high is None else prior_high
    if not np.array_equal(low,data['prior_low']) or not np.array_equal(high,data['prior_high']):
        raise ValueError('Training prior must match the prepared data prior')
    kwargs=dict(train_kwargs); root=kwargs.pop('out_dir',None); results={}
    for name in stats:
        safe=re.sub(r'[^A-Za-z0-9_.-]+','_',name)+'_'+hashlib.sha256(name.encode()).hexdigest()[:8]
        folder=None if root is None else Path(root)/safe
        print(f'{name}: train={len(data["theta"]["train"])}, dim={data["x"][name]["train"].shape[1]}')
        results[name]=train_one_nle(data['x'][name]['train'],data['theta']['train'],low,high,
            x_val=data['x'][name]['val'],theta_val=data['theta']['val'],out_dir=folder,**kwargs)
    return results


# Gatti-style recipe through LtU; legacy MAF-only entry points remain available.
def train_nde_comparison(data, prior_low=None, prior_high=None, *, stats=None,
                         nde_configs='gatti', **train_kwargs):
    """Train LtU NLE ensembles on prepared data, with no access to the test set.

    NDE means neural density estimator, not a separate inference engine.
    Here NLE learns p(compressed data | theta), as in DES Y3.
    """
    if str(train_kwargs.get('engine', 'NLE')).upper() != 'NLE':
        raise ValueError('train_nde_comparison uses NLE; use train_nle_comparison for NPE')
    return train_nle_comparison(data, prior_low, prior_high, stats=stats,
                                nde_configs=nde_configs, **train_kwargs)


train_sbi_comparison = train_nde_comparison
train_one_sbi = train_one_nle


def plot_training_diagnostics(models,stats=None,out_dir=None):
    stats=_select(models,stats); fig,axes=plt.subplots(1,len(stats),figsize=(5*len(stats),4),squeeze=False)
    for ax,name in zip(axes[0],stats):
        summaries=models[name]['summaries']
        if isinstance(summaries,dict): summaries=[summaries]
        for i,s in enumerate(summaries):
            if 'training_log_probs' in s:
                tr,va=s['training_log_probs'],s['validation_log_probs']; label='log probability'
            elif 'training_loss' in s:
                tr,va=s['training_loss'],s['validation_loss']; label='loss'
            else: raise KeyError(f'Unrecognized ili summary keys: {list(s)}')
            ax.plot(tr,label=f'net {i+1}: train');ax.plot(va,'--',label=f'net {i+1}: val')
        ax.set(title=name,xlabel='Epoch',ylabel=label);ax.legend(fontsize=8)
    fig.tight_layout()
    if out_dir is not None:
        Path(out_dir).mkdir(parents=True,exist_ok=True);fig.savefig(Path(out_dir)/'training_diagnostics.png',dpi=200)
    return fig


def _positions(n,positions,n_eval,seed):
    if positions is None:
        positions=np.arange(n) if n_eval is None or n_eval>=n else np.sort(np.random.default_rng(seed).choice(n,n_eval,replace=False))
    positions=_indices(positions,n,'positions')
    if not len(positions): raise ValueError('No observations selected')
    return positions


def _comparison_sources(models, data, sources, stats):
    if sources is None:
        if models is None or data is None: raise ValueError('Supply models/data or sources')
        return {s: (models[s], data, s) for s in _select(models, stats)}
    if models is not None or data is not None:
        raise ValueError('Use sources OR models/data')
    output = {}
    for label in _select(sources, stats):
        model_dict, dataset, key = sources[label]
        _select(model_dict, [key]); _select(dataset['x'], [key])
        output[label] = (model_dict[key], dataset, key)
    return output


def _comparison_keys(data, split):
    ids = data.get('mock_ids')
    if ids is None or split not in ids:
        raise ValueError('Cross-dataset comparisons require mock_ids for realization matching')
    cid = data['cosmology_ids'][split]
    keys = [_realization_key(path, cosmo) for path, cosmo in zip(ids[split], cid)]
    if len(keys) != len(data['theta'][split]) or len(set(keys)) != len(keys):
        raise ValueError('Mock realization keys must be unique and row-aligned')
    return keys


def sample_comparison_posteriors(models=None, data=None, *, stats=None, sources=None,
                                 split='test', positions=(0,), num_samples=3000, seed=1234,
                                 sample_method='slice_np_vectorized', sample_params=None,
                                 progress=True, save_path=None):
    """Sample full joint posteriors once; reuse the cache for FoM and contours.

    positions indexes the chosen split in the FIRST comparison dataset.
    positions=None selects every row; cost scales with mocks times statistics.
    Default: one held-out mock, not every coverage mock. TARP's current return
    value contains figures/indices, not reusable posterior draws.

    For one dataset: sample_comparison_posteriors(models, data, stats=['cl', 'joint']).
    For different datasets: sources={'Cl': (models_graph, data_graph, 'cl'),
        'Graph ST': (models_graph, data_graph, 'st'),
        'Sph C01': (models_sph, data_sph, 'C01')}.
    Cross-dataset rows are matched by cosmology/rotation/noise, never by row
    position alone. Parameter order is reconciled; parameter sets, priors and
    matched truths must agree. Unknown path layouts require matching mock_ids.

    Returns a dictionary with samples[label] shaped (N_mocks, N_draws, N_params),
    truth, IDs, priors and source_positions. No parameter is fixed or removed.
    Optional save_path writes a trusted np.save dictionary for later reuse.
    Sampler settings must be validated for convergence in your environment.
    """
    import torch
    from ili.utils.samplers import PyroSampler, EmceeSampler, DirectSampler, VISampler
    if not isinstance(num_samples, (int, np.integer)) or num_samples < 3:
        raise ValueError('num_samples must be an integer >= 3')
    inputs = _comparison_sources(models, data, sources, stats)
    _, anchor, _ = next(iter(inputs.values()))
    if split not in anchor['theta']: raise ValueError(f'Unknown split: {split}')
    names = list(anchor['param_names']); n = len(anchor['theta'][split])
    if len(set(names)) != len(names): raise ValueError('Parameter names must be unique')
    pos = _positions(n, positions, None, seed)
    truth = np.asarray(anchor['theta'][split])[pos]
    low, high = _bounds(anchor['prior_low'], anchor['prior_high'], len(names))
    aligned = {}; anchor_keys = None
    # Validate every source before performing any expensive sampling.
    for label, (result, dataset, key) in inputs.items():
        source_names = list(dataset['param_names'])
        if len(source_names) != len(names) or set(source_names) != set(names):
            raise ValueError(f'{label}: inference parameter sets differ')
        order = [source_names.index(p) for p in names]
        lo, hi = _bounds(dataset['prior_low'], dataset['prior_high'], len(names))
        if not np.allclose(lo[order], low, rtol=0, atol=1e-7) or not np.allclose(hi[order], high, rtol=0, atol=1e-7):
            raise ValueError(f'{label}: analysis priors differ')
        if dataset is anchor:
            row_positions = pos
        else:
            if anchor_keys is None: anchor_keys = _comparison_keys(anchor, split)
            lookup = {v: i for i, v in enumerate(_comparison_keys(dataset, split))}
            missing = [anchor_keys[i] for i in pos if anchor_keys[i] not in lookup]
            if missing: raise ValueError(f'{label}: missing matching mocks: {missing[:3]}')
            row_positions = np.array([lookup[anchor_keys[i]] for i in pos])
        if not np.allclose(np.asarray(dataset['theta'][split])[row_positions][:, order], truth, rtol=1e-6, atol=1e-7):
            raise ValueError(f'{label}: matched mock truth parameters differ')
        if key not in dataset['x'] or split not in dataset['x'][key]:
            raise ValueError(f'{label}: missing {key}/{split} summaries')
        x = _as_2d(dataset['x'][key][split])
        if len(x) != len(dataset['theta'][split]): raise ValueError(f'{label}: summary rows differ from theta')
        if 'posterior' not in result: raise ValueError(f'{label}: model has no posterior')
        aligned[label] = (result['posterior'], x[row_positions], order, row_positions)
    params = (dict(sample_params) if sample_params is not None else
              {} if sample_method == 'direct' else
              dict(dist='maf', n_particles=8, learning_rate=1e-2) if sample_method == 'vi' else
              dict(num_chains=8, burn_in=500, thin=5))
    samples = {}
    for label, (posterior, x, order, _) in aligned.items():
        np.random.seed(seed); torch.manual_seed(seed)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
        if sample_method == 'direct':
            if params: raise ValueError('DirectSampler takes no constructor sample_params')
            if inputs[label][0].get('engine', '').upper() == 'NLE':
                raise ValueError('NLE requires MCMC/VI, not direct posterior sampling')
            sampler = DirectSampler(posterior)
        elif sample_method == 'emcee': sampler = EmceeSampler(posterior, **params)
        elif sample_method == 'vi': sampler = VISampler(posterior, **params)
        else: sampler = PyroSampler(posterior, method=sample_method, **params)
        rows = []
        for i, observation in enumerate(x):
            print(f'{label}: posterior {i+1}/{len(x)}, {num_samples} joint draws')
            draws = sampler.sample(num_samples, observation, progress=progress)
            if hasattr(draws, 'detach'): draws = draws.detach().cpu().numpy()
            draws = np.asarray(draws, dtype=float)
            if draws.shape != (num_samples, len(names)) or not np.isfinite(draws).all():
                raise ValueError(f'{label}: invalid posterior sample shape/values: {draws.shape}')
            draws = draws[:, order]
            if not inside_prior_mask(draws, low-1e-7, high+1e-7).all():
                raise ValueError(f'{label}: posterior draws outside the prepared prior')
            rows.append(draws)
        samples[label] = np.stack(rows)
    cid = anchor.get('cosmology_ids', {}).get(split)
    ids = (anchor.get('mock_ids') or {}).get(split)
    cache = dict(samples=samples, param_names=names, truth=truth, split=split,
                 positions=pos, source_positions={s: v[3] for s, v in aligned.items()},
                 cosmology_ids=None if cid is None else np.asarray(cid)[pos],
                 mock_ids=None if ids is None else np.asarray(ids)[pos],
                 prior_low=low, prior_high=high, seed=seed,
                 sample_method=sample_method, sample_params=params, num_samples=num_samples)
    if save_path is not None:
        path = Path(save_path); path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('wb') as f: np.save(f, cache, allow_pickle=True)
    return cache


def _posterior_cache(cache, stats, parameters):
    cache = _load(cache); names = list(cache['param_names'])
    pair = list(parameters)
    if len(pair) != 2 or len(set(pair)) != 2 or any(p not in names for p in pair):
        raise ValueError(f'Choose two distinct parameters from {names}')
    selected = _select(cache['samples'], stats); arrays = {}; n_mocks = None
    for stat in selected:
        arr = np.asarray(cache['samples'][stat], dtype=float)
        if arr.ndim != 3 or arr.shape[1] < 3 or arr.shape[2] != len(names) or not np.isfinite(arr).all():
            raise ValueError(f'{stat}: samples must be finite (N_mocks, N_draws>=3, N_params)')
        if not arr.shape[0] or (n_mocks is not None and len(arr) != n_mocks):
            raise ValueError('Posterior caches must have matching nonempty mock axes')
        arrays[stat] = arr; n_mocks = len(arr)
    return cache, arrays, names, [names.index(p) for p in pair]


def _numpy_value(value):
    return np.asarray(value.detach().cpu().numpy() if hasattr(value, 'detach') else value)


def _retained_mcmc_chains(posterior, num_chains, draws_per_chain, n_params):
    """Read actual chain storage, retain the post-warmup suffix, undo transforms.

    SBI 0.22's numpy slice sampler stores warmup as well as retained draws.
    Newer versions may already exclude warmup. Taking the requested suffix
    handles both; a flattened sample array cannot reconstruct chain identity.
    Only used with thin=1 and the numpy slice methods below.
    """
    import torch
    sampler = getattr(posterior, 'posterior_sampler', None)
    if sampler is None: sampler = getattr(posterior, '_posterior_sampler', None)
    if not callable(getattr(sampler, 'get_samples', None)):
        raise RuntimeError('This SBI posterior does not expose chain storage; do not reshape flattened draws into chains')
    raw = sampler.get_samples(group_by_chain=True)
    if isinstance(raw, dict):
        if len(raw) != 1: raise RuntimeError('Unexpected multi-variable chain storage')
        raw = next(iter(raw.values()))
    raw = _numpy_value(raw)
    if raw.ndim != 3 or raw.shape[0] != num_chains or raw.shape[2] != n_params or raw.shape[1] < draws_per_chain:
        raise RuntimeError(f'Unexpected SBI chain shape {raw.shape}; expected ({num_chains}, >= {draws_per_chain}, {n_params})')
    retained = np.array(raw[:, -draws_per_chain:, :], copy=True)
    transform = getattr(posterior, 'theta_transform', None)
    if not callable(getattr(transform, 'inv', None)):
        raise RuntimeError('Missing SBI inverse parameter transform; cannot interpret stored sampler coordinates')
    tensor = torch.as_tensor(retained.reshape(-1, n_params), dtype=torch.float32,
                             device=getattr(posterior, '_device', 'cpu'))
    physical = _numpy_value(transform.inv(tensor)).reshape(retained.shape)
    if not np.isfinite(physical).all(): raise ValueError('Nonfinite retained MCMC draws')
    return physical


def _chain_diagnostic_table(chains, names, metadata, rhat_limit, min_ess):
    import arviz as az
    idata = az.from_dict(posterior={p: chains[:, :, j] for j, p in enumerate(names)})
    rhat, bulk, tail = az.rhat(idata, method='rank'), az.ess(idata, method='bulk'), az.ess(idata, method='tail')
    mcse = az.mcse(idata, method='mean'); rows = []
    for j, p in enumerate(names):
        r, b, t = float(rhat[p]), float(bulk[p]), float(tail[p])
        q16, q50, q84 = np.quantile(chains[:, :, j], [0.16, 0.5, 0.84])
        rows.append(dict(**metadata, parameter=p, r_hat=r, ess_bulk=b, ess_tail=t,
                         mcse_mean=float(mcse[p]), mean=float(chains[:, :, j].mean()),
                         sd=float(chains[:, :, j].std(ddof=1)), q16=q16, median=q50, q84=q84,
                         chains=chains.shape[0], draws_per_chain=chains.shape[1],
                         diagnostics_ok=bool(np.isfinite([r, b, t]).all() and r <= rhat_limit and min(b, t) >= min_ess)))
    return rows, idata


def run_mcmc_diagnostics(models, data, *, stats=None, positions=(0,),
                          split='test', seeds=(1234, 5678), num_samples=5000,
                          num_chains=8, warmup_steps=1000,
                          sample_method='slice_np_vectorized', rhat_limit=1.01,
                          min_ess=400, out_dir=None, make_plots=True, progress=True):
    """Resample fixed NLE models with real chains and independent sampling seeds.

    positions are prepared split row numbers (the suffix in test_0006.png),
    not cache indices or raw dataframe rows. No compressors/NDEs are retrained.
    Default: the first held-out observation. Pass explicit positions for more
    maps, or positions=None for the complete selected split.
    Requires arviz in addition to the existing ili/sbi/torch environment.

    LtU's SBI ensemble samples its component posteriors separately. R-hat/ESS
    are therefore computed per NDE, not across different MDN/MAF targets.
    Each NDE gets num_samples total post-warmup draws across num_chains (rounded
    up to a multiple of num_chains); e.g. 5000/8 = 625 per chain. thin=1 retains
    autocorrelation for diagnostics instead of discarding draws. Warmup is
    separate and excluded. Proposal initialization provides fresh prior starts.

    Returns summary (DataFrame, including pooled-seed checks for each NDE),
    chains[stat][position][seed][nde_index], caches[seed] (weighted ensembles),
    and component_caches[seed]. Both cache types work with the existing FoM
    and contour functions. Ensemble draws are assembled using saved weights;
    no R-hat is computed on this mixture. Diagnostic thresholds are screening
    criteria, not proof of mixing or likelihood accuracy.

    With out_dir, save a .npz checkpoint per component, trace/rank PNGs,
    diagnostic_summary.csv, diagnostic_parameters.json, and the final trusted
    mcmc_diagnostics.npy dictionary. Costs scale with all NDEs, seeds and mocks.
    """
    import torch
    import arviz as az
    if sample_method not in ('slice_np', 'slice_np_vectorized'):
        raise ValueError('Chain diagnostics currently support numpy slice samplers only')
    for name, value, minimum in [('num_chains', num_chains, 2), ('num_samples', num_samples, 4), ('warmup_steps', warmup_steps, 0)]:
        if not isinstance(value, (int, np.integer)) or value < minimum: raise ValueError(f'{name} must be an integer >= {minimum}')
    seeds = list(seeds)
    if not seeds or len(set(seeds)) != len(seeds) or any(not isinstance(s, (int, np.integer)) or s < 0 for s in seeds):
        raise ValueError('seeds must be unique nonnegative integers')
    selected = _select(models, stats); _select(data['x'], selected)
    names = list(data['param_names']); truth = _as_2d(data['theta'][split])
    pos = _positions(len(truth), positions, None, seeds[0])
    low, high = _bounds(data['prior_low'], data['prior_high'], len(names))
    per_chain = int(np.ceil(num_samples/num_chains)); retained_total = per_chain*num_chains
    if per_chain < 50: raise ValueError('Use at least 50 retained draws per chain for diagnostics')
    if not np.isfinite([rhat_limit, min_ess]).all() or rhat_limit <= 1 or min_ess <= 0:
        raise ValueError('rhat_limit must exceed 1 and min_ess must be positive')
    root = None if out_dir is None else Path(out_dir)
    settings = dict(seeds=[int(s) for s in seeds], positions=pos.tolist(), stats=selected,
                    num_samples=int(num_samples), draws_per_chain=per_chain, num_chains=int(num_chains),
                    warmup_steps=int(warmup_steps), thin=1, sample_method=sample_method,
                    init_strategy='proposal', rhat_limit=rhat_limit, min_ess=min_ess)
    if root is not None:
        root.mkdir(parents=True, exist_ok=True)
        (root/'diagnostic_parameters.json').write_text(json.dumps(settings, indent=2))
    def new_cache():
        cid = data.get('cosmology_ids', {}).get(split); ids = (data.get('mock_ids') or {}).get(split)
        return dict(samples={}, param_names=names, truth=truth[pos], split=split, positions=pos,
                    cosmology_ids=None if cid is None else np.asarray(cid)[pos],
                    mock_ids=None if ids is None else np.asarray(ids)[pos],
                    prior_low=low, prior_high=high, sample_method=sample_method,
                    sample_params=dict(num_chains=num_chains, burn_in=warmup_steps, thin=1), num_samples=num_samples)
    caches = {int(s): new_cache() for s in seeds}; component_caches = {int(s): new_cache() for s in seeds}
    all_chains = {}; rows = []; component_weights = {}
    for stat_index, stat in enumerate(selected):
        if models[stat].get('engine', 'NLE').upper() != 'NLE': raise ValueError('This helper is for NLE posteriors')
        x = _as_2d(data['x'][stat][split])
        if len(x) != len(truth): raise ValueError(f'{stat}: summary rows do not match truth')
        posterior = models[stat]['posterior']; components = list(getattr(posterior, 'posteriors', [posterior]))
        weights = _numpy_value(getattr(posterior, 'weights', np.ones(len(components)))).astype(float)
        if weights.shape != (len(components),) or not np.isfinite(weights).all() or np.any(weights < 0) or weights.sum() <= 0:
            raise ValueError(f'{stat}: invalid ensemble weights')
        weights /= weights.sum(); component_weights[stat] = weights
        configs = models[stat].get('nde_configs', [])
        all_chains[stat] = {}
        safe = re.sub(r'[^A-Za-z0-9_.-]+', '_', stat)+'_'+hashlib.sha256(stat.encode()).hexdigest()[:8]
        for position in pos:
            all_chains[stat][int(position)] = {}
            for seed in seeds:
                chains_list = []; all_chains[stat][int(position)][int(seed)] = chains_list
                for nde, component in enumerate(components):
                    actual_seed = int(np.random.SeedSequence([int(seed), int(position), stat_index, nde]).generate_state(1)[0])
                    np.random.seed(actual_seed); torch.manual_seed(actual_seed)
                    if torch.cuda.is_available(): torch.cuda.manual_seed_all(actual_seed)
                    obs = torch.as_tensor(x[position], dtype=torch.float32, device=getattr(component, '_device', 'cpu'))
                    print(f'{stat}, test position {position}, seed {seed}, NDE {nde}: {num_chains} x {per_chain} retained draws')
                    component.sample((retained_total,), x=obs, method=sample_method, num_chains=num_chains,
                                     warmup_steps=warmup_steps, thin=1, init_strategy='proposal', show_progress_bars=progress)
                    chains = _retained_mcmc_chains(component, num_chains, per_chain, len(names))
                    if not inside_prior_mask(chains.reshape(-1, len(names)), low-1e-7, high+1e-7).all():
                        raise ValueError(f'{stat}: diagnostic draws outside prepared prior')
                    chains_list.append(chains)
                    architecture = json.dumps(configs[nde], sort_keys=True) if nde < len(configs) else f'NDE {nde}'
                    metadata = dict(statistic=stat, position=int(position), seed=int(seed), sampling_seed=actual_seed,
                                    nde=nde, architecture=architecture, weight=weights[nde])
                    diagnostic_rows, idata = _chain_diagnostic_table(chains, names, metadata, rhat_limit, min_ess)
                    rows.extend(diagnostic_rows)
                    if root is not None:
                        folder = root/safe/f'test_{position:04d}'/f'seed_{seed}'; folder.mkdir(parents=True, exist_ok=True)
                        np.savez_compressed(folder/f'nde_{nde}_chains.npz', chains=chains, parameter_names=names,
                                            position=position, seed=seed, sampling_seed=actual_seed, weight=weights[nde])
                        pd.DataFrame(rows).to_csv(root/'diagnostic_summary.csv', index=False)
                        if make_plots:
                            for kind, plot in [('trace', az.plot_trace), ('rank', az.plot_rank)]:
                                axes = plot(idata, var_names=names)
                                figure = np.asarray(axes).ravel()[0].figure
                                if kind == 'trace': figure.set_size_inches(11, max(3, 2.7*len(names)))
                                figure.suptitle(f'{stat}; position {position}; seed {seed}; NDE {nde}', fontsize=11)
                                figure.tight_layout(rect=(0, 0, 1, 0.95), h_pad=1.5)
                                figure.savefig(folder/f'nde_{nde}_{kind}.png', dpi=160, bbox_inches='tight'); plt.close(figure)
                # Preserve the same weighted posterior-mixture target as LtU's .sample().
                rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(position), stat_index, 7919]))
                choice = rng.choice(len(components), num_samples, p=weights); mixture = np.empty((num_samples, len(names)))
                for nde, chains in enumerate(chains_list):
                    flat = chains.reshape(-1, len(names)); mask = choice == nde
                    mixture[mask] = flat[rng.choice(len(flat), int(mask.sum()), replace=False)]
                    key = f'{stat}/nde_{nde}'
                    component_caches[int(seed)]['samples'].setdefault(key, []).append(flat)
                caches[int(seed)]['samples'].setdefault(stat, []).append(mixture)
            if len(seeds) > 1:
                for nde in range(len(components)):
                    pooled = np.concatenate([all_chains[stat][int(position)][int(s)][nde] for s in seeds], axis=0)
                    metadata = dict(statistic=stat, position=int(position), seed='combined', sampling_seed=None,
                                    nde=nde, architecture=json.dumps(configs[nde], sort_keys=True) if nde < len(configs) else f'NDE {nde}',
                                    weight=weights[nde])
                    diagnostic_rows, _ = _chain_diagnostic_table(pooled, names, metadata, rhat_limit, min_ess)
                    rows.extend(diagnostic_rows)
    for group in (caches, component_caches):
        for seed, cache in group.items():
            cache['samples'] = {s: np.stack(v) for s, v in cache['samples'].items()}; cache['seed'] = seed
            if group is component_caches: cache['num_samples'] = retained_total
    result = dict(summary=pd.DataFrame(rows), chains=all_chains, caches=caches,
                  component_caches=component_caches, ensemble_weights=component_weights, settings=settings)
    if root is not None:
        result['summary'].to_csv(root/'diagnostic_summary.csv', index=False)
        with (root/'mcmc_diagnostics.npy').open('wb') as f: np.save(f, result, allow_pickle=True)
    return result


def posterior_fom_table(cache, *, stats=None, baseline=None,
                        parameters=('Omega_m', 'S8'), save_path=None):
    """One row per mock/statistic; Gatti Eq.27 FoM = det(C_marginal_2D)^(-1/2).

    Covariance uses unscaled selected columns from joint posterior draws, so
    all other parameters (e.g. w0) are marginalized. std is the sample standard
    deviation; h68 is half the q16-q84 interval. They are not interchangeable.
    baseline defaults to the first statistic. Ratios/gains are paired per mock;
    no posteriors from different truths are pooled. Optional save_path is CSV.
    """
    cache, arrays, names, cols = _posterior_cache(cache, stats, parameters)
    baseline = next(iter(arrays)) if baseline is None else baseline
    if baseline not in arrays: raise ValueError('baseline must be among selected statistics')
    rows = []
    for i in range(len(next(iter(arrays.values())))):
        for stat, all_draws in arrays.items():
            draws = all_draws[i]; cov = np.cov(draws[:, cols], rowvar=False, ddof=1)
            eigen = np.linalg.eigvalsh(cov); sign, logdet = np.linalg.slogdet(cov)
            if sign <= 0 or np.any(eigen <= 0): raise ValueError(f'{stat}, mock {i}: singular posterior covariance')
            row = dict(mock=i, position=int(cache['positions'][i]) if 'positions' in cache else i,
                       statistic=stat, FoM=float(np.exp(-0.5*logdet)),
                       correlation=float(cov[0, 1]/np.sqrt(cov[0, 0]*cov[1, 1])))
            if cache.get('cosmology_ids') is not None: row['cosmology_id'] = cache['cosmology_ids'][i]
            q16, q50, q84 = np.quantile(draws, [0.16, 0.5, 0.84], axis=0)
            for j, p in enumerate(names):
                row.update({f'{p}_q16': q16[j], f'{p}_median': q50[j], f'{p}_q84': q84[j],
                            f'{p}_h68': (q84[j]-q16[j])/2, f'{p}_std': np.std(draws[:, j], ddof=1)})
                if cache.get('truth') is not None: row[f'{p}_truth'] = cache['truth'][i, j]
            rows.append(row)
    table = pd.DataFrame(rows)
    reference = table[table.statistic == baseline].set_index('mock')
    table['FoM_ratio'] = table.FoM / table.mock.map(reference.FoM)
    table['FoM_gain_pct'] = 100*(table.FoM_ratio-1)
    for p in names:
        table[f'{p}_width_reduction_pct'] = 100*(1-table[f'{p}_h68']/table.mock.map(reference[f'{p}_h68']))
    table.attrs.update(fom_parameters=tuple(parameters), baseline=baseline)
    if save_path is not None:
        path = Path(save_path); path.parent.mkdir(parents=True, exist_ok=True); table.to_csv(path, index=False)
    return table


def format_fom_table(table, *, parameters=None, digits=3):
    """Compact display table; numeric posterior_fom_table remains unchanged."""
    parameters = ([c[:-7] for c in table if c.endswith('_median')]
                  if parameters is None else list(parameters))
    output = table[[p for p in ('mock', 'position', 'cosmology_id', 'statistic') if p in table]].copy()
    for p in parameters:
        if f'{p}_median' not in table: raise ValueError(f'Parameter missing from table: {p}')
        output[p] = [f'{med:.{digits}f} (+{hi-med:.{digits}f}/-{med-lo:.{digits}f})'
                     for lo, med, hi in zip(table[f'{p}_q16'], table[f'{p}_median'], table[f'{p}_q84'])]
    output['FoM'] = table.FoM.round(2)
    output['FoM_ratio'] = table.FoM_ratio.round(3)
    output['FoM_gain_pct'] = table.FoM_gain_pct.round(1)
    for p in parameters: output[f'{p}_width_reduction_pct'] = table[f'{p}_width_reduction_pct'].round(1)
    return output


def plot_comparison_contours(cache, *, stats=None, parameters=('Omega_m', 'S8'),
                             mock=0, levels=(0.68, 0.95), bounds=None, labels=None,
                             stat_labels=None, colors=None, filled=True, gridsize=180,
                             bw_method=None, show_truth=True, ax=None, save_path=None):
    """Plot marginal KDE highest-density contours enclosing given probabilities.

    mock indexes the cache, not the original data split. All joint draws are
    retained when selecting the two plotted columns (e.g. w0 is marginalized).
    Thresholds integrate the KDE on the FULL prepared prior rectangle; bounds
    only changes displayed limits, never renormalizes a zoomed region.
    This is a numerical KDE estimate, not a Gaussian covariance ellipse.
    Without stored priors, the grid uses pooled sample extrema plus padding.
    labels/stat_labels/colors may be mappings; labels/colors also accept lists.
    Returns (figure, axes). Reuses cached draws without additional sampling.
    """
    from scipy.stats import gaussian_kde
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    cache, arrays, names, cols = _posterior_cache(cache, stats, parameters)
    n = len(next(iter(arrays.values())))
    if not isinstance(mock, (int, np.integer)) or not 0 <= mock < n: raise ValueError(f'mock must be in [0,{n})')
    probs = np.asarray(levels, dtype=float)
    if probs.ndim != 1 or not len(probs) or not np.isfinite(probs).all() or np.any((probs <= 0)|(probs >= 1)) or len(set(probs)) != len(probs):
        raise ValueError('levels must be unique probabilities between zero and one')
    if not isinstance(gridsize, (int, np.integer)) or gridsize < 30: raise ValueError('gridsize must be >= 30')
    if 'prior_low' in cache and 'prior_high' in cache:
        low, high = _bounds(cache['prior_low'], cache['prior_high'], len(names)); low, high = low[cols], high[cols]
    else:
        pooled = np.concatenate([a[mock][:, cols] for a in arrays.values()])
        low, high = pooled.min(axis=0), pooled.max(axis=0); pad = 0.1*(high-low)
        low, high = low-pad, high+pad
    limits = np.column_stack([low, high]) if bounds is None else np.asarray(bounds, dtype=float)
    if limits.shape != (2, 2) or not np.isfinite(limits).all() or np.any(limits[:, 0] >= limits[:, 1]):
        raise ValueError('bounds must be [(x_min,x_max), (y_min,y_max)]')
    # Resolve narrow posteriors while retaining the full prior integration domain.
    pooled = np.concatenate([a[mock][:, cols] for a in arrays.values()])
    span = np.ptp(pooled, axis=0)
    core_low = np.maximum(low, pooled.min(axis=0)-0.15*span)
    core_high = np.minimum(high, pooled.max(axis=0)+0.15*span)
    axes_grid = []
    for j in range(2):
        if core_low[j] >= core_high[j]: raise ValueError('Samples do not span the contour prior domain')
        tail = max(3, gridsize//10)
        axes_grid.append(np.unique(np.r_[
            np.linspace(low[j], core_low[j], tail, endpoint=False),
            np.linspace(core_low[j], core_high[j], gridsize-2*tail),
            np.linspace(core_high[j], high[j], tail+1)[1:]]))
    xx, yy = np.meshgrid(*axes_grid)
    quadrature = []
    for axis in axes_grid:
        quadrature.append(np.r_[(axis[1]-axis[0])/2, (axis[2:]-axis[:-2])/2, (axis[-1]-axis[-2])/2])
    area_weights = np.outer(quadrature[1], quadrature[0]).ravel()
    grid = np.vstack([xx.ravel(), yy.ravel()])
    if ax is None: fig, ax = plt.subplots(figsize=(6, 5), layout='constrained')
    else: fig = ax.figure
    selected = list(arrays); palette = plt.get_cmap('tab10')
    if colors is not None and not isinstance(colors, dict) and len(colors) != len(selected):
        raise ValueError('colors must have one entry per statistic')
    handles = []
    for k, stat in enumerate(selected):
        color = colors[stat] if isinstance(colors, dict) else colors[k] if colors is not None else palette(k % 10)
        draws = arrays[stat][mock][:, cols]
        try: kde = gaussian_kde(draws.T, bw_method=bw_method)
        except np.linalg.LinAlgError as e: raise ValueError(f'{stat}: singular samples for KDE contours') from e
        density = kde(grid).reshape(xx.shape)
        order = np.argsort(density.ravel())[::-1]; ranked = density.ravel()[order]
        cell_mass = ranked*area_weights[order]; mass = np.cumsum(cell_mass)/cell_mass.sum()
        thresholds = [ranked[min(np.searchsorted(mass, p), len(ranked)-1)] for p in probs]
        if len(set(thresholds)) != len(thresholds):
            raise ValueError('Contour thresholds coincide; increase gridsize or use more samples')
        if filled:
            for p, threshold in sorted(zip(probs, thresholds), reverse=True):
                ax.contourf(xx, yy, density, levels=[threshold, density.max()*(1+1e-8)],
                            colors=[color], alpha=0.12 if p == max(probs) else 0.25)
        ax.contour(xx, yy, density, levels=sorted(thresholds), colors=[color], linewidths=1.3)
        label = stat_labels.get(stat, stat) if stat_labels else stat
        handles.append(Patch(facecolor=color, edgecolor=color, alpha=0.45, label=label) if filled else
                       Line2D([], [], color=color, label=label))
    if show_truth and cache.get('truth') is not None:
        tx, ty = np.asarray(cache['truth'])[mock, cols]
        ax.axvline(tx, color='0.35', ls=':', lw=1); ax.axhline(ty, color='0.35', ls=':', lw=1)
        ax.plot(tx, ty, 'k+', ms=9, mew=1.5)
        handles.append(Line2D([], [], color='k', marker='+', ls='none', label='Truth'))
    defaults = {'Omega_m': r'$\Omega_m$', 'S8': r'$S_8$', 'w0': r'$w_0$', 'sigma_8': r'$\sigma_8$'}
    axis_labels = ([labels.get(p, defaults.get(p, p)) for p in parameters] if isinstance(labels, dict) else
                   list(labels) if labels is not None else [defaults.get(p, p) for p in parameters])
    if len(axis_labels) != 2: raise ValueError('labels must contain two axis labels')
    ax.set(xlim=limits[0], ylim=limits[1], xlabel=axis_labels[0], ylabel=axis_labels[1])
    ax.set_box_aspect(1); ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(1.02, 1),
                                   title='/'.join(f'{100*p:g}%' for p in sorted(probs)))
    if save_path is not None:
        path = Path(save_path); path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=200, bbox_inches='tight')
    return fig, ax


def plot_comparison_corner(cache, *, stats=None, parameters=('Omega_m', 'S8'),
                           mock=0, levels=(0.68, 0.95), bounds=None, labels=None,
                           stat_labels=None, colors=None, filled=True, gridsize=180,
                           bw_method=None, show_truth=True, ax=None, save_path=None):
    """Corner plot of cached posteriors using plot_comparison_contours panels.

    Arguments follow plot_comparison_contours; parameters may contain two or
    more names, with one bounds pair/label per parameter. mock is a cache row.
    Lower panels use the original contour calculation without modification.
    Diagonal KDEs are normalized over the full prior; bounds only sets the
    displayed limits. No draws are resampled. ax, if supplied, must be a
    (P, P) array of axes in one figure. Returns (figure, axes_array).
    """
    from scipy.stats import gaussian_kde
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator
    cache = _load(cache); parameters = list(parameters); p = len(parameters)
    if p < 2 or len(set(parameters)) != p or any(q not in cache['param_names'] for q in parameters):
        raise ValueError('Choose at least two unique parameters from param_names')
    cache, arrays, names, _ = _posterior_cache(cache, stats, parameters[:2])
    n = len(next(iter(arrays.values())))
    if not isinstance(mock, (int, np.integer)) or not 0 <= mock < n:
        raise ValueError(f'mock must be in [0,{n})')
    probs = np.asarray(levels, dtype=float)
    if probs.ndim != 1 or not len(probs) or not np.isfinite(probs).all() or np.any((probs <= 0)|(probs >= 1)) or len(set(probs)) != len(probs):
        raise ValueError('levels must be unique probabilities between zero and one')
    if not isinstance(gridsize, (int, np.integer)) or gridsize < 30:
        raise ValueError('gridsize must be >= 30')
    cols = [names.index(q) for q in parameters]
    if 'prior_low' in cache and 'prior_high' in cache:
        low, high = _bounds(cache['prior_low'], cache['prior_high'], len(names))
        low, high = low[cols], high[cols]
    else:
        pooled = np.concatenate([a[mock][:, cols] for a in arrays.values()])
        low, high = pooled.min(axis=0), pooled.max(axis=0)
        pad = 0.1*(high-low); low, high = low-pad, high+pad
    limits = np.column_stack([low, high]) if bounds is None else np.asarray(bounds, dtype=float)
    if limits.shape != (p, 2) or not np.isfinite(limits).all() or np.any(limits[:, 0] >= limits[:, 1]):
        raise ValueError('bounds must contain one (min, max) pair per parameter')
    defaults = {'Omega_m': r'$\Omega_m$', 'S8': r'$S_8$', 'w0': r'$w_0$', 'sigma_8': r'$\sigma_8$'}
    axis_labels = ([labels.get(q, defaults.get(q, q)) for q in parameters] if isinstance(labels, dict) else
                   list(labels) if labels is not None else [defaults.get(q, q) for q in parameters])
    if len(axis_labels) != p:
        raise ValueError('labels must contain one label per parameter')
    selected = list(arrays); palette = plt.get_cmap('tab10')
    if colors is not None and not isinstance(colors, dict) and len(colors) != len(selected):
        raise ValueError('colors must have one entry per statistic')
    palette = [colors[s] if isinstance(colors, dict) else colors[k] if colors is not None else palette(k % 10)
               for k, s in enumerate(selected)]
    if ax is None:
        fig, axes = plt.subplots(p, p, figsize=(3.2*p, 3.2*p), squeeze=False,
                                 gridspec_kw={'hspace': 0, 'wspace': 0})
    else:
        axes = np.asarray(ax, dtype=object)
        if axes.shape != (p, p) or any(not hasattr(a, 'figure') for a in axes.flat):
            raise ValueError('ax must be a (P, P) array of Matplotlib axes')
        fig = axes.flat[0].figure
        if any(a.figure is not fig for a in axes.flat):
            raise ValueError('All axes must belong to the same figure')
    truth = np.asarray(cache['truth'])[mock, cols] if show_truth and cache.get('truth') is not None else None
    for i in range(p):
        for j in range(p):
            panel = axes[i, j]
            if j > i:
                panel.set_axis_off(); continue
            if i == j:
                grid = np.linspace(low[j], high[j], max(512, 3*gridsize))
                for k, stat in enumerate(selected):
                    try: kde = gaussian_kde(arrays[stat][mock, :, cols[j]], bw_method=bw_method)
                    except np.linalg.LinAlgError as e:
                        raise ValueError(f'{stat}/{parameters[j]}: singular samples for marginal KDE') from e
                    norm = kde.integrate_box_1d(low[j], high[j])
                    if not np.isfinite(norm) or norm <= 0:
                        raise ValueError(f'{stat}/{parameters[j]}: zero KDE mass in prior')
                    panel.plot(grid, kde(grid)/norm, color=palette[k], lw=1.8)
                if truth is not None: panel.axvline(truth[j], color='0.35', ls=':', lw=1)
                panel.set(xlim=limits[j], ylim=(0, None), yticks=[])
                panel.set_box_aspect(1)
            else:
                plot_comparison_contours(
                    cache, stats=selected, parameters=(parameters[j], parameters[i]),
                    mock=mock, levels=levels, bounds=limits[[j, i]],
                    labels=(axis_labels[j], axis_labels[i]), stat_labels=stat_labels,
                    colors=palette, filled=filled, gridsize=gridsize, bw_method=bw_method,
                    show_truth=show_truth, ax=panel,
                )
                panel.get_legend().remove()
            panel.set_xlabel(axis_labels[j] if i == p-1 else '')
            panel.set_ylabel(axis_labels[i] if j == 0 and i > 0 else '')
            panel.tick_params(direction='in', top=True, right=True,
                              labelbottom=i == p-1, labelleft=j == 0 and i > 0)
            panel.xaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 2.5, 5, 10], prune='both'))
            if i > j:
                panel.yaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 2.5, 5, 10], prune='both'))
    handles = []
    for k, stat in enumerate(selected):
        label = stat_labels.get(stat, stat) if stat_labels else stat
        handles.append(Patch(facecolor=palette[k], edgecolor=palette[k], alpha=0.45, label=label) if filled else
                       Line2D([], [], color=palette[k], lw=1.8, label=label))
    if truth is not None:
        handles.append(Line2D([], [], color='k', marker='+', ls='none', label='Truth'))
    axes[0, -1].legend(handles=handles, loc='upper left',
                       title='/'.join(f'{100*q:g}%' for q in sorted(probs)))
    if save_path is not None:
        path = Path(save_path); path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=200, bbox_inches='tight')
    return fig, axes


def run_tarp_coverage(models, data, *, stats=None, num_samples=1000,
                      max_points=None, seed=1234, labels=None,
                      sample_method='slice_np_vectorized', sample_params=None,
                      one_per_cosmology=True, test_is_prior_predictive=False,
                      num_alpha_bins=None, num_bootstrap=100):
    """Notebook PosteriorCoverage wrapper, restricted to held-out TARP only.

    Posterior draws here are REQUIRED to evaluate coverage, not a separate
    inference/sampling stage. Slice MCMC is the default for NLE; supply converged
    sampler settings in sample_params. VI is available for exploratory checks
    but errors in its approximation also affect the coverage curve.

    The formal ECP=nominal diagonal requires test pairs drawn from the SAME
    prior predictive distribution as the posterior's analysis prior, including
    marginalized nuisance parameters. Merely cutting a grid/active-learning
    test set to prior bounds is insufficient. Such a set is a useful targeted
    diagnostic; leave test_is_prior_predictive=False (no formal pass/fail).
    A True value is a user declaration of test design, not a statistical check.

    Default: randomly choose one realization per cosmology, to avoid treating
    shared N-body simulations as independent trials in ili's bootstrap bands.
    For all realizations, use one_per_cosmology=False and interpret uncertainty
    with a cosmology-cluster bootstrap; ili's ordinary bands do not do this.
    max_points=None uses the full selected independent test set; 40 is only a
    smoke test. Aim for hundreds of independent pairs for useful precision.

    Good formal coverage: ECP follows y=x within finite-test uncertainty across
    levels and reference seeds. Deviations can reflect bias, width errors or
    sampler errors. Passing a finite test does not establish information loss
    is small or prove posterior correctness.
    """
    import torch
    from ili.validation.metrics import PosteriorCoverage
    if num_samples < 2: raise ValueError('num_samples must be >= 2')
    if num_alpha_bins is not None and (not isinstance(num_alpha_bins, (int, np.integer)) or num_alpha_bins < 2):
        raise ValueError('num_alpha_bins must be an integer >= 2')
    if not isinstance(num_bootstrap, (int, np.integer)) or num_bootstrap < 2:
        raise ValueError('num_bootstrap must be an integer >= 2')
    stats = _select(models, stats)
    _select(data['x'], stats)
    cid = data['cosmology_ids']['test']; rng = np.random.default_rng(seed)
    pool = (np.array([rng.choice(np.flatnonzero(cid == c)) for c in np.unique(cid)])
            if one_per_cosmology else np.arange(len(cid)))
    choose = np.sort(pool[_positions(len(pool), None, max_points, seed)])
    if not test_is_prior_predictive:
        warnings.warn('Targeted test set: the formal prior-predictive TARP diagonal is not guaranteed. Prior cuts alone do not fix this.')
    if not one_per_cosmology and len(np.unique(cid[choose])) < len(choose):
        warnings.warn('Repeated cosmologies: ordinary ili bootstrap bands can underestimate uncertainty; use a cluster bootstrap.')
    if len(choose) < 100:
        warnings.warn(f'Only {len(choose)} test pairs: coverage has low statistical power; treat this as exploratory.')
    if sample_method == 'vi':
        warnings.warn('VI-based TARP also measures the VI approximation error; verify suspected failures with converged MCMC.')
    params = (dict(sample_params) if sample_params is not None else
              dict(dist='maf', n_particles=8, learning_rate=1e-2) if sample_method == 'vi' else
              {} if sample_method == 'direct' else dict(num_chains=8, burn_in=500, thin=5))
    labels = list(data['param_names'] if labels is None else labels)
    if len(labels) != data['theta']['test'].shape[1]: raise ValueError('labels must match theta columns')
    print(f'TARP: {len(choose)} held-out mocks, {len(np.unique(cid[choose]))} cosmologies per statistic')
    results = {}
    for name in stats:
        np.random.seed(seed); torch.manual_seed(seed)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
        metric = PosteriorCoverage(num_samples=num_samples, sample_method=sample_method,
                                   sample_params=params, labels=labels, plot_list=['tarp'], out_dir=None)
        tarp_options = {}
        if num_alpha_bins is not None: tarp_options['num_alpha_bins'] = num_alpha_bins
        if num_bootstrap != 100: tarp_options['num_bootstrap'] = num_bootstrap
        results[name] = metric(posterior=models[name]['posterior'],
                               x=data['x'][name]['test'][choose], theta=data['theta']['test'][choose],
                               **tarp_options)
    return dict(results=results, test_positions=choose,
                bundle_indices=data['indices']['test'][choose],
                cosmology_ids=cid[choose], seed=seed,
                test_is_prior_predictive=bool(test_is_prior_predictive),
                sample_method=sample_method, num_samples=num_samples)


def run_sbi_tarp(sbi_df, prior_low, prior_high, *, prepare_kwargs,
                 train_kwargs=None, tarp_kwargs=None, stats=None):
    """One entry point: load -> frozen compression -> SBI training -> TARP.

    Example using the fitted objects already returned by NN_train:
        data, models_sbi, coverage = run_sbi_tarp(
            sbi_df, [0.15, 0.75], [0.50, 0.85],
            prepare_kwargs=dict(
                compression_source=OUTDIR/'compressed_dv_graphst.npy',
                test_df=test_df, stats=['cl', 'st'],
                models=models_graph, scalers=scalers_graph,
                compressor_dir=OUTDIR/'graphst', predict_numpy=predict_numpy,
                combinations={'cl+st': ['cl', 'st']}),
            stats=['cl', 'st', 'cl+st'],
            train_kwargs=dict(nde_configs='gatti', learning_rate=5e-5, seed=1234),
            tarp_kwargs=dict(num_samples=1000, max_points=None,
                             test_is_prior_predictive=False))

    For precompressed NEW mocks, replace models/scalers/compressor_dir/
    predict_numpy with compressed_source='compressed_dv_sbi_graphst.npy'.
    Keep compression_source pointing to the original compressor-fitting bundle.
    For CCA, replace those NN arguments with compression='cca'; saved cca_models
    are read directly from compression_source. For S1/S2 blocks, raw_loader must
    return their original ordered feature arrays plus the row-aligned params.
    """
    data = prepare_sbi_data(sbi_df, prior_low, prior_high, **prepare_kwargs)
    trained = train_sbi_comparison(data, stats=stats, **(train_kwargs or {}))
    coverage = run_tarp_coverage(trained, data, stats=stats, **(tarp_kwargs or {}))
    return data, trained, coverage


# Compatibility name now runs only TARP, always on the held-out test split.
run_coverage_diagnostics = run_tarp_coverage

