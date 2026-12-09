"""Flat-sky scattering-component helpers for NN_train.py.

Production layout for four DES tomographic bins:
    flat_st: (10, 7310) per mock, pair-major,
    with [S1 (30), P00 (30), C01 (375), C11 (6875)] within each pair.

The splitter also accepts stacked raw arrays or the flattened output of
NN_train.load_cl_st_dataset(..., stat_tag='flatst'), which is (N, 73100).
"""

import numpy as np


FLAT_ST_BLOCK_SIZES = {"S1": 30, "P00": 30, "C01": 375, "C11": 6875}


def split_flat_st(DV_st, reference=None, *, tomo=(0, 1, 2, 3)):
    """Split flat ST into separately flattened blocks; return (blocks, layout).

    Accepts one flattened mock (73100,), one raw mock (10, 7310),
    a batch of flattened mocks (N, 73100), or raw mocks (N, 10, 7310).
    Each output block is (N, 10 * block_size), in pair-major order.

    `reference`, when provided, is a raw dictionary with 2-D arrays for
    S1/P00/C01/C11. It overrides default block sizes and checks pair order.
    """
    sizes = FLAT_ST_BLOCK_SIZES.copy()
    pairs = [(a, b) for i, a in enumerate(tomo) for b in tomo[i:]]
    n_pairs = len(pairs)
    if reference is not None:
        arrays = {name: np.asarray(reference[name]) for name in sizes}
        n_pairs = arrays["S1"].shape[0] if arrays["S1"].ndim == 2 else 0
        if not n_pairs or any(a.ndim != 2 or a.shape[0] != n_pairs or not a.shape[1]
                              for a in arrays.values()):
            raise ValueError("Reference blocks must have shape (same_n_pairs, n_features).")
        sizes = {name: a.shape[1] for name, a in arrays.items()}
        if "pair_index" in reference:
            pairs = [tuple(p) for p in reference["pair_index"]]
            if len(pairs) != n_pairs:
                raise ValueError("Reference pair_index length does not match block shapes.")
        elif len(pairs) != n_pairs:
            pairs = None  # Without explicit indices, ordering cannot be inferred.

    width = sum(sizes.values())
    X = np.asarray(DV_st)
    if X.ndim == 1:
        if X.size != n_pairs * width:
            raise ValueError(f"Expected {n_pairs * width} features, got {X.size}.")
        X = X.reshape(1, n_pairs, width)
    elif X.ndim == 2:
        if X.shape == (n_pairs, width):
            X = X[None, ...]  # single raw mock
        elif X.shape[1] == n_pairs * width:
            X = X.reshape(-1, n_pairs, width)  # flattened batch
        else:
            raise ValueError(f"Expected ({n_pairs}, {width}) or (N, {n_pairs * width}); got {X.shape}.")
    elif X.ndim != 3 or X.shape[1:] != (n_pairs, width):
        raise ValueError(f"Expected (N, {n_pairs}, {width}); got {X.shape}.")
    if not np.issubdtype(X.dtype, np.number) or not np.isfinite(X).all():
        raise ValueError("Flat ST must contain only finite numeric coefficients.")

    blocks, slices, start = {}, {}, 0
    for name, size in sizes.items():
        sl = slice(start, start + size)
        slices[name] = sl
        blocks[name] = X[:, :, sl].reshape(X.shape[0], n_pairs * size)
        start += size
    layout = dict(block_sizes=sizes, per_pair_slices=slices, n_pairs=n_pairs,
                  pair_index=pairs, features_per_pair=width,
                  aliases={"S2": "P00", "S3": "C01", "S4": "C11"})
    return blocks, layout


def pca_truncate_flat_c11(DV_parts, split, n_components=100, *,
                          random_state=0, batch_size=128):
    """Fit train-only StandardScaler -> PCA for C11; transform all mocks.

    Returns a NEW block dictionary and the frozen sklearn Pipeline to save
    alongside cca_models. Apply model.transform(raw_C11) before frozen CCA
    when processing new SBI realizations.
    """
    from sklearn.decomposition import PCA
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    X = np.asarray(DV_parts["C11"], dtype=float)
    idx = np.asarray(split["train_idx"])
    if X.ndim != 2 or not np.isfinite(X).all() or idx.ndim != 1 or idx.dtype.kind not in "iu":
        raise ValueError("Need finite (N, D) C11 and integer train_idx.")
    if not idx.size or len(np.unique(idx)) != len(idx) or np.any(idx < 0) or np.any(idx >= len(X)):
        raise ValueError("train_idx must contain unique valid mock rows.")
    max_k = min(len(idx), X.shape[1]) - 1
    if not isinstance(n_components, (int, np.integer)) or not 1 <= n_components <= max_k:
        raise ValueError(f"n_components must be an integer in [1, {max_k}].")
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=n_components, svd_solver="randomized",
                    random_state=random_state)),
    ])
    model.fit(X[idx])  # NO validation/test rows in PCA fitting
    scores = np.empty((len(X), n_components), dtype=float)
    for start in range(0, len(X), batch_size):
        stop = start + batch_size
        scores[start:stop] = model.transform(X[start:stop])
    result = dict(DV_parts)
    result["C11"] = scores
    return result, model


def compress_flat_st_cca(DV, P, valid_files, split, *,
                         parameters_keys=("Omega_m", "S8", "w0"),
                         c11_pca_components=100, n_components=None,
                         param=None, use_sigma8=True, ridge=1e-1,
                         outdir=None, plot=False):
    """Split flat ST and fit independent CCA to S1/P00/C01/C11.

    `DV` is either load_cl_st_dataset's dictionary (key 'st') or its ST array.
    Fits PCA (if requested) and CCA only on split['train_idx']; compresses
    every mock without changing row ordering. Returns NN_train's CCA bundle,
    plus layout, optional pca_models, and a concatenated 'flat_st_joint' block.
    """
    from pathlib import Path
    from .compression import compress_cca

    raw = DV["st"] if isinstance(DV, dict) else DV
    parts, layout = split_flat_st(raw)
    pca_models = {}
    if c11_pca_components is not None:
        parts, model = pca_truncate_flat_c11(
            parts, split, n_components=c11_pca_components)
        pca_models["C11"] = model
    names = list(FLAT_ST_BLOCK_SIZES)
    result = compress_cca(parts, P, valid_files, split,
                          parameters_keys=parameters_keys, statistics=names,
                          n_components=n_components, param=param,
                          use_sigma8=use_sigma8, ridge=ridge,
                          plot=plot, outdir=outdir)
    result["DV_comp"]["flat_st_joint"] = np.concatenate(
        [result["DV_comp"][name] for name in names], axis=1)
    result["flat_st_layout"] = layout
    result["pca_models"] = pca_models
    if outdir is not None:
        output = Path(outdir)
        output.mkdir(parents=True, exist_ok=True)
        # Save AGAIN so the bundle includes PCA, layout and concatenated joint.
        np.save(output / "compressed_dv_cca.npy", result, allow_pickle=True)
    return result


def make_flat_st_loader(cca_models, pca_models=None, path_column='path_measurement_flat', *,
                        stats=None, layout=None):
    """Load raw flat blocks in queue order, then apply frozen PCA (not CCA)."""
    import pandas as pd
    from .workflow import load_bundle

    names = list(FLAT_ST_BLOCK_SIZES)
    stats = names if stats is None else [stats] if isinstance(stats, str) else list(stats)
    pca_models = {} if pca_models is None else pca_models
    if not isinstance(pca_models, dict) or not stats or len(set(stats)) != len(stats) or any(s not in names for s in stats):
        raise ValueError('Need a PCA model mapping and unique flat ST block names.')
    pairs = [(i, j) for i in range(4) for j in range(i, 4)]
    if layout is not None and (layout['block_sizes'] != FLAT_ST_BLOCK_SIZES or
                               list(map(tuple, layout['pair_index'])) != pairs):
        raise ValueError('Saved layout differs from the four-bin production flat ST layout.')
    for s in stats:
        expected = np.asarray(cca_models[s]['x_mu']).size
        if s not in pca_models and expected != len(pairs) * FLAT_ST_BLOCK_SIZES[s]:
            raise ValueError(f'{s}: missing frozen PCA or incompatible raw feature width.')

    def raw_loader(df, parameter_names):
        vectors, parameters = {s: [] for s in stats}, []
        for _, record in df.iterrows():
            path = record[path_column]
            raw = load_bundle(path)
            if 'pair_index' in raw and list(map(tuple, raw['pair_index'])) != pairs:
                raise ValueError(f'{path}: unexpected tomographic pair order.')
            if 'flat_st' in raw:
                x = np.asarray(raw['flat_st'])
                if x.shape not in ((10, 7310), (73100,)):
                    raise ValueError(f'{path}: invalid flat_st shape {x.shape}.')
                parts, _ = split_flat_st(x)
            else:
                # Also accept native-only production files, preserving pair-major order.
                parts = {}
                for s in stats:
                    x = np.asarray(raw[s])
                    if x.shape != (len(pairs), FLAT_ST_BLOCK_SIZES[s]):
                        raise ValueError(f'{path}: invalid {s} block shape {x.shape}.')
                    parts[s] = x.reshape(1, -1)
            metadata = raw.get('sims_pars', raw.get('sims_parameters', {}))
            if not isinstance(metadata, dict):
                raise TypeError(f'{path}: invalid parameter metadata.')

            def scalar(key):
                v = record.get(key)
                if v is None or pd.isna(v): v = metadata.get(key)
                if v is None or np.size(v) != 1 or not np.isfinite(float(np.asarray(v).item())):
                    raise ValueError(f'{path}: missing or invalid parameter {key}.')
                return float(np.asarray(v).item())

            row = []
            for key in parameter_names:
                if key == 'S8' and pd.isna(record.get('S8', np.nan)) and 'S8' not in metadata:
                    om = scalar('Omega_m')
                    if om <= 0: raise ValueError(f'{path}: Omega_m must be positive.')
                    row.append(scalar('sigma_8') * np.sqrt(om / 0.3))
                else:
                    row.append(scalar(key))
            parameters.append(row)
            for s in stats:
                x = np.asarray(parts[s], dtype=float)
                if not np.isfinite(x).all(): raise ValueError(f'{path}: nonfinite {s}.')
                if s in pca_models: x = np.asarray(pca_models[s].transform(x), dtype=float)
                if x.shape != (1, np.asarray(cca_models[s]['x_mu']).size) or not np.isfinite(x).all():
                    raise ValueError(f'{path}: {s} shape {x.shape} or values incompatible with frozen CCA.')
                vectors[s].append(x[0])
        return {s: np.stack(v) for s, v in vectors.items()}, np.asarray(parameters, dtype=float)

    return raw_loader


def prepare_flat_sbi_data(compressed_dv, *, sbi_csv=None, heldout_csv,
                          prior_low, prior_high, cl_compression_source_path=None,
                          pca_source_path=None, stats=None, path_column='path_measurement_flat',
                          cl_path_column='path_measurement', graph_cl_data=None,
                          seed=42, train_frac=0.70, val_frac=0.15, verbose=True):
    """Prepare independent SBI data using frozen per-block flat PCA/CCA.

    Mirrors run_LTU.prepare_spherical_sbi_data. flat_st_joint is ST-only;
    flat_joint is [cl, flat_st_joint], matching the earlier flat convention.
    Returns LTU_train data (x, theta, indices, mock_ids, cosmology_ids, priors).
    Pass stats=['flat_st_joint'] or ['flat_joint'] to select joint summaries;
    constituent blocks remain available. No compressor is refitted.
    """
    import pandas as pd
    from .workflow import DEFAULT_SBI_CSV, load_bundle
    from .sbi import (make_spherical_loader, attach_cl_data,
                      validate_graph_cl_compatibility, prepare_sbi_data,
                      stack_sbi_statistics)

    names = list(FLAT_ST_BLOCK_SIZES)
    joint, joint_cl = 'flat_st_joint', 'flat_joint'
    chosen = (names + [joint] + ([joint_cl] if cl_compression_source_path is not None else [])
              if stats is None else [stats] if isinstance(stats, str) else list(stats))
    if not chosen or len(set(chosen)) != len(chosen) or any(s not in names + [joint, joint_cl] for s in chosen):
        raise ValueError(f'Choose unique stats from {names + [joint, joint_cl]}.')
    need_cl = joint_cl in chosen
    need_joint = joint in chosen or need_cl
    blocks = names if need_joint else [s for s in names if s in chosen]
    if need_cl and cl_compression_source_path is None:
        raise ValueError('flat_joint requires cl_compression_source_path.')
    if graph_cl_data is not None and not need_cl:
        raise ValueError('graph_cl_data requires flat_joint.')
    bundle = load_bundle(compressed_dv)
    keys = list(bundle['parameter_names'])
    low, high = np.asarray(prior_low, float), np.asarray(prior_high, float)
    if low.shape != (len(keys),) or high.shape != low.shape or not np.isfinite([low, high]).all() or np.any(low >= high):
        raise ValueError(f'Prior bounds must be finite and ordered as {keys}.')
    cca = bundle['cca_models']
    if any(s not in cca or s not in bundle['DV_comp'] for s in blocks):
        raise ValueError('Flat compression bundle is missing requested block models or summaries.')
    pca = bundle.get('pca_models', {})
    if pca_source_path is not None:
        saved = load_bundle(pca_source_path); pca = saved.get('pca_models', saved)

    def frame(value):
        df = value.copy() if isinstance(value, pd.DataFrame) else pd.read_csv(value)
        if df.empty: raise ValueError('SBI/heldout queues must be nonempty.')
        for col in [path_column] + ([cl_path_column] if need_cl else []):
            if col not in df or df[col].isna().any() or df[col].astype(str).str.strip().eq('').any():
                raise ValueError(f'Every queue row needs {col}.')
        return df

    sbi_df = frame(DEFAULT_SBI_CSV if sbi_csv is None else sbi_csv)
    test_df = frame(heldout_csv)
    kwargs = dict(compression='cca', test_df=test_df, seed=seed,
                  train_frac=train_frac, val_frac=val_frac, verbose=verbose)
    if verbose: print('Preparing flat ST with frozen PCA/CCA...', flush=True)
    data = prepare_sbi_data(sbi_df, low, high, compression_source=bundle,
                            stat_tag='flatst', stats=blocks, path_column=path_column,
                            raw_loader=make_flat_st_loader(cca, pca, path_column, stats=blocks,
                                                          layout=bundle.get('flat_st_layout')), **kwargs)
    if need_joint:
        stack_sbi_statistics(data, names, name=joint, verbose=verbose)
    if need_cl:
        cl_bundle = load_bundle(cl_compression_source_path)
        if list(cl_bundle['parameter_names']) != keys:
            raise ValueError('Cl and flat parameter column order must match.')
        cl_models = cl_bundle['cca_models']
        if 'cl' not in cl_models or 'cl' not in cl_bundle['DV_comp']:
            raise ValueError('Need frozen Cl CCA model and compressed Cl summaries.')
        cl_data = prepare_sbi_data(sbi_df, low, high, compression_source=cl_bundle,
                                   stat_tag='graphst', stats=['cl'], path_column=cl_path_column,
                                   raw_loader=make_spherical_loader(cl_models, path_column=cl_path_column,
                                                                    stats=['cl']), **kwargs)
        attach_cl_data(data, cl_data)
        stack_sbi_statistics(data, ['cl', joint], name=joint_cl, verbose=verbose)
        if graph_cl_data is not None:
            validate_graph_cl_compatibility(data, graph_cl_data)
    return data
