# this file contains functions for neural compression training
import numpy as np
import numpy as np
import os
import re
import json
import math
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Callable
import h5py
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

# Helper functions
def split_spherical_st(DV_st, reference=None):
    names = ("S1", "P00", "C01", "C11")
    sizes = dict(zip(names, (30, 30, 375, 6875)))
    pairs = [(i, j) for i in range(4) for j in range(i, 4)]
    if reference is not None:
        arrays = {k: np.asarray(reference[k]) for k in names}
        n_pairs = arrays["S1"].shape[0] if arrays["S1"].ndim == 2 else 0
        if not n_pairs or any(a.ndim != 2 or a.shape[0] != n_pairs for a in arrays.values()):
            raise ValueError("Reference blocks must be 2-D with the same positive pair count.")
        sizes = {k: a.shape[1] for k, a in arrays.items()}
        pairs = reference.get("pair_index")
        if pairs is not None and len(pairs) != n_pairs:
            raise ValueError("Reference pair_index disagrees with block shapes.")
    else:
        n_pairs = len(pairs)
    X = np.asarray(DV_st)
    X = X[None, :] if X.ndim == 1 else X
    width = sum(sizes.values())
    if X.ndim != 2 or X.shape[1] != n_pairs * width:
        raise ValueError(f"Expected (N_mocks, {n_pairs * width}), got {X.shape}.")
    by_pair = X.reshape(X.shape[0], n_pairs, width)
    blocks, slices, start = {}, {}, 0
    for name, size in sizes.items():
        slices[name] = slice(start, start + size)
        blocks[name] = by_pair[..., slices[name]].reshape(X.shape[0], n_pairs * size)
        start += size
    return blocks, dict(block_sizes=sizes, per_pair_slices=slices,
                        n_pairs=n_pairs, pair_index=pairs, features_per_pair=width,
                        aliases={"S2": "P00", "S3": "C01", "S4": "C11"})
'''
def discover_cl_st_files(run_queue_csv, stat_tag, tomo, use_des_y6_mocks: bool = True, test_df=None):
    """
    Discover existing Cl+ST measurement files listed in a run-queue CSV.

    Parameters
    ----------
    run_queue_csv : str, Path, or pandas.DataFrame
        Run queue CSV, or an already-loaded DataFrame.

        Expected columns:
            graphst -> 'path_measurement'
            sphst   -> 'path_measurement_sph'

    stat_tag : {'graphst', 'sphst'}
        Which scattering-transform output to discover.

    tomo : sequence of int
        Tomographic bins, e.g. [0, 1, 2, 3].

    use_des_y6_mocks : bool
        True: DES Y6 baryonified filenames in <cosmology> folders.
        False: NG DES-decade filenames in <cosmology>_r<rotation>_n<noise> folders.

    test_df
        Separate test queue DataFrame or CSV path, with the same measurement
        columns (and NG parameter columns) as run_queue_csv. When supplied,
        return a combined DataFrame carrying _is_test membership. Pass it
        directly to load_cl_st_dataset without test_run_queue_csv.

    Returns
    -------
    files
        DES Y6: sorted list[Path], unchanged. NG: DataFrame with columns
        path_measurement and the original parameter columns, sorted by measurement path.
        Pass this return value directly to load_cl_st_dataset().
    """
    stat_tag = str(stat_tag).lower()
    path_columns = {
        "graphst": "path_measurement",
        "sphst": "path_measurement_sph",
        "flatst": "path_measurement_flat",
    }
    if stat_tag not in path_columns:
        raise ValueError(f"Unsupported stat_tag: {stat_tag!r}")
    if test_df is not None:
        # Discover each source using exactly the same filtering rules.
        train_files = discover_cl_st_files(run_queue_csv, stat_tag, tomo, use_des_y6_mocks)
        test_files = discover_cl_st_files(test_df, stat_tag, tomo, use_des_y6_mocks)
        def as_frame(found, is_test):
            frame = (pd.DataFrame({"path_measurement": [str(fp) for fp in found]})
                     if use_des_y6_mocks else found.copy())
            frame["_is_test"] = is_test
            return frame
        combined = pd.concat([as_frame(train_files, False), as_frame(test_files, True)], ignore_index=True)
        combined = combined.sort_values("path_measurement").reset_index(drop=True)
        if combined["path_measurement"].duplicated().any():
            raise ValueError("Training/validation and test queues contain overlapping measurement paths.")
        if not combined["_is_test"].any():
            raise RuntimeError("No test measurement files survived discovery; check paths, statistic and tomography.")
        source_test = pd.read_csv(test_df) if isinstance(test_df, (str, Path)) else test_df
        #test_column = "path_measurement" if str(stat_tag).lower() == "graphst" else "path_measurement_sph"
        test_column = path_columns[stat_tag]
        if "cosmology_id" in source_test.columns:
            ids = source_test["cosmology_id"]
            if ids.isna().any() or ids.astype(str).str.strip().eq("").any():
                raise ValueError("test_df contains missing or blank cosmology_id values.")
            expected_ids = ids.astype(str).str.strip().tolist()
        else:
            expected_ids = [Path(str(fp)).parent.name for fp in source_test[test_column].dropna()]
        combined.attrs["expected_test_cosmologies"] = expected_ids
        return combined

    # Accept either a CSV path or an already-loaded DataFrame.
    if isinstance(run_queue_csv, (str, Path)):
        run_queue = pd.read_csv(run_queue_csv)
    elif isinstance(run_queue_csv, pd.DataFrame):
        run_queue = run_queue_csv
    else:
        raise TypeError(
            "run_queue_csv must be a CSV path or pandas.DataFrame"
        )

    # Column containing the exact expected output path.
    column = path_columns[stat_tag]

    if column not in run_queue.columns:
        raise ValueError(
            f"Run queue does not contain required column {column!r}"
        )

    prefix = (f"cl+{stat_tag}_baryonified_" if use_des_y6_mocks
              else f"cl+{stat_tag}_ng_des_decade_")
    tomo_tag = "tomo_" + "-".join(str(x) for x in tomo)

    files = []

    ng_rows = []
    for _, row in run_queue.dropna(subset=[column]).iterrows():
        value = row[column]

        path = Path(str(value))

        # Require the filename to correspond to the requested
        # statistic and tomography.
        if not path.name.startswith(prefix):
            continue

        if not path.name.endswith(f"_{tomo_tag}.npy"):
            continue

        # Only return files that actually exist.
        if not path.is_file():
            continue

        if not use_des_y6_mocks:
            record = row.to_dict()
            record["path_measurement"] = str(path)
            ng_rows.append(record)
        files.append(path)

    # Remove duplicates and return deterministic ordering.
    files = sorted(set(files))
    if use_des_y6_mocks:
        return files
    result = pd.DataFrame(ng_rows, columns=list(dict.fromkeys([*run_queue.columns, "path_measurement"])))
    if result.empty:
        return result
    # Identical duplicate rows are harmless; conflicting parameter rows are not.
    result = result.drop_duplicates().sort_values("path_measurement").reset_index(drop=True)
    if result["path_measurement"].duplicated().any():
        raise ValueError("Conflicting NG rows for the same measurement path.")
    return result
'''
def _compute_S8(params: dict) -> float:
    om = float(params["Omega_m"])
    s8 = float(params["sigma_8"])
    return s8 * math.sqrt(om / 0.3)
 
 
def _safe_get_param(params: dict, key: str, tomo_indices: List[int]) -> List[float]:
    """
    Return a list of floats for `key` extracted from sims_pars.
 
    • S8 is computed on the fly from Omega_m and sigma_8.
    • Scalar / 0-d array keys  →  single-element list.
    • 1-D array keys           →  elements at positions given by tomo_indices.
    """
    if key == "S8":
        return [float(params["S8"]) if "S8" in params else _compute_S8(params)]
 
    if key not in params:
        raise KeyError(key)
 
    val = params[key]
 
    if np.ndim(val) == 0:
        return [float(val)]
 
    arr = np.asarray(val).ravel()
    return [float(arr[t]) for t in tomo_indices if t < len(arr)]




def discover_cl_st_files(run_queue_csv, stat_tag, tomo,
                         use_des_y6_mocks: bool = True, test_df=None):
    """Discover measurements while preserving the original Cl file path.

    NG and flatst return queue rows with path_measurement pointing to the
    selected statistic and path_measurement_cl preserving the Cl source.
    DES Y6 graphst/sphst retain the existing list[Path] return convention.
    A separate test_df adds _is_test and expected_test_cosmologies.
    """
    stat_tag = str(stat_tag).lower()
    path_columns = {'graphst': 'path_measurement', 'sphst': 'path_measurement_sph',
                    'flatst': 'path_measurement_flat'}
    if stat_tag not in path_columns:
        raise ValueError(f'stat_tag must be one of {tuple(path_columns)}, got {stat_tag!r}')
    column = path_columns[stat_tag]

    def queue_frame(value):
        if isinstance(value, (str, os.PathLike)):
            return pd.read_csv(value)
        if isinstance(value, pd.DataFrame):
            return value
        raise TypeError('Run queue must be a CSV path or pandas.DataFrame.')

    if test_df is not None:
        frames = []
        for source, held in ((run_queue_csv, False), (test_df, True)):
            found = discover_cl_st_files(source, stat_tag, tomo, use_des_y6_mocks)
            frame = (found.copy() if isinstance(found, pd.DataFrame) else
                     pd.DataFrame({'path_measurement': [str(fp) for fp in found]}))
            frame['_is_test'] = held
            frames.append(frame)
        combined = pd.concat(frames, ignore_index=True)
        combined = combined.sort_values('path_measurement').reset_index(drop=True)
        if combined['path_measurement'].duplicated().any():
            raise ValueError('Training/validation and test queues contain overlapping measurement paths.')
        if not combined['_is_test'].any():
            raise RuntimeError('No test measurement files survived discovery; check paths, statistic and tomography.')
        source_test = queue_frame(test_df)
        if 'cosmology_id' in source_test:
            ids = source_test['cosmology_id']
            if ids.isna().any() or ids.astype(str).str.strip().eq('').any():
                raise ValueError('test_df contains missing or blank cosmology_id values.')
            expected_ids = ids.astype(str).str.strip().tolist()
        else:
            expected_ids = [Path(str(fp)).parent.name for fp in source_test[column].dropna()]
        combined.attrs['expected_test_cosmologies'] = expected_ids
        return combined

    queue = queue_frame(run_queue_csv)
    if column not in queue:
        raise ValueError(f'Run queue does not contain required column {column!r}.')
    prefix = (f'cl+{stat_tag}_baryonified_' if use_des_y6_mocks else
              f'cl+{stat_tag}_ng_des_decade_')
    suffix = '_tomo_' + '-'.join(str(t) for t in tomo) + '.npy'
    return_frame = not use_des_y6_mocks or stat_tag == 'flatst'
    paths, records = [], []
    for _, row in queue.dropna(subset=[column]).iterrows():
        path = Path(str(row[column]))
        if not path.name.startswith(prefix) or not path.name.endswith(suffix) or not path.is_file():
            continue
        paths.append(path)
        if return_frame:
            record = row.to_dict()
            cl_source = record.get('path_measurement_cl')
            if pd.isna(cl_source) or not str(cl_source).strip():
                cl_source = record.get('path_measurement')
            # Save the original Cl source BEFORE assigning the selected ST path.
            record['path_measurement_cl'] = cl_source
            record['path_measurement'] = str(path)
            records.append(record)
    if not return_frame:
        return sorted(set(paths))
    columns = list(dict.fromkeys([*queue.columns, 'path_measurement', 'path_measurement_cl']))
    result = pd.DataFrame(records, columns=columns)
    if result.empty:
        return result
    result = result.drop_duplicates().sort_values('path_measurement').reset_index(drop=True)
    if result['path_measurement'].duplicated().any():
        raise ValueError('Conflicting rows for the same measurement path.')
    return result


def load_cl_st_dataset(
    files, parameters_keys: List[str], tomo: List[int] = None,
    stat_tag: str = 'graphst', train_frac: float = 0.70, val_frac: float = 0.15,
    split_seed: int = 42, cosmology_id_fn: Optional[Callable[[Path], str]] = None,
    test_run_queue_csv=None, use_des_y6_mocks: bool = True,
) -> Tuple[Dict[str, np.ndarray], np.ndarray, List[Path], Dict[str, np.ndarray]]:
    """Load Cl and graph/spherical/flat ST; split by cosmology.

    Drop-in replacement: reuses _flatten_cl, _flatten_st, _safe_get_param.
    graphst/sphst preserve the existing path_measurement input convention.
    flatst reads path_measurement_flat and the saved flat_st key. If Cl is
    absent, load it from the same row's preserved path_measurement_cl file.
    Raw queue DataFrames may use path_measurement as the Cl source directly.
    Re-run discovery from the original queues if an older discovered frame
    overwrote path_measurement without preserving path_measurement_cl.
    DES Y6 also accepts a path list if each file already contains Cl.
    NG requires a DataFrame with the requested parameter columns.
    Returns DV (cl, st, cl_st), P, valid_files, split as before.
    """
    st_keys = {'graphst': 'graph_st', 'sphst': 'spherical_st', 'flatst': 'flat_st'}
    if stat_tag not in st_keys:
        raise ValueError(f'stat_tag must be one of {tuple(st_keys)}, got {stat_tag!r}')
    st_key = st_keys[stat_tag]
    path_column = 'path_measurement_flat' if stat_tag == 'flatst' else 'path_measurement'
    # Preserve row alignment before converting the DataFrame to file paths.
    cl_sources = {}
    if isinstance(files, pd.DataFrame):
        if path_column not in files.columns:
            raise ValueError(f'Discovery DataFrame requires {path_column}.')
        cl_column = ('path_measurement_cl' if 'path_measurement_cl' in files.columns
                     else 'path_measurement')
        if stat_tag == 'flatst' and cl_column in files.columns:
            for st_path, cl_path in zip(files[path_column], files[cl_column]):
                if pd.isna(cl_path) or not str(cl_path).strip():
                    continue
                st_path, cl_path = (Path(str(st_path)), Path(str(cl_path)))
                if st_path in cl_sources and cl_sources[st_path] != cl_path:
                    raise ValueError(f'Conflicting Cl sources for {st_path}.')
                cl_sources[st_path] = cl_path
    expected_test_ids = files.attrs.get('expected_test_cosmologies') if isinstance(files, pd.DataFrame) else None
    if isinstance(files, pd.DataFrame) and '_is_test' in files.columns:
        if not pd.api.types.is_bool_dtype(files['_is_test']) or files['_is_test'].isna().any():
            raise ValueError('_is_test must contain non-missing boolean values.')
        id_fn = cosmology_id_fn or (lambda fp: fp.parent.name)
        held_ids = [str(id_fn(Path(str(fp)))) for fp in files.loc[files['_is_test'], path_column]]
        if test_run_queue_csv is not None:
            raise ValueError('Separate test_df already defines the test set; omit test_run_queue_csv.')
        test_run_queue_csv = pd.DataFrame({'cosmology_id': held_ids})
    if use_des_y6_mocks and isinstance(files, pd.DataFrame):
        files = [Path(str(fp)) for fp in files[path_column]]
    if tomo is None:
        tomo = [0, 1, 2, 3]
    if not 0.0 < train_frac < 1.0:
        raise ValueError('train_frac must be between 0 and 1.')
    if not 0.0 <= val_frac < 1.0:
        raise ValueError('val_frac must be between 0 and 1.')
    if test_run_queue_csv is None and train_frac + val_frac >= 1.0:
        raise ValueError('train_frac + val_frac must be < 1 so that a test set remains.')

    def normalize_id(value):
        value = str(value).strip()
        if use_des_y6_mocks:
            return value
        return re.sub('_r\\d+_n\\d+$', '', value)
    requested_test_cosmologies = None
    if test_run_queue_csv is not None:
        if isinstance(test_run_queue_csv, pd.DataFrame):
            queue = test_run_queue_csv
        elif isinstance(test_run_queue_csv, (str, os.PathLike)):
            queue = pd.read_csv(test_run_queue_csv)
        else:
            raise TypeError('test_run_queue_csv must be a CSV path or pandas.DataFrame')
        if 'cosmology_id' not in queue.columns:
            raise ValueError("Test run queue must contain a 'cosmology_id' column.")
        ids = queue['cosmology_id']
        if ids.isna().any() or ids.astype(str).str.strip().eq('').any():
            raise ValueError('Test run queue contains missing or blank cosmology_id values.')
        requested_test_cosmologies = np.unique([normalize_id(x) for x in ids])
        if not requested_test_cosmologies.size:
            raise ValueError('Test run queue contains no cosmology IDs.')
    if cosmology_id_fn is None:
        cosmology_id_fn = lambda fp: fp.parent.name
    cl_list: List[np.ndarray] = []
    st_list: List[np.ndarray] = []
    params_list: List[List[float]] = []
    valid_files: List[Path] = []
    cosmology_ids: List[str] = []
    ng_params = {}
    if not use_des_y6_mocks:
        if not isinstance(files, pd.DataFrame):
            raise TypeError('NG files must be the DataFrame returned by discover_cl_st_files().')
        required_columns = [path_column, *parameters_keys]
        missing = [key for key in required_columns if key not in files.columns]
        if missing:
            raise ValueError(f'NG DataFrame is missing required columns: {missing}')
        rows = files.drop_duplicates()
        if rows[path_column].duplicated().any():
            raise ValueError('Conflicting NG rows for the same measurement path.')
        for _, row in rows.iterrows():
            ng_params[Path(str(row[path_column]))] = row.to_dict()
        files = list(ng_params)
    n_skipped = 0
    for fp in files:
        fp = Path(fp)
        try:
            raw = np.load(fp, allow_pickle=True).item()
        except Exception as e:
            print(f'[load] Cannot read {fp.name}: {e}')
            n_skipped += 1
            continue
        required_keys = [st_key] + ([] if stat_tag == 'flatst' else ['cl'])
        if use_des_y6_mocks:
            required_keys = required_keys + ['sims_pars']
        missing = [key for key in required_keys if key not in raw]
        if missing:
            print(f'[load] {fp.name}: missing key(s) {missing}; skipping.')
            n_skipped += 1
            continue
        cl_path = fp if 'cl' in raw else cl_sources.get(fp)
        if cl_path is None or ('cl' not in raw and cl_path.resolve() == fp.resolve()):
            raise ValueError(
                f'No separate Cl source for {fp}. Older discovery overwrites path_measurement '
                'with the flat path. Re-run the updated discover_cl_st_files on the ORIGINAL '
                'run/test queues to preserve path_measurement_cl, then reload the dataset.')
        try:
            cl_raw = raw if 'cl' in raw else np.load(cl_path, allow_pickle=True).item()
            if 'cl' not in cl_raw:
                raise KeyError(f"Cl source {cl_path} has no 'cl' key; available keys: {list(cl_raw)}")
            # cl is (binned_cl, bins): retain the spectra and exclude the bins.
            cl_vec = _flatten_cl(cl_raw['cl'][0])
        except Exception as e:
            print(f"[load] {fp.name}: cannot load/flatten 'cl' from {cl_path}: {e}; skipping.")
            n_skipped += 1
            continue
        try:
            st_vec = _flatten_st(raw[st_key])
        except Exception as e:
            print(f"[load] {fp.name}: cannot flatten 'st': {e}; skipping.")
            n_skipped += 1
            continue
        if not np.all(np.isfinite(cl_vec)) or not np.all(np.isfinite(st_vec)):
            print(f'[load] NaN/inf in {fp.name}; skipping.')
            n_skipped += 1
            continue
        try:
            if use_des_y6_mocks:
                sim_params = raw['sims_pars']
            else:
                sim_params = ng_params[fp]
            missing_params = [key for key in parameters_keys if key not in sim_params and (not (key == 'S8' and {'Omega_m', 'sigma_8'} <= sim_params.keys()))]
            if missing_params:
                raise KeyError(f'Missing requested parameters: {missing_params}')
            p_vec: List[float] = []
            for key in parameters_keys:
                p_vec.extend(_safe_get_param(sim_params, key, tomo))
            if not use_des_y6_mocks and (not p_vec or not np.all(np.isfinite(p_vec))):
                raise ValueError('Requested NG parameters contain missing or non-finite values.')
        except (KeyError, OSError, ValueError, TypeError, IndexError) as e:
            print(f'[load] Invalid cosmological parameters for {fp.name}: {e}; skipping.')
            n_skipped += 1
            continue
        cl_list.append(cl_vec)
        st_list.append(st_vec)
        params_list.append(p_vec)
        valid_files.append(fp)
        cosmology_ids.append(normalize_id(cosmology_id_fn(fp)))
    if n_skipped:
        print(f'[load] Skipped {n_skipped} file(s).')
    if not cl_list:
        raise RuntimeError('No valid files were loaded. Check paths and file format.')
    cl = np.vstack(cl_list).astype(np.float64)
    st = np.vstack(st_list).astype(np.float64)
    DV = {'cl': cl, 'st': st, 'cl_st': np.hstack([cl, st])}
    P = np.asarray(params_list, dtype=np.float64)
    cosmology_ids = np.asarray(cosmology_ids)
    unique_cosmologies = np.unique(cosmology_ids)
    n_cosmo = len(unique_cosmologies)
    if n_cosmo < 3:
        raise RuntimeError(f'Need at least 3 unique cosmologies for train/val/test; found {n_cosmo}.')
    rng = np.random.default_rng(split_seed)
    if requested_test_cosmologies is None:
        shuffled_cosmologies = rng.permutation(unique_cosmologies)
        n_train_cosmo = int(np.floor(train_frac * n_cosmo))
        n_val_cosmo = int(np.floor(val_frac * n_cosmo))
        train_cosmologies = shuffled_cosmologies[:n_train_cosmo]
        val_cosmologies = shuffled_cosmologies[n_train_cosmo:n_train_cosmo + n_val_cosmo]
        test_cosmologies = shuffled_cosmologies[n_train_cosmo + n_val_cosmo:]
    else:
        test_cosmologies = np.intersect1d(unique_cosmologies, requested_test_cosmologies)
        missing = np.setdiff1d(requested_test_cosmologies, unique_cosmologies)
        if missing.size:
            print(f'[split] {missing.size} requested test cosmologies have no loaded mocks: {missing.tolist()}')
        if not test_cosmologies.size:
            raise RuntimeError('No requested test cosmologies have valid loaded mocks.')
        remaining = rng.permutation(np.setdiff1d(unique_cosmologies, test_cosmologies))
        n_train_cosmo = int(np.floor(train_frac / (train_frac + val_frac) * len(remaining)))
        train_cosmologies = remaining[:n_train_cosmo]
        val_cosmologies = remaining[n_train_cosmo:]
    if expected_test_ids is not None:
        expected = np.unique([normalize_id(x) for x in expected_test_ids])
        missing = np.setdiff1d(expected, test_cosmologies)
        extra = np.setdiff1d(test_cosmologies, expected)
        if missing.size or extra.size:
            raise RuntimeError(f'Test cosmologies do not exactly match test_df: missing={missing.tolist()}, extra={extra.tolist()}')
        print(f'[split] Exact test_df cosmology match verified: {len(expected)} cosmologies.')
    if min(len(train_cosmologies), len(val_cosmologies), len(test_cosmologies)) < 1:
        raise RuntimeError('Split fractions and test queue result in an empty train/val/test set.')
    train_idx = np.flatnonzero(np.isin(cosmology_ids, train_cosmologies))
    val_idx = np.flatnonzero(np.isin(cosmology_ids, val_cosmologies))
    test_idx = np.flatnonzero(np.isin(cosmology_ids, test_cosmologies))
    assert len(np.intersect1d(train_cosmologies, val_cosmologies)) == 0
    assert len(np.intersect1d(train_cosmologies, test_cosmologies)) == 0
    assert len(np.intersect1d(val_cosmologies, test_cosmologies)) == 0
    all_idx = np.concatenate([train_idx, val_idx, test_idx])
    assert len(all_idx) == len(valid_files)
    assert len(np.unique(all_idx)) == len(valid_files)
    split = {'train_idx': train_idx, 'val_idx': val_idx, 'test_idx': test_idx, 'cosmology_ids': cosmology_ids, 'train_cosmologies': train_cosmologies, 'val_cosmologies': val_cosmologies, 'test_cosmologies': test_cosmologies}
    print(f"[load] Loaded {len(valid_files)} mocks\n       unique cosmologies = {n_cosmo}\n       cl shape    = {DV['cl'].shape}\n       st shape    = {DV['st'].shape}\n       cl_st shape = {DV['cl_st'].shape}\n       P shape     = {P.shape}")
    print(f'\n[split] cosmology-level split\n        train: {len(train_cosmologies):4d} cosmologies / {len(train_idx):4d} mocks\n        val:   {len(val_cosmologies):4d} cosmologies / {len(val_idx):4d} mocks\n        test:  {len(test_cosmologies):4d} cosmologies / {len(test_idx):4d} mocks')
    return (DV, P, valid_files, split)


# ─────────────────────────────────────────────────────────────────────────────
# DATA VECTOR HELPERS
# ─────────────────────────────────────────────────────────────────────────────
 
def _flatten_cl(cl_raw) -> np.ndarray:
    """
    Convert the 'cl' entry of a loaded dict to a flat 1-D float64 array.
 
    The entry is a tuple of arrays (one per tomographic pair).
    Each element is cast to float64 and concatenated in order.
    """
    parts = []
    for arr in cl_raw:
        parts.append(np.asarray(arr, dtype=np.float64).ravel())
    return np.concatenate(parts)
 
 
def _flatten_st(st_raw) -> np.ndarray:
    """
    Convert the 'st' entry of a loaded dict to a flat 1-D float64 array.
 
    st_raw has shape (n_pairs, n_st_features).
    The full matrix is ravelled row-major: [pair0_feat0, pair0_feat1, ..., pair9_featN].
    """
    return np.asarray(st_raw, dtype=np.float64).ravel()




# --------------------------------------- #
# Neural Compressor
# --------------------------------------- #
# these are copied over from original notebook
class MLP(nn.Module):
    """Trunk + linear skip connection to reduce collapse-to-mean."""
 
    def __init__(self, input_dim: int, widths=(256, 128, 128, 64), p_drop: float = 0.10):
        super().__init__()
        layers = []
        d = input_dim
        for w in widths:
            layers += [nn.Linear(d, w), nn.LeakyReLU(0.1)]
            if p_drop > 0:
                layers.append(nn.Dropout(p_drop))
            d = w
        self.trunk = nn.Sequential(*layers)
        self.head  = nn.Linear(d, 1)
        self.skip  = nn.Linear(input_dim, 1)
        nn.init.zeros_(self.head.bias)
        nn.init.zeros_(self.skip.bias)
 
    def forward(self, x):
        return self.head(self.trunk(x)) + self.skip(x)
 
 
def set_all_seeds(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
 
 
def _build_model_and_optim(input_dim: int, *, lr=5e-4, weight_decay=1e-2,
                           p_drop=0.10, device=None, widths=(256, 128, 128, 64)):
    device = torch.device(device if device is not None else
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    model = MLP(input_dim, widths=widths, p_drop=p_drop).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.999), eps=1e-8
    )
    return model, optimizer


def train_one_target(
    X_trn_s: np.ndarray,
    y_trn_s: np.ndarray,
    X_val_s: np.ndarray,
    y_val_s: np.ndarray,
    input_dim: int,
    seed: int = 42,
    collapse_std_thresh: float = 1e-3,
    *, epochs=1_000, batch_size=64, lr=5e-4, patience=50,
    weight_decay=1e-2, p_drop=0.10, grad_clip=1.0, device=None,
    widths=(256, 128, 128, 64), constant_lr: bool = False,
) -> Tuple[nn.Module, float]:
    """Train with fixed lr if constant_lr=True; otherwise use existing OneCycleLR."""
 
    device = torch.device(device if device is not None else
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    set_all_seeds(seed)

    trn_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_trn_s).float(),
                      torch.from_numpy(y_trn_s).float().unsqueeze(1)),
        batch_size=batch_size, shuffle=True, drop_last=False,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_val_s).float(),
                      torch.from_numpy(y_val_s).float().unsqueeze(1)),
        batch_size=batch_size, shuffle=False, drop_last=False,
    )
 
    model, optimizer = _build_model_and_optim(
        input_dim, lr=lr, weight_decay=weight_decay, p_drop=p_drop, device=device, widths=widths
    )
    scheduler = None if constant_lr else torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, epochs=epochs, steps_per_epoch=len(trn_loader),
        pct_start=0.1, anneal_strategy="cos", div_factor=10.0, final_div_factor=100.0,
    )
    criterion = nn.SmoothL1Loss(beta=1.0)
 
    best_loss  = float("inf")
    best_state = None
    no_improve = 0
    best_epoch = None
    history = {"epoch": [], "train_loss": [], "val_loss": [], "restarts": []}
 
    for epoch in range(1, epochs + 1):
        # ── train ──
        model.train()
        trn_loss = 0.0
        for xb, yb in trn_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            trn_loss += loss.item() * xb.size(0)
        trn_loss /= len(trn_loader.dataset)
 
        # ── validate ──
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                val_loss += criterion(model(xb), yb).item() * xb.size(0)
        val_loss /= len(val_loader.dataset)
        history["epoch"].append(epoch)
        history["train_loss"].append(float(trn_loss))
        history["val_loss"].append(float(val_loss))
 
        # ── collapse detection (early epochs) ──
        if epoch <= max(10, epochs // 10):
            with torch.no_grad():
                xb0, _ = next(iter(val_loader))
                pv = model(xb0.to(device)).view(-1)
                if pv.std().item() < collapse_std_thresh:
                    print(f"  [collapse @ epoch {epoch}] reinit")
                    set_all_seeds(seed + epoch + 12345)
                    model, optimizer = _build_model_and_optim(
                        input_dim, lr=lr, weight_decay=weight_decay, p_drop=p_drop,
                        device=device, widths=widths
                    )
                    scheduler = None if constant_lr else torch.optim.lr_scheduler.OneCycleLR(
                        optimizer, max_lr=lr, epochs=epochs,
                        steps_per_epoch=len(trn_loader),
                        pct_start=0.1, anneal_strategy="cos",
                        div_factor=10.0, final_div_factor=100.0,
                    )
                    history["restarts"].append(epoch)
                    best_epoch = None
                    best_loss  = float("inf")
                    best_state = None
                    no_improve = 0
                    continue
 
        # ── early stopping ──
        if val_loss < best_loss - 1e-8:
            best_epoch = epoch
            best_loss  = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
 
        if epoch % 50 == 0 or epoch == 1:
            print(f"  [epoch {epoch:4d}] lr={optimizer.param_groups[0]['lr']:.2e}  "
                  f"train={trn_loss:.4e}  val={val_loss:.4e}")
 
        if no_improve >= patience:
            print(f"  [early stop] best_val={best_loss:.4e} (epoch {epoch - patience})")
            break
 
    if best_state is not None:
        model.load_state_dict(best_state)
    history.update(best_epoch=best_epoch, seed=int(seed), loss="standardized SmoothL1",
                   constant_lr=bool(constant_lr), requested_lr=float(lr))
    model.training_history = history
    return model, best_loss
 
 
def train_select_best_seed(
    X_trn_s, y_trn_s, X_val_s, y_val_s, input_dim, seeds=None,
    *, seed=42, n_seeds=5, epochs=1_000, batch_size=64, lr=5e-4, patience=50,
    weight_decay=1e-2, p_drop=0.10, grad_clip=1.0, device=None,
    widths=(256, 128, 128, 64), constant_lr: bool = False,
) -> Tuple[nn.Module, dict]:
    seeds = list(range(seed, seed + n_seeds) if seeds is None else seeds)
    if not seeds:
        raise ValueError("At least one training seed is required.")
    best: dict = {"seed": None, "val": float("inf"), "model": None}
    for s in seeds:
        m, v = train_one_target(X_trn_s, y_trn_s, X_val_s, y_val_s, input_dim, seed=int(s),
            epochs=epochs, batch_size=batch_size, lr=lr, patience=patience,
            weight_decay=weight_decay, p_drop=p_drop, grad_clip=grad_clip,
            device=device, widths=widths, constant_lr=constant_lr)
        print(f"  [seed {s}] best_val={v:.6e}")
        if v < best["val"]:
            best.update(seed=int(s), val=float(v), model=m)
    print(f"  [selected] seed={best['seed']}  val={best['val']:.6e}")
    return best["model"], best
 
 
def predict_numpy(model: nn.Module, Xs: np.ndarray, device=None) -> np.ndarray:
    device = next(model.parameters()).device if device is None else torch.device(device)
    model.eval()
    with torch.no_grad():
        return model(torch.from_numpy(Xs).float().to(device)).squeeze(1).cpu().numpy()

def make_stat_scaler(
    X: np.ndarray,
    split: Dict[str, np.ndarray],
) -> dict:
    """
    Build an X-scaler using the cosmology-level train/val/test split
    already created by load_cl_st_dataset().

    IMPORTANT:
    - mean and std are computed from TRAINING mocks only
    - validation and test mocks do not influence scaling
    - train/val/test indices remain common across Cl, ST, and Cl+ST

    Parameters
    ----------
    X
        Data vector array of shape (N, D).

    split
        Dictionary returned by load_cl_st_dataset(), containing
            split["train_idx"]
            split["val_idx"]
            split["test_idx"]

    Returns
    -------
    scaler : dict
        Contains
            x_mu
            x_sd
            trn_idx
            val_idx
            test_idx
            input_dim
    """

    trn_idx = np.asarray(split["train_idx"], dtype=int)
    val_idx = np.asarray(split["val_idx"], dtype=int)
    test_idx = np.asarray(split["test_idx"], dtype=int)

    # ------------------------------------------------------------------
    # Basic consistency checks
    # ------------------------------------------------------------------
    n = X.shape[0]
    for name, idx in [
        ("train", trn_idx),
        ("val", val_idx),
        ("test", test_idx),
    ]:
        if len(idx) == 0:
            raise ValueError(f"{name} split is empty.")
        if np.any(idx < 0) or np.any(idx >= n):
            raise IndexError(
                f"{name} indices are incompatible with X: "
                f"X has {n} rows but {name} contains indices "
                f"from {idx.min()} to {idx.max()}."
            )

    # Make sure no realization appears in more than one set.
    if np.intersect1d(trn_idx, val_idx).size:
        raise ValueError("train_idx and val_idx overlap.")
    if np.intersect1d(trn_idx, test_idx).size:
        raise ValueError("train_idx and test_idx overlap.")
    if np.intersect1d(val_idx, test_idx).size:
        raise ValueError("val_idx and test_idx overlap.")
    all_idx = np.concatenate([trn_idx, val_idx, test_idx])
    if len(np.unique(all_idx)) != len(all_idx):
        raise ValueError(
            "Duplicate mock indices found across train/val/test."
        )
    if len(all_idx) != n:
        raise ValueError(
            f"train+val+test contain {len(all_idx)} mocks, "
            f"but X contains {n} mocks."
        )

    # ------------------------------------------------------------------
    # Fit the scaler on TRAINING SET ONLY
    # ------------------------------------------------------------------
    x_mu = X[trn_idx].mean(axis=0)
    x_sd = X[trn_idx].std(axis=0, ddof=0)

    # Protect against constant data-vector components.
    x_sd[x_sd == 0] = 1.0

    return {
        "x_mu": x_mu,
        "x_sd": x_sd,
        "trn_idx": trn_idx.tolist(),
        "val_idx": val_idx.tolist(),
        "test_idx": test_idx.tolist(),
        "input_dim": int(X.shape[1]),
    }
def save_scaler(scaler: dict, path: Path):
    with open(path, "w") as f:
        json.dump(
            {
                "x_mu": scaler["x_mu"].tolist(),
                "x_sd": scaler["x_sd"].tolist(),
                "trn_idx": scaler["trn_idx"],
                "val_idx": scaler["val_idx"],
                "test_idx": scaler["test_idx"],
                "input_dim": scaler["input_dim"],
            },
            f,
            indent=2,
        )
 
 
def save_model(model: nn.Module, prefix: Path, arch_meta: dict):
    torch.save(model.state_dict(), str(prefix) + "_weights.pt")
    if hasattr(model, "training_history"):
        with open(str(prefix) + "_history.json", "w") as f:
            json.dump(model.training_history, f, indent=2)
    with open(str(prefix) + "_arch.json", "w") as f:
        json.dump(arch_meta, f, indent=2)

def run_compression(
    DV: Dict[str, np.ndarray],
    P: np.ndarray,
    parameters_keys: List[str],
    outdir: Path,
    split: Dict[str, np.ndarray],
    seed: int = 42,
    n_seeds: int = 3,
    *, epochs=1_000, batch_size=64, lr=5e-4, patience=50,
    weight_decay=1e-2, p_drop=0.10, grad_clip=1.0, device=None,
    widths=(256, 128, 128, 64), constant_lr: bool = False, statistics=None,
):
    """
    Train one MLP compressor per (statistic, parameter) pair.

    constant_lr=True keeps AdamW at lr, including after reinitialization.
    constant_lr=False (default) uses OneCycleLR with lr as its maximum.
 
    statistics=None: train every statistic stored in DV (all dictionary keys).
    Pass "st", "cl", ["st"], ["cl"], or a list of other statistic keys to select.
    Pass ["cl", "st", "cl_st"] to also train the joint compressor.
    Every selected key must exist in DV.
    Returned results/scalers/models contain only the selected statistics.
    P columns ordered according to parameters_keys (after tomo expansion).
    """
    available = list(DV)
    statistics = (available if statistics is None else
                  [statistics] if isinstance(statistics, str) else list(statistics))
    if not statistics or len(set(statistics)) != len(statistics):
        raise ValueError("statistics must be nonempty and contain unique keys.")
    invalid = [stat for stat in statistics if stat not in available]
    if invalid:
        raise ValueError(f"Unsupported statistics {invalid}; choose from {available}.")
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    print(f"[compression] Training statistics: {statistics}")
 
    # ── build one X-scaler per statistic (shared across parameters) ──────
    scalers: Dict[str, dict] = {}
    for stat in statistics:
        scalers[stat] = make_stat_scaler(DV[stat], split)
        stat_dir = outdir / stat
        stat_dir.mkdir(parents=True, exist_ok=True)
        save_scaler(scalers[stat], stat_dir / f"scaler_X_{stat}.json")
        print(f"[{stat}] X-scaler saved  (input_dim={scalers[stat]['input_dim']})")
 
    # ── train ─────────────────────────────────────────────────────────────
    results = {}   # stat → param → {rmse_val, rmse_trn}
    models  = {}   # stat → param → nn.Module  (kept in memory for caller)
 
    for stat in statistics:
        results[stat] = {}
        models[stat]  = {}
        stat_dir = outdir / stat
 
        scaler  = scalers[stat]
        x_mu    = scaler["x_mu"]
        x_sd    = scaler["x_sd"]
        Xs      = (DV[stat] - x_mu) / x_sd
 
        trn_idx = np.array(scaler["trn_idx"])
        val_idx = np.array(scaler["val_idx"])
        X_trn_s = Xs[trn_idx]
        X_val_s = Xs[val_idx]
 
        for j, param in enumerate(parameters_keys):
            if j >= P.shape[1]:
                print(f"[{stat}] Column {j} for '{param}' out of range; skipping.")
                continue
 
            print(f"\n{'─'*60}")
            print(f"[{stat}] → {param}  (col {j}/{P.shape[1]-1})")
            print(f"{'─'*60}")
 
            y     = P[:, j]
            y_trn = y[trn_idx]
            y_val = y[val_idx]
 
            y_mu  = float(y_trn.mean())
            y_sd  = float(y_trn.std(ddof=0) or 1.0)
            y_trn_s = (y_trn - y_mu) / y_sd
            y_val_s = (y_val - y_mu) / y_sd
 
            model, info = train_select_best_seed(
                X_trn_s, y_trn_s, X_val_s, y_val_s,
                input_dim=X_trn_s.shape[1],
                seed=seed, n_seeds=n_seeds,
                epochs=epochs, batch_size=batch_size, lr=lr, patience=patience,
                weight_decay=weight_decay, p_drop=p_drop, grad_clip=grad_clip,
                device=device, widths=widths, constant_lr=constant_lr,
            )
 
            model.eval()
            models[stat][param] = model
 
            # ── metrics ──
            y_pred_s = predict_numpy(model, X_val_s)
            y_pred   = y_pred_s * y_sd + y_mu
 
            yt_pred_s = predict_numpy(model, X_trn_s)
            yt_pred   = yt_pred_s * y_sd + y_mu
 
            rmse_val = math.sqrt(float(np.mean((y_pred - y_val) ** 2)))
            rmse_trn = math.sqrt(float(np.mean((yt_pred - y_trn) ** 2)))
            bias_val = float(np.mean(y_pred - y_val))
 
            print(f"  RMSE_val={rmse_val:.4e}  RMSE_trn={rmse_trn:.4e}  Bias_val={bias_val:.4e}")
            results[stat][param] = dict(rmse_val=rmse_val, rmse_trn=rmse_trn)
 
            # ── scatter plot ──
            lo, hi = float(y.min()), float(y.max())
            fig, ax = plt.subplots(figsize=(5, 5))
            ax.scatter(y_val,  np.clip(y_pred,  lo, hi), s=8, alpha=0.6, label="val")
            ax.scatter(y_trn,  np.clip(yt_pred, lo, hi), s=8, alpha=0.4, label="train")
            ax.plot([lo, hi], [lo, hi], "k--", linewidth=1)
            ax.set_xlabel(f"True {param}")
            ax.set_ylabel(f"Predicted {param}")
            ax.set_title(f"{stat} → {param}  (RMSE={rmse_val:.3e})")
            ax.legend()
            fig.tight_layout()
            fig.savefig(stat_dir / f"scatter_{param}.png", dpi=120)
            plt.close(fig)
 
            # ── save model & y-scaler ──
            prefix = stat_dir / f"mlp_{param}"
            save_model(model, prefix, {"input_dim": int(X_trn_s.shape[1]), "arch": "deep", "widths": list(widths), "p_drop": p_drop})
            with open(stat_dir / f"scaler_y_{param}.json", "w") as f:
                json.dump({"y_mu": y_mu, "y_sd": y_sd}, f, indent=2)
 
    # Return results, scalers, and trained models so the caller can plot
    # without reloading everything from disk.
    # models[stat][param] = trained nn.Module (eval mode)
    # scalers is the dict already built above
    return results, scalers, models

# --------------------------------------- #
# Linear Compressor: CCA
# --------------------------------------- #
def compress_cca(DV, P, valid_files, split, param=None, use_sigma8=True, *,
                 parameters_keys=None, statistics=None, n_components=None, 
                 get_ti = False,
                 ridge=1e-6, plot=True, outdir=None):
    """Fit CCA on train rows; compress ALL rows without changing their order.
        if get_ti: do parameter-side cannoncial projection
    """
    from scipy import linalg

    P = np.asarray(P, dtype=float)
    keys = list(parameters_keys) if parameters_keys is not None else ["Omega_m", "S8", "w0"]
    if P.ndim != 2 or P.shape[1] != len(keys) or len(set(keys)) != len(keys):
        raise ValueError("Pass unique, expanded parameters_keys matching every P column.")
    if len(valid_files) != len(P) or not np.isfinite(P).all():
        raise ValueError("valid_files must match P rows, and P must be finite.")
    targets = keys if param is None else ([param] if isinstance(param, str) else list(param))
    if not targets or len(set(targets)) != len(targets) or any(p not in keys for p in targets):
        raise ValueError("param must select unique names present in parameters_keys.")
    statistics = list(DV) if statistics is None else list(statistics)
    if not statistics or any(stat not in DV for stat in statistics):
        raise ValueError("statistics must select keys present in DV.")
    if not np.isfinite(ridge) or ridge < 0:
        raise ValueError("ridge must be a finite, nonnegative number.")
    if n_components is not None and (not isinstance(n_components, (int, np.integer)) or n_components < 1):
        raise ValueError("n_components must be a positive integer or None.")
    indices = {}
    for name in ("train", "val", "test"):
        idx = np.asarray(split[f"{name}_idx"])
        if idx.ndim != 1 or idx.dtype.kind not in "iu" or not idx.size:
            raise ValueError(f"{name}_idx must be a nonempty integer array.")
        if np.any(idx < 0) or np.any(idx >= len(P)):
            raise ValueError(f"{name}_idx contains out-of-range indices.")
        indices[name] = idx.copy()
    if indices["train"].size < 3:
        raise ValueError("CCA requires at least three training mocks.")
    if "cosmology_ids" in split:
        ids = np.asarray(split["cosmology_ids"])
        if ids.shape != (len(P),):
            raise ValueError("cosmology_ids must have one ID per mock.")
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            if np.intersect1d(ids[indices[a]], ids[indices[b]]).size:
                raise ValueError(f"Cosmologies overlap the {a}/{b} splits.")
    train = indices["train"]
    columns = [keys.index(p) for p in targets]
    Y = P[train][:, columns].copy()
    fit_names = targets.copy()
    if use_sigma8 and "S8" in targets:
        if "Omega_m" not in keys or np.any(P[train, keys.index("Omega_m")] <= 0):
            raise ValueError("S8 -> sigma8 requires a positive training Omega_m column.")
        j = targets.index("S8")
        Y[:, j] /= np.sqrt(P[train, keys.index("Omega_m")] / 0.3)
        fit_names[j] = "sigma8"
    p_mu, p_sd = Y.mean(axis=0), Y.std(axis=0)
    constant_targets = np.ptp(Y, axis=0) == 0
    p_sd[constant_targets] = 1.0
    Y = (Y - p_mu) / p_sd
    Y[:, constant_targets] = 0.0
    target_rank = np.linalg.matrix_rank(Y)
    if target_rank == 0:
        raise ValueError("Selected training parameters are all constant.")
    cp = Y.T @ Y / (len(train) - 1)
    cp += ridge * np.eye(len(targets))
    result = dict(DV_comp={}, params=P.copy(), parameter_names=keys,
                  valid_files=list(valid_files), split=split,
                  **{f"{name}_idx": idx for name, idx in indices.items()},
                  cca_models={}, diagnostics={})
    if outdir is not None:
        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)
    for stat in statistics:
        X = np.asarray(DV[stat], dtype=float)
        if X.ndim != 2 or X.shape[0] != len(P) or not np.isfinite(X).all():
            raise ValueError(f"{stat}: expected finite DV with shape (len(P), D).")
        scaler = make_stat_scaler(X, split)  # also checks row overlap/coverage
        active = np.ptp(X[train], axis=0) > 0
        if not active.any():
            raise ValueError(f"{stat}: all training DV features are constant.")
        Xs = (X - scaler["x_mu"]) / scaler["x_sd"]
        Xt = Xs[train][:, active]
        _, singular_values, vt = linalg.svd(Xt, full_matrices=False)
        tol = singular_values[0] * max(Xt.shape) * np.finfo(float).eps
        basis = vt[singular_values > tol].T
        Xt = Xt @ basis
        cd = Xt.T @ Xt / (len(train) - 1)
        cd += ridge * np.eye(cd.shape[0])
        cpd = Y.T @ Xt / (len(train) - 1)
        max_components = min(target_rank, cd.shape[0], len(train) - 1)
        k = max_components if n_components is None else n_components
        if k > max_components:
            raise ValueError(f"{stat}: n_components cannot exceed {max_components}.")
        try:
            explained = cpd.T @ linalg.solve(cp, cpd, assume_a="pos")
            residual_cov = cd - explained
            residual_cov = (residual_cov + residual_cov.T) / 2
            eigenvalues, vectors = linalg.eigh(
                cd, residual_cov, subset_by_index=[cd.shape[0] - k, cd.shape[0] - 1])
        except linalg.LinAlgError as exc:
            raise ValueError(f"{stat}: CCA covariance solve failed; increase ridge.") from exc
        eigenvalues, vectors = eigenvalues[::-1], vectors[:, ::-1]
        # Choose reproducible signs and normalize empirical training variance.
        signs = np.sign(vectors[np.argmax(np.abs(vectors), axis=0), np.arange(k)])
        vectors = vectors * signs / (Xt @ vectors).std(axis=0, ddof=1)
        projection = np.zeros((X.shape[1], k))
        projection[active] = basis @ vectors
        compressed = Xs @ projection

        mi = 0.5 * np.log(np.maximum(eigenvalues, 1.0))
        result["DV_comp"][stat] = compressed
        result["cca_models"][stat] = dict(
            x_mu=scaler["x_mu"], x_sd=scaler["x_sd"], projection=projection,
            active_features=active, target_names=targets.copy(), fit_parameter_names=fit_names.copy(),
            p_mu=p_mu, p_sd=p_sd, eigenvalues=eigenvalues, gaussian_mi=mi,
            ridge=float(ridge), n_components=int(k), use_sigma8=bool(use_sigma8))
        result["diagnostics"][stat] = {}
        # if get_ti then do parameter-side cannonical projection
        if get_ti:
            param_projection = linalg.solve(cp, cpd @ vectors, assume_a="pos")

            # Apply the same parameter transformations used during training
            Y_all = P[:, columns].copy()
            
            if use_sigma8 and "S8" in targets:
                j = targets.index("S8")
                Y_all[:, j] /= np.sqrt(P[:, keys.index("Omega_m")] / 0.3)
            
            Y_all = (Y_all - p_mu) / p_sd
            Y_all[:, constant_targets] = 0.0
            
            # Parameter-side canonical variables for every mock
            t = Y_all @ param_projection
            
            # Normalize using training mocks only
            t_sd = t[train].std(axis=0, ddof=1)
            t /= np.where(t_sd > 0, t_sd, 1.0)
            
            # Store
            result["cca_models"][stat]["param_projection"] = param_projection
            result["diagnostics"][stat]["t_canonical"] = t
        for name, idx in indices.items():
            c, p = compressed[idx], P[idx][:, columns]
            c, p = c - c.mean(axis=0), p - p.mean(axis=0)
            denom = np.sqrt(np.sum(c**2, axis=0)[:, None] * np.sum(p**2, axis=0)[None, :])
            constant = (np.ptp(compressed[idx], axis=0) == 0)[:, None] | (np.ptp(P[idx][:, columns], axis=0) == 0)[None, :]
            pcc = np.full((k, len(targets)), np.nan)
            np.divide(c.T @ p, denom, out=pcc, where=(denom > 0) & ~constant)
            result["diagnostics"][stat][name] = dict(pcc=np.abs(pcc), n_mocks=int(len(idx)),
                                                     parameter_names=targets.copy())
        if plot:
            fig, axes = plt.subplots(1, 2, figsize=(10, 4))
            axes[0].plot(np.arange(1, k + 1), mi, "o-")
            axes[0].set(xlabel="CCA component", ylabel="Gaussian MI (nats)",
                        title=f"{stat}: training MI{' (regularized)' if ridge else ''}")
            image = axes[1].imshow(result["diagnostics"][stat]["test"]["pcc"],
                                   vmin=0, vmax=1, aspect="auto")
            axes[1].set(xticks=np.arange(len(targets)), xticklabels=targets,
                        yticks=np.arange(k), yticklabels=np.arange(1, k + 1),
                        ylabel="CCA component", title="Held-out |Pearson r|")
            fig.colorbar(image, ax=axes[1])
            fig.tight_layout()
            if outdir is not None:
                fig.savefig(outdir / f"cca_{stat}.png", dpi=150)
            plt.show()
            plt.close(fig)
    if outdir is not None:
        np.save(outdir / "compressed_dv_cca.npy", result, allow_pickle=True)
    return result
"""Train-only PCA preprocessing for select spherical ST block."""
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def pca_truncate_stat(DV_parts, stat, split, n_components=50, *,
                      random_state=0, batch_size=128):
    """PCA-truncate selected blocks, fitting exclusively on train_idx.

    Return (reduced_blocks, pipeline) for a string stat, or
    (reduced_blocks, {stat: pipeline}) for a list/tuple of stats.
    Scalar n_components is shared; a list/tuple gives one cutoff per block.
    Unselected blocks and mock ordering are preserved.
    """
    single = isinstance(stat, str)
    stats = [stat] if single else list(stat)
    if (not stats or any(not isinstance(s, str) for s in stats)
            or len(set(stats)) != len(stats)):
        raise ValueError("stat must contain nonempty, unique block names.")
    ranks = (list(n_components) if isinstance(n_components, (list, tuple))
             else [n_components] * len(stats))
    if len(ranks) != len(stats):
        raise ValueError("n_components must have one entry per selected block.")
    if (isinstance(batch_size, (bool, np.bool_))
            or not isinstance(batch_size, (int, np.integer)) or batch_size < 1):
        raise ValueError("batch_size must be a positive integer.")

    blocks = {s: np.asarray(DV_parts[s]) for s in stats}
    for s, X in blocks.items():
        if X.ndim != 2 or not np.isfinite(X).all():
            raise ValueError(f"{s} must be a finite (N_mocks, N_features) array.")
    n_mocks = len(blocks[stats[0]])
    if any(len(X) != n_mocks for X in blocks.values()):
        raise ValueError("Selected blocks must have the same number of mocks.")

    indices = {}
    for name in ("train", "val", "test"):
        idx = np.asarray(split[name + "_idx"])
        if idx.ndim != 1 or idx.dtype.kind not in "iu" or not len(idx):
            raise ValueError(f"{name}_idx must be a nonempty integer vector.")
        if np.any(idx < 0) or np.any(idx >= n_mocks):
            raise ValueError(f"{name}_idx contains out-of-range indices.")
        indices[name] = idx
    all_idx = np.concatenate(list(indices.values()))
    if len(all_idx) != n_mocks or len(np.unique(all_idx)) != n_mocks:
        raise ValueError("Split indices must partition the mocks without overlap.")

    train = indices["train"]
    reduced, models = dict(DV_parts), {}
    for s, k in zip(stats, ranks):
        X = blocks[s]
        max_k = min(len(train) - 1, X.shape[1])
        if (isinstance(k, (bool, np.bool_))
                or not isinstance(k, (int, np.integer)) or not 1 <= k <= max_k):
            raise ValueError(f"{s}: n_components must be an integer from 1 to {max_k}.")
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=k, svd_solver="randomized",
                        whiten=False, random_state=random_state)),
        ])
        model.fit(X[train])
        if not np.isfinite(model["pca"].explained_variance_ratio_).all():
            raise ValueError(f"Training {s} has no usable variance.")
        scores = np.empty((n_mocks, k), dtype=float)
        for start in range(0, n_mocks, batch_size):
            scores[start:start + batch_size] = model.transform(X[start:start + batch_size])
        reduced[s], models[s] = scores, model
    return reduced, models[stats[0]] if single else models



# CCA diagnostic plots
def plot_cca_holdout(
    compressed_dv, P, parameter_names=None, *,
    cca_model, split, subset="test", parameters=None,
    prediction_ridge=1e-3, statistic=None,
    outdir=None, plot_title=None, show=True,
):
    """Plot held-out c_i vs t_i and predicted vs true cosmological parameters.

    Uses the fitted compress_cca() model. No CCA refitting.
    Prediction regression is fitted on training mocks only.
    Returns (fig, diagnostics).
    """
    from scipy import linalg
    C, P = np.atleast_2d(compressed_dv), np.atleast_2d(P)
    names = list(parameter_names)
    targets = list(cca_model["target_names"])
    chosen = targets if parameters is None else list(parameters)
    if any(p not in targets for p in chosen) or not chosen:
        raise ValueError("parameters must be a nonempty subset of CCA targets.")
    if C.shape[0] != P.shape[0] or P.shape[1] != len(names):
        raise ValueError("C and P must have matching rows and parameter names.")
    if not np.isfinite(C).all() or not np.isfinite(P).all():
        raise ValueError("C and P must be finite.")

    train = np.asarray(split["train_idx"])
    idx = np.asarray(split[f"{subset}_idx"])
    if len(train) < 3 or len(idx) < 2:
        raise ValueError("Need >=3 training and >=2 evaluation mocks.")
    if (np.any(train < 0) or np.any(idx < 0)
        or np.any(train >= len(P)) or np.any(idx >= len(P))
        or np.unique(train).size != len(train)
        or np.unique(idx).size != len(idx)):
        raise ValueError("Invalid or duplicate split indices.")
    if subset != "train" and np.intersect1d(train, idx).size:
        raise ValueError("Training and evaluation rows overlap.")

    ntr, k = len(train), C.shape[1]
    cols = [names.index(p) for p in targets]

    # --------------------------------------------------------
    # 1. Reconstruct standardized CCA training targets Y.
    #    Same parameter transformations as compress_cca().
    # --------------------------------------------------------
    Y = P[:, cols].astype(float).copy()

    if cca_model["use_sigma8"] and "S8" in targets:
        j = targets.index("S8")
        om = P[:, names.index("Omega_m")]
        if np.any(om <= 0):
            raise ValueError("Omega_m must be positive for S8 -> sigma8.")
        Y[:, j] /= np.sqrt(om / 0.3)

    Y = (Y - cca_model["p_mu"]) / cca_model["p_sd"]
    Y[:, np.ptp(Y[train], axis=0) == 0] = 0.0

    # --------------------------------------------------------
    # 2. Parameter-side CCA projection:
    #       B = Cp^-1 Cov(Y, C)
    #       T = Y B
    #    Cov(Y,C) = Cpd @ vectors from original CCA.
    # --------------------------------------------------------
    cp = Y[train].T @ Y[train] / (ntr - 1)
    cp += cca_model["ridge"] * np.eye(cp.shape[0])
    cross = Y[train].T @ C[train] / (ntr - 1)
    B = linalg.solve(cp, cross, assume_a="pos")
    T = Y @ B

    # Standardize canonical variates using training rows only.
    def standardize(A):
        mu = A[train].mean(axis=0)
        sd = A[train].std(axis=0, ddof=1)
        return (A - mu) / np.where(sd > 0, sd, 1.0)

    Cz, Tz = standardize(C), standardize(T)

    def corr(a, b):
        if np.std(a) == 0 or np.std(b) == 0:
            return np.nan
        return np.corrcoef(a, b)[0, 1]

    r_train = np.array([
        corr(Tz[train, i], Cz[train, i]) for i in range(k)
    ])
    r_test = np.array([
        corr(Tz[idx, i], Cz[idx, i]) for i in range(k)
    ])

    # --------------------------------------------------------
    # 3. Train-only ridge regression C -> physical theta.
    #    This is NOT the parameter-side CCA projection B.
    # --------------------------------------------------------
    phys_cols = [names.index(p) for p in chosen]
    theta = P[:, phys_cols]
    theta_mu = theta[train].mean(axis=0)
    theta_sd = theta[train].std(axis=0, ddof=1)
    theta_sd = np.where(theta_sd > 0, theta_sd, 1.0)

    theta_z = (theta[train] - theta_mu) / theta_sd

    reg = Cz[train].T @ Cz[train] / (ntr - 1)
    reg += prediction_ridge * np.eye(k)
    rhs = Cz[train].T @ theta_z / (ntr - 1)
    W = linalg.solve(reg, rhs, assume_a="pos")
    theta_hat = (Cz @ W) * theta_sd + theta_mu

    truth, pred = theta[idx], theta_hat[idx]
    rmse = np.sqrt(np.mean((pred - truth)**2, axis=0))
    bias = np.mean(pred - truth, axis=0)
    ss_tot = np.sum((truth - truth.mean(axis=0))**2, axis=0)
    ss_res = np.sum((pred - truth)**2, axis=0)
    r2 = np.divide(
        ss_res, ss_tot,
        out=np.full(len(chosen), np.nan),
        where=ss_tot > 0,
    )
    r2 = 1 - r2

    # --------------------------------------------------------
    # 4. Plot: top = canonical, bottom = physical prediction.
    # --------------------------------------------------------
    ncols = max(k, len(chosen))
    fig, axes = plt.subplots(
        2, ncols, figsize=(4 * ncols, 7),
        squeeze=False, constrained_layout=True,
    )

    for i in range(k):
        ax = axes[0, i]
        x, y = Tz[idx, i], Cz[idx, i]
        ax.scatter(x, y, s=12, alpha=0.45)
        xx = np.linspace(x.min(), x.max(), 100)
        ax.plot(xx, r_train[i] * xx, "r--", lw=1.4,
                label="Training linear relation")
        ax.set(
            xlabel=rf"$t_{i+1}$ (standardized)",
            ylabel=rf"$c_{i+1}$ (standardized)",
            title=rf"$c_{i+1}$ vs $t_{i+1}$",
        )
        ax.text(
            0.04, 0.96,
            f"r train = {r_train[i]:.3f}\nr test = {r_test[i]:.3f}",
            transform=ax.transAxes, va="top", fontsize=10,
        )

    for j, name in enumerate(chosen):
        ax = axes[1, j]
        ax.scatter(truth[:, j], pred[:, j], s=12, alpha=0.45)
        lo = min(truth[:, j].min(), pred[:, j].min())
        hi = max(truth[:, j].max(), pred[:, j].max())
        ax.plot([lo, hi], [lo, hi], "r--", lw=1.4)
        ax.set(
            xlabel=rf"True ${name}$",
            ylabel=rf"Predicted ${name}$",
            title=rf"${name}$ prediction",
            xlim=(lo, hi), ylim=(lo, hi),
        )
        ax.set_aspect("equal", adjustable="box")
        ax.text(
            0.04, 0.96,
            f"RMSE = {rmse[j]:.4f}\n"
            f"R² = {r2[j]:.3f}\n"
            f"Bias = {bias[j]:+.4f}",
            transform=ax.transAxes, va="top", fontsize=10,
        )

    for row, count in [(0, k), (1, len(chosen))]:
        for j in range(count, ncols):
            axes[row, j].set_visible(False)

    label = f" — {statistic}" if statistic else ""
    fig.suptitle(f"CCA{label}: {subset} mocks (N={len(idx)})", fontsize=13)

    if outdir is not None:
        path = Path(outdir)
        path.parent.mkdir(parents=True, exist_ok=True)
        if plot_title is None:
            fig.savefig(path/f'{subset}_{statistic}_holdout.png', dpi=150, bbox_inches="tight")
        elif plot_title is not None:
            fig.savefig(path/f'{title}.png', dpi=500, bbox_inches='tight')
    if show:
        plt.show()

    return fig, dict(
        canonical_train_r=r_train,
        canonical_test_r=r_test,
        param_projection=B,
        t_canonical=T,
        theta_hat=theta_hat,
        rmse=rmse, r2=r2, bias=bias,
        parameters=chosen, indices=idx,
    )

def plot_compression_correlations(compressed_dv, P, parameter_names=None, *,
                                  split=None, subset="test", parameters=None,
                                  method="CCA", statistic=None, boundary=None,
                                  annotate=False, outdir=None, plot_title=None, 
                                  show=True):
    """Plot |rho(c_i,c_j)| and |rho(c_i,P_alpha)| as in notebook.makeplot.

    compressed_dv: (N, K) compressed array; P: (N, Q) ORIGINAL parameters.
    A 1-D array is treated as a single component/parameter. Rows must align.
    With split, use split[f'{subset}_idx']; otherwise use all supplied rows.
    parameter_names must label all P columns; parameters optionally selects
    names to display. boundary draws the notebook's dotted group separators
    after that many components/parameters (omit for ungrouped CCA mixtures).
    Constant columns yield NaN correlations, displayed in gray.
    Returns (fig, {'cc': KxK, 'cp': KxQ_selected, ...}). Figures stay open.

    This is Figure 11 from Park et al paper; code from Park et al notebook
    """
    C, P = np.asarray(compressed_dv, dtype=float), np.asarray(P, dtype=float)
    C = C[:, None] if C.ndim == 1 else C
    P = P[:, None] if P.ndim == 1 else P
    if C.ndim != 2 or P.ndim != 2 or C.shape[0] != P.shape[0]:
        raise ValueError("compressed_dv and P must be 2-D with matching rows.")
    if C.shape[1] == 0 or P.shape[1] == 0:
        raise ValueError("At least one component and parameter are required.")
    names = list(parameter_names) if parameter_names is not None else [f"P_{i}" for i in range(P.shape[1])]
    if len(names) != P.shape[1] or len(set(names)) != len(names):
        raise ValueError("parameter_names must uniquely label every P column.")
    chosen = names if parameters is None else list(parameters)
    if not chosen or len(set(chosen)) != len(chosen) or any(p not in names for p in chosen):
        raise ValueError("parameters must select unique names from parameter_names.")
    idx = np.arange(len(P)) if split is None else np.asarray(split[f"{subset}_idx"])
    if idx.ndim != 1 or idx.dtype.kind not in "iu" or idx.size < 2:
        raise ValueError("Correlations require at least two integer row indices.")
    if np.any(idx < 0) or np.any(idx >= len(P)) or np.unique(idx).size != idx.size:
        raise ValueError("Row indices must be unique and in range.")
    if boundary is not None and (not isinstance(boundary, (int, np.integer)) or boundary < 1):
        raise ValueError("boundary must be a positive integer or None.")
    C, P = C[idx], P[idx][:, [names.index(p) for p in chosen]]
    if not np.isfinite(C).all() or not np.isfinite(P).all():
        raise ValueError("Selected compressed values and parameters must be finite.")
    k, q = C.shape[1], P.shape[1]
    values = np.column_stack([C, P])
    constant = np.ptp(values, axis=0) == 0
    centered = values - values.mean(axis=0)
    norms = np.sqrt(np.sum(centered**2, axis=0))
    denom = norms[:, None] * norms[None, :]
    valid = (denom > 0) & ~constant[:, None] & ~constant[None, :]
    corr = np.full(denom.shape, np.nan)
    np.divide(centered.T @ centered, denom, out=corr, where=valid)
    corr = np.clip(np.abs(corr), 0, 1)
    cc, cp = corr[:k, :k], corr[:k, k:]

    fig, axes = plt.subplots(1, 2, figsize=(8, 4), constrained_layout=True)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("lightgray")
    panels = [(cc, r"$|\rho(c_i,c_j)|$", [str(j) for j in range(k)], r"Component $j$"),
              (cp, r"$|\rho(c_i,P_\alpha)|$", chosen, r"Parameter $P_\alpha$")]
    for ax, (matrix, title, labels, xlabel) in zip(axes, panels):
        im = ax.imshow(matrix, vmin=0, vmax=1, cmap=cmap, aspect="auto")
        ax.set(title=title, xlabel=xlabel, ylabel=r"Component $i$",
               xticks=np.arange(matrix.shape[1]), xticklabels=labels,
               yticks=np.arange(k), yticklabels=np.arange(k))
        ax.tick_params(axis="x", labelrotation=90 if len(labels) > 4 else 0)
        if boundary is not None:
            if boundary < k:
                ax.axhline(boundary - 0.5, color="red", ls=":")
            if boundary < matrix.shape[1]:
                ax.axvline(boundary - 0.5, color="red", ls=":")
        if annotate:
            for i, j in np.ndindex(matrix.shape):
                v = matrix[i, j]
                ax.text(j, i, f"{v:.2f}" if np.isfinite(v) else "NaN", ha="center",
                        va="center", color="black" if v > 0.5 or not np.isfinite(v) else "white", fontsize=8)
    suffix = f" — {statistic}" if statistic else ""
    fig.suptitle(f"{method}{suffix}: compression correlations ({subset if split is not None else 'supplied rows'})")
    fig.colorbar(im, ax=list(axes), label="Absolute Pearson correlation", shrink=0.85)
    if outdir is not None:
        path = Path(outdir)
        path.parent.mkdir(parents=True, exist_ok=True)
        if plot_title is None:
            fig.savefig(path/f'{subset}_{statistic}_correlation.png', 
                        dpi=150, bbox_inches="tight")
        elif plot_title is not None:
            fig.savefig(path/f'{title}.png', 
                        dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    return fig, dict(cc=cc, cp=cp, parameter_names=chosen, indices=idx, n_mocks=int(idx.size))

# ------------------------------ #
# compression diagnostics plots  #
# ------------------------------ #
def plot_compression_predictions(DV, P, parameters_keys, scalers, models, split,
                                 statistics=None, parameters=None, data_DV=None,
                                 outdir=None, show=True, subsets=("train", "val", "test")):
    """Plot unclipped compressed predictions versus true parameters.

    Pass DV/P/split used in run_compression and its returned scalers/models.
    data_DV optionally maps statistic names to a single observed data vector;
    its compressed prediction is shown as a horizontal line. Return
    (figures, metrics), both keyed by statistic then parameter. Figures stay
    open for caller customization. Target scaling is reconstructed from the
    original training rows, exactly as in run_compression.
    """
    parameters_keys = list(parameters_keys)
    statistics = list(models) if statistics is None else list(statistics)
    parameters = parameters_keys if parameters is None else list(parameters)
    if len(set(parameters_keys)) != len(parameters_keys):
        raise ValueError("parameters_keys must contain unique names.")
    if P.ndim != 2 or P.shape[1] != len(parameters_keys):
        raise ValueError("P columns must match the expanded parameters_keys exactly.")
    indices = {name: np.asarray(split[f"{name}_idx"], dtype=int) for name in subsets}
    train_idx = np.asarray(split["train_idx"], dtype=int)
    if not train_idx.size:
        raise ValueError("Training split is empty.")
    figures, metrics = {}, {}
    colors = {"train": "C0", "val": "C1", "test": "C2"}
    for stat in statistics:
        X = np.asarray(DV[stat])
        if X.ndim != 2 or X.shape[0] != P.shape[0]:
            raise ValueError(f"Row/shape mismatch for {stat}.")
        scaler = scalers[stat]
        for name, scaler_key in (("train", "trn_idx"), ("val", "val_idx"), ("test", "test_idx")):
            if not np.array_equal(np.asarray(scaler[scaler_key], dtype=int), split[f"{name}_idx"]):
                raise ValueError(f"{stat}: supplied split differs from fitted scaler ({name}).")
        Xs = (X - np.asarray(scaler["x_mu"])) / np.asarray(scaler["x_sd"])
        figures[stat], metrics[stat] = {}, {}
        for param in parameters:
            j = parameters_keys.index(param)
            y = P[:, j]
            y_mu = float(y[train_idx].mean())
            y_sd = float(y[train_idx].std(ddof=0) or 1.0)
            predicted = predict_numpy(models[stat][param], Xs) * y_sd + y_mu
            fig, ax = plt.subplots(figsize=(5, 5))
            metrics[stat][param] = {}
            for name, idx in indices.items():
                if not idx.size:
                    continue
                residual = predicted[idx] - y[idx]
                rmse = float(np.sqrt(np.mean(residual**2)))
                baseline = float(np.sqrt(np.mean((y[idx] - y_mu)**2)))
                metrics[stat][param][name] = dict(
                    rmse=rmse, bias=float(residual.mean()), baseline_rmse=baseline,
                    rmse_ratio=rmse / baseline if baseline > 0 else np.nan, n=int(idx.size))
                ax.scatter(y[idx], predicted[idx], s=8, alpha=0.45,
                           color=colors.get(name), label=f"{name} (RMSE={rmse:.3g})")
            lo = float(min(y.min(), predicted.min()))
            hi = float(max(y.max(), predicted.max()))
            if data_DV is not None:
                target = np.asarray(data_DV[stat]).reshape(1, -1)
                target_s = (target - scaler["x_mu"]) / scaler["x_sd"]
                target_pred = float(predict_numpy(models[stat][param], target_s)[0] * y_sd + y_mu)
                ax.axhline(target_pred, color="C3", linestyle="--", label="data prediction")
                metrics[stat][param]["data_prediction"] = target_pred
                lo, hi = min(lo, target_pred), max(hi, target_pred)
            padding = 0.03 * (hi - lo) if hi > lo else 0.01 * max(abs(lo), 1.0)
            limits = (lo - padding, hi + padding)
            ax.plot(limits, limits, "k--", linewidth=1)
            ax.set(xlabel=f"True {param}", ylabel=f"Predicted {param}",
                   title=f"{stat} → {param}", xlim=limits, ylim=limits)
            ax.set_aspect("equal", adjustable="box")
            ax.grid(True, linestyle=":", linewidth=0.6)
            ax.legend(fontsize=8)
            fig.tight_layout()
            figures[stat][param] = fig
            if outdir is not None:
                directory = Path(outdir) / stat
                directory.mkdir(parents=True, exist_ok=True)
                fig.savefig(directory / f"compression_{param}.png", dpi=150)
            if show:
                plt.show()
    return figures, metrics


def plot_compression_sensitivity(DV, P, parameters_keys, scalers, models, split,
                                 statistics=None, parameters=None, residual_parameters=None,
                                 n_bins=8, outdir=None, show=True):
    """Diagnose parameter sensitivity on the untouched TEST split.

    Call with the inputs and scalers/models returned by run_compression.
    Each figure shows c_theta versus theta, then c_theta - theta versus the
    target (or each name in residual_parameters). Points are never clipped;
    orange bars show equal-occupancy bin means +/- population standard
    deviation, NOT errors on the mean. Figures remain open for customization.

    Return (figures, metrics), keyed by statistic then target parameter.
    R2 = 1 - sum((c-theta)**2)/sum((theta-mean(theta_test))**2),
    rmse_test = sqrt(mean((c-theta)**2)), and normalized_rmse_test uses
    sigma(theta_test) with ddof=0. R2 and normalized RMSE are NaN for a
    constant test target. Metrics use every test mock, with equal weight.
    Pearson r supplements these estimator metrics: bias/rescaling can hurt
    R2/RMSE while retaining sensitivity. Neither metric proves information
    preservation or posterior calibration. No calibration is fit on test data.

    Test rows must not have been used for model/hyperparameter selection.
    Target scaling is reconstructed from the original TRAINING rows only.
    Split/scaler agreement and disjoint rows are checked; cosmology leakage
    is checked when split['cosmology_ids'] is available. Without those IDs,
    the caller is responsible for holding out whole cosmologies.

    Interpretation follows Gatti et al., arXiv:2310.17557, Fig. 7:
    tight scatter is useful; c need not be an unbiased parameter estimator.
    With outdir, save each PNG plus compression_sensitivity_metrics.csv.
    """
    P = np.asarray(P)
    keys = list(parameters_keys)
    statistics = list(models) if statistics is None else list(statistics)
    parameters = keys if parameters is None else list(parameters)
    residual_parameters = None if residual_parameters is None else list(residual_parameters)
    if P.ndim != 2 or P.shape[1] != len(keys) or len(set(keys)) != len(keys):
        raise ValueError("P columns must match unique, expanded parameters_keys.")
    if not statistics or not parameters or residual_parameters == []:
        raise ValueError("Statistic/parameter selections must be nonempty.")
    if not isinstance(n_bins, (int, np.integer)) or n_bins < 1:
        raise ValueError("n_bins must be a positive integer.")
    for param in parameters + (residual_parameters or []):
        if param not in keys:
            raise ValueError(f"Unknown parameter: {param}.")
    indices = {}
    for name in ("train", "val", "test"):
        idx = np.asarray(split[f"{name}_idx"])
        if idx.ndim != 1 or idx.dtype.kind not in "iu" or not idx.size:
            raise ValueError(f"{name}_idx must be a nonempty integer array.")
        if np.any(idx < 0) or np.any(idx >= len(P)):
            raise ValueError(f"{name}_idx contains out-of-range indices.")
        indices[name] = idx
    combined = np.concatenate(list(indices.values()))
    if np.unique(combined).size != combined.size:
        raise ValueError("Duplicate/overlapping train, validation, or test rows.")
    if "cosmology_ids" in split:
        ids = np.asarray(split["cosmology_ids"])
        if ids.shape != (len(P),):
            raise ValueError("cosmology_ids must have one ID per P row.")
        for name in ("train", "val"):
            if np.intersect1d(ids[indices["test"]], ids[indices[name]]).size:
                raise ValueError(f"Test cosmologies overlap the {name} split.")
    train_idx, test_idx = indices["train"], indices["test"]

    def binned_curve(ax, x, values):
        edges = np.unique(np.quantile(x, np.linspace(0, 1, n_bins + 1)))
        bins = np.searchsorted(edges[1:-1], x, side="right")
        groups = [bins == b for b in np.unique(bins)]
        ax.errorbar([x[g].mean() for g in groups], [values[g].mean() for g in groups],
                    yerr=[values[g].std(ddof=0) for g in groups], color="C1",
                    fmt="o-", ms=4, capsize=3, label="Bin mean +/- scatter")

    figures, metrics, records = {}, {}, []
    for stat in statistics:
        X = np.asarray(DV[stat])
        scaler = scalers[stat]
        if X.ndim != 2 or X.shape[0] != len(P):
            raise ValueError(f"{stat}: DV rows must match P.")
        for name, scaler_key in (("train", "trn_idx"), ("val", "val_idx"), ("test", "test_idx")):
            if not np.array_equal(np.asarray(scaler[scaler_key]), indices[name]):
                raise ValueError(f"{stat}: split differs from fitted scaler ({name}).")
        x_mu, x_sd = np.asarray(scaler["x_mu"]), np.asarray(scaler["x_sd"])
        if x_mu.shape != (X.shape[1],) or x_sd.shape != x_mu.shape or np.any(x_sd <= 0):
            raise ValueError(f"{stat}: incompatible X scaler.")
        X_test_s = (X[test_idx] - x_mu) / x_sd
        if not np.isfinite(X_test_s).all():
            raise ValueError(f"{stat}: nonfinite standardized test data.")
        figures[stat], metrics[stat] = {}, {}
        for param in parameters:
            j = keys.index(param)
            y_train, y = P[train_idx, j], P[test_idx, j]
            if not np.isfinite(y_train).all() or not np.isfinite(y).all():
                raise ValueError(f"{param}: nonfinite train/test targets.")
            c = predict_numpy(models[stat][param], X_test_s)
            c = np.asarray(c).reshape(-1) * float(y_train.std(ddof=0) or 1.0) + y_train.mean()
            if c.shape != y.shape or not np.isfinite(c).all():
                raise ValueError(f"{stat}/{param}: invalid compressed predictions.")
            residual = c - y
            rmse = float(np.sqrt(np.mean(residual**2)))
            sigma = float(y.std(ddof=0)) if np.ptp(y) > 0 else 0.0
            pearson = float(np.corrcoef(y, c)[0, 1]) if sigma > 0 and np.ptp(c) > 0 else np.nan
            row = dict(n_test=int(y.size), r2=1 - (rmse / sigma)**2 if sigma > 0 else np.nan,
                       rmse_test=rmse, normalized_rmse_test=rmse / sigma if sigma > 0 else np.nan,
                       sigma_theta_test=sigma, bias_test=float(residual.mean()), pearson_r=pearson)
            metrics[stat][param] = row
            records.append(dict(statistic=stat, parameter=param, **row))
            residual_names = [param] if residual_parameters is None else residual_parameters
            fig, axes = plt.subplots(1, 1 + len(residual_names),
                                     figsize=(5 * (1 + len(residual_names)), 4.4), squeeze=False)
            ax = axes[0, 0]
            ax.scatter(y, c, s=9, alpha=0.35, label="Held-out test mocks")
            limits = [min(y.min(), c.min()), max(y.max(), c.max())]
            ax.plot(limits, limits, "k--", lw=1, label="c = theta (reference)")
            binned_curve(ax, y, c)
            ax.set(xlabel=f"True {param}", ylabel=f"Compressed c({param})", title="Parameter response")
            ax.text(0.03, 0.97, f"R² = {row['r2']:.3f}\nRMSE_test = {rmse:.3g}\n"
                    f"RMSE_test / sigma_test = {row['normalized_rmse_test']:.3f}",
                    transform=ax.transAxes, va="top", fontsize=9)
            ax.legend(loc="lower right", fontsize=8)
            for ax, name in zip(axes[0, 1:], residual_names):
                x = P[test_idx, keys.index(name)]
                if not np.isfinite(x).all():
                    raise ValueError(f"{name}: nonfinite residual-axis values.")
                ax.scatter(x, residual, s=9, alpha=0.35)
                ax.axhline(0, color="k", ls="--", lw=1)
                binned_curve(ax, x, residual)
                ax.set(xlabel=f"True {name}", ylabel=f"c({param}) - true {param}", title="Residual structure")
            for ax in axes[0]:
                ax.grid(True, ls=":", lw=0.6)
            fig.suptitle(f"{stat} → {param} | test only; {y.size} mocks\n"
                         "Offset from the diagonal alone does not imply failed compression", fontsize=10)
            fig.tight_layout()
            figures[stat][param] = fig
            if outdir is not None:
                directory = Path(outdir) / stat
                directory.mkdir(parents=True, exist_ok=True)
                fig.savefig(directory / f"sensitivity_{param}.png", dpi=150)
            if show:
                plt.show()
    if outdir is not None:
        pd.DataFrame(records).to_csv(Path(outdir) / "compression_sensitivity_metrics.csv", index=False)
    return figures, metrics


# function for correlation 
def plot_dv_param_correlation(PCC, method):
    
    PCC1 = PCC[:16,:16]
    PCC2 = PCC[:16,16:]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7, 4), gridspec_kw={'hspace': 0},constrained_layout=True)
    fig.suptitle(r"$\|(\rho_{c})^{\ }_{ij}\|$ and $\|(\rho_{cp})^{\ }_{i\alpha}\|$ for WL2 with "+method, fontsize = BIGGER_SIZE, y=0.96)

    ax1.imshow(PCC1, vmin = 0, vmax = 1)
    ax1.vlines(0 + 5-0.5, ymin = -0.5, ymax = 15.5, color = 'red', ls = 'dotted')
    ax1.hlines(0 + 5-0.5, xmin = -0.5, xmax = 15.5, color = 'red', ls = 'dotted')
    ax1.set_yticks((0,4,5,15), (0,4,5,15), fontsize = SMALL_SIZE)
    ax1.set_xticks((0,4,5,15), (0,4,5,15), fontsize = SMALL_SIZE)
    ax1.set_ylabel(r"$c$ Vector Index $i$", fontsize = MEDIUM_SIZE, labelpad=0)
    ax1.set_xlabel(r"$c$ Vector Index $j$", fontsize = MEDIUM_SIZE, labelpad=0)
    ax1.text( 11.8, 1,r"$\|(\rho_{c})^{\ }_{ij}\|$", color='black', 
            bbox=dict(facecolor='white', edgecolor='black'), fontsize = MEDIUM_SIZE)


    im = ax2.imshow(PCC2, vmin = 0, vmax = 1)
    ax2.vlines(0 + 5-0.5, ymin = -0.5, ymax = 15.5, color = 'red', ls = 'dotted')
    ax2.hlines(0 + 5-0.5, xmin = -0.5, xmax = 15.5, color = 'red', ls = 'dotted')
    ax2.set_xticks((0,1,2,3,4,  5, 6,7,  9.5, 13.5), ( r'$S_8$', r'$\Omega_m$', r'$w_0$', r'$A_{\rm IA}$', r'$\eta_{\rm IA}$', r'$n_s$', r'$h$', r'$\Omega_b$', r'$m_i$', r'$\bar{n}_i$'), rotation=90, fontsize = SMALL_SIZE)
    ax2.set_yticks((), ())
    ax2.set_xlabel(r"$p_\alpha$", fontsize = MEDIUM_SIZE)
    ax2.text( 11.2, 1,r"$\|(\rho_{cp})^{\ }_{i\alpha}\|$", color='black', 
            bbox=dict(facecolor='white', edgecolor='black'), fontsize = MEDIUM_SIZE)

    fig.colorbar(im, fraction=0.05, pad=0.03)
    plt.show()
    return fig, ax
    
# function for info retention (Cl/2nd mom MOPED vs NN test)






def build_compressed_dv(
    DV,
    models,
    scalers,
    parameters_keys,
    outdir=None,
):
    """
    Apply trained neural compressors to every mock.

    Returns
    -------
    DV_comp : dict
        DV_comp["cl"]    shape (N, n_params)
        DV_comp["st"]    shape (N, n_params)
        DV_comp["cl_st"] shape (N, n_params)
    """

    DV_comp = {}
    for stat in models:
        scaler = scalers[stat]
        x_mu = np.asarray(scaler["x_mu"])
        x_sd = np.asarray(scaler["x_sd"])
        Xs = (DV[stat] - x_mu) / x_sd
        cols = []
        for param in parameters_keys:
            model = models[stat][param]
            # prediction in standardized y-space
            pred_s = predict_numpy(model, Xs)
            # recover y scaler
            with open(outdir / stat / f"scaler_y_{param}.json") as f:
                sy = json.load(f)
            pred = (
                pred_s * float(sy["y_sd"])
                + float(sy["y_mu"])
            )
            cols.append(pred)
        DV_comp[stat] = np.column_stack(cols)

    return DV_comp


# NG.py moments and Minkowski dataset loaders
"""NG.py statistics discovery/loading; returns the NN_train compression interface.

Only load trusted statistics.npz files: their dictionaries require pickle.
Tomographic indices are zero-based, while saved names are bin1, ..., bin4.
"""
from pathlib import Path
from itertools import combinations_with_replacement
import json
import re
import numpy as np
import pandas as pd


def _ng_frame(value):
    return value.copy() if isinstance(value, pd.DataFrame) else pd.read_csv(value)


def _ng_tag(value):
    aliases = {'mom_2': '2nd_mom', 'mom_3': '3rd_mom', 'mf': 'minkowski'}
    value = aliases.get(str(value).lower(), str(value).lower())
    if value not in {'2nd_mom', '3rd_mom', 'minkowski'}:
        raise ValueError('stat_tag must be 2nd_mom, 3rd_mom, or minkowski')
    return value


def _ng_cid(value):
    return re.sub(r'_r\d+_n\d+$', '', str(value).strip())


def discover_stat_files(run_queue_csv, stat_tag, tomo=(0, 1, 2, 3),
                        test_df=None, stats_root=None, path_column=None):
    """Discover statistics.npz, preserving queue parameters and held-out IDs.

    Prefer a path_statistics column. Otherwise use the realization parent of
    path_measurement/path_measurement_sph, optionally under stats_root. An
    explicit path_column can name a statistics file or realization directory.
    Missing files are omitted, just as in discover_cl_st_files(). Discovery
    does not unpickle files; load_dataset validates the requested statistic.
    """
    stat_tag = _ng_tag(stat_tag)
    frames, expected = [], None
    for source, held in [(run_queue_csv, False), (test_df, True)]:
        if source is None:
            continue
        frame = _ng_frame(source)
        column = path_column or next((c for c in
            ['path_statistics', 'path_measurement', 'path_measurement_sph']
            if c in frame), None)
        if column is None or column not in frame:
            raise ValueError('Supply path_statistics, path_column, or a measurement path column')
        records, ids = [], []
        for _, row in frame.iterrows():
            value = row[column]
            if pd.isna(value):
                continue
            path = Path(str(value)).expanduser()
            folder = path if not path.suffix else path.parent
            cid = row.get('cosmology_id', folder.name)
            if pd.isna(cid) or not str(cid).strip():
                raise ValueError('Missing cosmology_id')
            ids.append(_ng_cid(cid))
            if stats_root is not None:
                path = Path(stats_root) / folder.name / 'statistics.npz'
            elif path.name != 'statistics.npz':
                path = folder / 'statistics.npz'
            if path.is_file():
                record = row.to_dict()
                record.update(path_statistics=str(path.resolve()), cosmology_id=_ng_cid(cid),
                              stat_tag=stat_tag)
                if test_df is not None:
                    record['_is_test'] = held
                records.append(record)
        if held:
            expected = sorted(set(ids))
            if not expected:
                raise ValueError('test_df has no cosmology IDs')
        frames.append(pd.DataFrame(records))
    result = pd.concat(frames, ignore_index=True)
    if result.empty:
        raise RuntimeError('No existing statistics.npz files found')
    result = result.drop_duplicates().sort_values('path_statistics').reset_index(drop=True)
    if result.path_statistics.duplicated().any():
        raise ValueError('Overlapping paths or conflicting queue rows')
    if test_df is not None:
        train = set(result.loc[~result._is_test, 'cosmology_id'])
        if train.intersection(expected):
            raise ValueError('Training and test queues overlap in cosmology')
    result.attrs.update(stat_tag=stat_tag, tomo=list(tomo), expected_test_cosmologies=expected)
    return result


def _ng_extract(record, stat_tag, tomo, scales, mf_components, mf_combos):
    saved = record['scales_arcmin']
    scales = sorted(map(float, saved)) if scales is None else list(scales)
    if not scales or len(set(scales)) != len(scales):
        raise ValueError('Scales must be nonempty and unique')
    names = [f'bin{i + 1}' for i in tomo]
    values, labels = [], []
    for scale in scales:
        keys = [s for s in saved if np.isclose(float(s), scale, rtol=1e-8, atol=1e-8)]
        if len(keys) != 1:
            raise ValueError(f'Scale {scale} missing/ambiguous; available={list(saved)}')
        data = saved[keys[0]]
        if stat_tag != 'minkowski':
            order = 2 if stat_tag == '2nd_mom' else 3
            moments = data['moments']['second' if order == 2 else 'third']
            for combo in combinations_with_replacement(names, order):
                combo = '*'.join(combo)
                values.append(moments[combo]['value'])
                labels.append(f'{stat_tag}/{scale:g}arcmin/{combo}')
        else:
            mf = data['minkowski']
            combos = mf_combos if mf_combos is not None else sorted(
                (c for c in mf if set(c.split('+')) <= set(names)),
                key=lambda c: (len(c.split('+')), c))
            if not combos:
                raise ValueError('No requested Minkowski combinations found')
            for combo in combos:
                thresholds = np.asarray(mf[combo]['thresholds']).ravel()
                for component in mf_components:
                    array = np.asarray(mf[combo][component]).ravel()
                    if len(array) != len(thresholds):
                        raise ValueError('Minkowski thresholds/value lengths differ')
                    values.extend(array)
                    labels.extend(f'minkowski/{scale:g}arcmin/{combo}/{component}/{i}/nu={nu:.17g}'
                                  for i, nu in enumerate(thresholds))
    array = np.asarray(values, dtype=float)
    if not array.size or not np.isfinite(array).all():
        raise ValueError('Empty or non-finite data vector')
    return array, tuple(labels)


def extract_moments(path, survey='des_decade', scales=None, realization=None,
                    tomo=(0, 1, 2, 3)):
    """Previous extract_moments interface, extended to selected tomography."""
    with np.load(path, allow_pickle=True) as archive:
        records = archive[survey].item()
    if realization is None:
        if len(records) != 1:
            raise ValueError('Specify realization for a multi-realization archive')
        realization = next(iter(records))
    record = records[realization]
    result = {'realization': realization, 'scales_arcmin': np.asarray(
        sorted(map(float, record['scales_arcmin'])) if scales is None else scales)}
    for order, tag in [(2, '2nd_mom'), (3, '3rd_mom')]:
        values, labels = _ng_extract(record, tag, tomo, scales, (), None)
        result[f'mom_{order}'], result[f'labels_{order}'] = values, np.asarray(labels)
    return result


def load_dataset(files, parameters_keys, tomo=None, stat_tag=None,
                 survey='des_decade', scales=None,
                 test_run_queue_csv=None, cosmology_id_fn=None,
                 mf_components=('V0', 'V1', 'V2'), mf_combos=None,
                 reference_split=None, *, split=None):
    """Return (DV, P, valid_files, split), compatible with run_compression.

    All existing scales are used by default, including 3 and 6 arcmin.
    MF defaults include all saved single-bin and summed-bin combinations
    supported by tomo, with V0/V1/V2 at every saved threshold.
    Queue parameter columns take precedence over sibling cosmology.json.
    Errors fail loudly rather than silently changing the mock sample.
    split (or reference_split) MUST be a Cl/ST split: its membership is reused,
    but indices are regenerated for this dataset's row ordering.
    """
    if split is not None and reference_split is not None:
        raise ValueError('Pass split or reference_split, not both')
    reference_split = split if split is not None else reference_split
    if reference_split is None:
        raise ValueError('Provide split=split_graph or split=split_sph; independent splitting is disabled')
    frame = _ng_frame(files)
    attrs = files.attrs if isinstance(files, pd.DataFrame) else {}
    stat_tag = _ng_tag(stat_tag or attrs.get('stat_tag', '2nd_mom'))
    tomo = list(attrs.get('tomo', (0, 1, 2, 3)) if tomo is None else tomo)
    if not tomo or len(set(tomo)) != len(tomo) or any(i not in range(4) for i in tomo):
        raise ValueError('tomo must contain unique zero-based indices in 0..3')
    if not mf_components or any(c not in ('V0', 'V1', 'V2') for c in mf_components):
        raise ValueError('mf_components must select V0, V1, V2')
    paths, vectors, params, ids, baseline = [], [], [], [], None
    for _, row in frame.iterrows():
        path = Path(row['path_statistics'])
        with np.load(path, allow_pickle=True) as archive:
            records = archive[survey].item()
        if len(records) != 1:
            raise ValueError(f'{path}: expected one realization, found {len(records)}')
        vector, labels = _ng_extract(next(iter(records.values())), stat_tag, tomo,
                                  scales, mf_components, mf_combos)
        if baseline is None:
            baseline = labels
        if labels != baseline:
            raise ValueError(f'{path}: inconsistent feature scales/combinations/thresholds')
        pars = {}
        if path.with_name('cosmology.json').is_file():
            pars = json.loads(path.with_name('cosmology.json').read_text())
            pars = pars.get('cosmology', pars)
        pars.update({k: v for k, v in row.items()
                     if k in parameters_keys or k in ('Omega_m', 'sigma_8')
                     if not (np.isscalar(v) and pd.isna(v))})
        p = []
        for key in parameters_keys:
            value = (float(pars['sigma_8']) * np.sqrt(float(pars['Omega_m']) / 0.3)
                     if key == 'S8' and key not in pars else pars[key])
            array = np.asarray(value, dtype=float)
            p.extend([float(array)] if array.ndim == 0 else array.ravel()[tomo].tolist())
        if not np.isfinite(p).all():
            raise ValueError(f'{path}: non-finite parameters')
        cid = cosmology_id_fn(path) if cosmology_id_fn else row.get('cosmology_id', path.parent.name)
        if pd.isna(cid) or not str(cid).strip():
            raise ValueError(f'{path}: missing cosmology ID')
        vectors.append(vector); params.append(p); paths.append(path); ids.append(_ng_cid(cid))
    if not paths or len(set(paths)) != len(paths):
        raise ValueError('Empty dataset or duplicate paths')
    ids = np.asarray(ids); unique = np.unique(ids)
    expected = attrs.get('expected_test_cosmologies')
    requested = None
    if '_is_test' in frame:
        if frame._is_test.isna().any() or not pd.api.types.is_bool_dtype(frame._is_test):
            raise ValueError('_is_test must be boolean')
        if test_run_queue_csv is not None:
            raise ValueError('Use either discovery test_df or test_run_queue_csv')
        requested = np.unique(ids[frame._is_test.to_numpy()])
    elif test_run_queue_csv is not None:
        queue = _ng_frame(test_run_queue_csv)
        if queue.cosmology_id.isna().any() or queue.cosmology_id.astype(str).str.strip().eq('').any():
            raise ValueError('Missing test cosmology IDs')
        requested = np.unique([_ng_cid(c) for c in queue.cosmology_id])
        expected = requested
    groups = {s: np.unique([_ng_cid(c) for c in reference_split[f'{s}_cosmologies']])
              for s in ('train', 'val', 'test')}
    reference_ids = set(np.concatenate(list(groups.values())))
    if set(unique) != reference_ids:
        raise ValueError(f'Reference split and loaded cosmology sets differ: '
                         f'missing={sorted(reference_ids - set(unique))}, '
                         f'extra={sorted(set(unique) - reference_ids)}')
    if requested is not None and set(requested) != set(groups['test']):
        raise ValueError('Reference test membership differs from requested test set')
    if expected is not None and set(map(_ng_cid, expected)) != set(groups['test']):
        raise ValueError('Loaded test cosmologies do not exactly match test_df')
    membership = np.concatenate(list(groups.values()))
    if len(np.unique(membership)) != len(membership):
        raise ValueError('Cosmology leakage across splits')
    if any(not len(g) for g in groups.values()):
        raise ValueError('Empty train/validation/test split')
    split = {'cosmology_ids': ids, 'feature_labels': np.asarray(baseline)}
    for name, group in groups.items():
        split[f'{name}_cosmologies'] = group
        split[f'{name}_idx'] = np.flatnonzero(np.isin(ids, group))
    DV, P = {stat_tag: np.stack(vectors)}, np.stack(params)
    print(f'[load] {stat_tag}: {DV[stat_tag].shape}; P: {P.shape}; cosmologies: {len(unique)}')
    return DV, P, paths, split


def plot_training_history(models, stat="st", param="S8", logy=True, out_dir=None):
    """Plot selected seed history from models, or a saved *_history.json path.

    Training loss uses dropout during optimization; validation uses eval mode.
    Dashed restart markers identify epochs followed by model reinitialization.
    """
    if isinstance(models, (str, Path)):
        history = json.loads(Path(models).read_text())
    else:
        history = getattr(models[stat][param], "training_history", None)
    if not history or not history.get("epoch"):
        raise ValueError("No history available; retrain with history recording enabled.")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(history["epoch"], history["train_loss"], label="Training")
    ax.plot(history["epoch"], history["val_loss"], label="Validation")
    if history.get("best_epoch") is not None:
        ax.axvline(history["best_epoch"], color="k", ls=":", alpha=0.5,
                   label="Selected checkpoint")
    for i, epoch in enumerate(history.get("restarts", [])):
        ax.axvline(epoch, color="gray", ls="--", alpha=0.4,
                   label="Reinitialization" if i == 0 else None)
    ax.set(xlabel="Epoch", ylabel="Standardized SmoothL1 loss", title=f"{stat}: {param}")
    if logy:
        ax.set_yscale("log")
    ax.legend(); fig.tight_layout()
    if out_dir is not None:
        fig.savefig(f'{out_dir}/{stat}/training_history_{param}.png', dpi=300)
    return fig, ax

# -----------------------------------------------------------------------------
# PCA -> CCA sensitivity (validation-only model selection)
# -----------------------------------------------------------------------------
def pca_cca_sensitivity(DV_parts, P, valid_files, split, parameters_keys, *,
                        statistics=('C01', 'C11'),
                        pca_dims=(10, 20, 30, 50, 75, 100, 150, 200),
                        cca_components=3, param=None, use_sigma8=True,
                        cca_ridge=1e-1, prediction_ridge=1e-3,
                        random_state=0, batch_size=128,
                        equal_cosmology_weight=True, outdir=None):
    """Fit train-only PCA -> CCA for multiple PCA ranks; select using validation.

    Calls pca_truncate_stat ONCE per sweep (at max(pca_dims)), then uses
    nested prefixes of that fixed PCA basis. Each CCA + parameter-prediction
    regression is refit on train for every rank; TEST is never used to select.
    PCA and CCA output sizes are different: cca_components remains fixed.

    Returns (metrics_dataframe, max_rank_pca_pipelines). Minimize
    'val_loss' = mean of validation (RMSE / sigma_theta_train)**2.
    With cosmology_ids and equal_cosmology_weight=True, each validation
    cosmology receives equal weight regardless of its number of realizations.
    """
    from scipy import linalg

    P = np.asarray(P, dtype=float)
    names = list(parameters_keys)
    stats = [statistics] if isinstance(statistics, str) else list(statistics)
    if any(isinstance(m, (bool, np.bool_)) or not isinstance(m, (int, np.integer))
           for m in pca_dims):
        raise ValueError('pca_dims must contain integer ranks.')
    dims = sorted(set(int(m) for m in pca_dims))
    targets = names if param is None else ([param] if isinstance(param, str) else list(param))
    if (P.ndim != 2 or P.shape[1] != len(names) or not np.isfinite(P).all()
            or not names or len(set(names)) != len(names)):
        raise ValueError('P and unique parameters_keys must match and be finite.')
    if not stats or len(set(stats)) != len(stats) or any(s not in DV_parts for s in stats):
        raise ValueError('statistics must select unique keys in DV_parts.')
    if not targets or len(set(targets)) != len(targets) or any(t not in names for t in targets):
        raise ValueError('param must select unique parameters_keys.')
    if not dims or dims[0] < 1:
        raise ValueError('pca_dims must contain positive integers.')
    if (not 1 <= cca_components <= len(targets) or prediction_ridge < 0
            or not np.isfinite(prediction_ridge)):
        raise ValueError('Invalid cca_components or prediction_ridge.')
    if len(valid_files) != len(P) or any(np.asarray(DV_parts[s]).shape[0] != len(P) for s in stats):
        raise ValueError('DV_parts, P and valid_files must have matching rows.')
    tr, va = (np.asarray(split[f'{s}_idx'], dtype=int) for s in ('train', 'val'))
    if tr.size < 3 or va.size < 2:
        raise ValueError('Need >=3 train and >=2 validation mocks.')
    if 'cosmology_ids' in split:
        ids = np.asarray(split['cosmology_ids'])
        if ids.shape != (len(P),) or np.intersect1d(ids[tr], ids[va]).size:
            raise ValueError('Training/validation cosmologies overlap or IDs have wrong shape.')

    # compress_cca internally calculates test correlation diagnostics, but
    # those values are neither read nor used by this sweep.
    # Same preprocessing as the uploaded pca_truncate_stat():
    # train-only StandardScaler -> randomized PCA (whiten=False).
    reduced, pipelines = pca_truncate_stat(
        DV_parts, stats, split, n_components=dims[-1],
        random_state=random_state, batch_size=batch_size)

    # Normalized weighted evaluation helpers. Weights NEVER affect model fits.
    def weights(idx):
        if equal_cosmology_weight and 'cosmology_ids' in split:
            _, inv, counts = np.unique(ids[idx], return_inverse=True, return_counts=True)
            w = 1.0 / counts[inv]
        else:
            w = np.ones(len(idx), dtype=float)
        return w / w.sum()

    def pearson(x, y, w):
        mx, my = np.sum(w * x), np.sum(w * y)
        dx, dy = x - mx, y - my
        den = np.sqrt(np.sum(w * dx**2) * np.sum(w * dy**2))
        return float(np.sum(w * dx * dy) / den) if den > 0 else np.nan

    wtr, wva = weights(tr), weights(va)
    records = []
    phys_cols = [names.index(t) for t in targets]
    theta = P[:, phys_cols]
    mu = theta[tr].mean(axis=0)
    sd = theta[tr].std(axis=0, ddof=1)
    sd = np.where(sd > 0, sd, 1.0)

    for stat in stats:
        full_scores = reduced[stat]              # shape N x max(pca_dims)
        explained = pipelines[stat]['pca'].explained_variance_ratio_
        for m in dims:
            # Only m PCA features are supplied to CCA, but the output stays k-D.
            fit = compress_cca(
                {stat: full_scores[:, :m]}, P, valid_files, split,
                param=targets, use_sigma8=use_sigma8,
                parameters_keys=names, statistics=[stat],
                n_components=cca_components, ridge=cca_ridge,
                get_ti=False, plot=False, outdir=None)
            C = fit['DV_comp'][stat]
            model = fit['cca_models'][stat]
            k = C.shape[1]

            # Training-only linear ridge readout C -> physical cosmology.
            cm = C[tr].mean(axis=0)
            cs = C[tr].std(axis=0, ddof=1)
            cs = np.where(cs > 0, cs, 1.0)
            Cz = (C - cm) / cs
            yc = (theta[tr] - mu) / sd
            lhs = Cz[tr].T @ Cz[tr] / (len(tr) - 1) + prediction_ridge * np.eye(k)
            rhs = Cz[tr].T @ yc / (len(tr) - 1)
            pred = (Cz[va] @ linalg.solve(lhs, rhs, assume_a='pos')) * sd + mu
            errors = pred - theta[va]
            mse = np.sum(wva[:, None] * errors**2, axis=0)
            rmse = np.sqrt(mse)
            nrmse = rmse / sd
            bias = np.sum(wva[:, None] * errors, axis=0)
            val_mean = np.sum(wva[:, None] * theta[va], axis=0)
            val_var = np.sum(wva[:, None] * (theta[va] - val_mean)**2, axis=0)
            r2 = np.divide(mse, val_var, out=np.full(len(targets), np.nan), where=val_var > 0)
            r2 = 1.0 - r2

            # Parameter-side canonical variates t_i: B = Cp^-1 Cov(Y, C).
            # Same sigma8 conversion and training standardization as compress_cca().
            Y = P[:, phys_cols].copy()
            if model['use_sigma8'] and 'S8' in targets:
                j = targets.index('S8')
                om = P[:, names.index('Omega_m')]
                if np.any(om <= 0):
                    raise ValueError('Omega_m must be positive for S8 -> sigma8.')
                Y[:, j] /= np.sqrt(om / 0.3)
            Y = (Y - model['p_mu']) / model['p_sd']
            Y[:, np.ptp(Y[tr], axis=0) == 0] = 0.0
            Cp = Y[tr].T @ Y[tr] / (len(tr) - 1) + model['ridge'] * np.eye(len(targets))
            cross = Y[tr].T @ C[tr] / (len(tr) - 1)
            T = Y @ linalg.solve(Cp, cross, assume_a='pos')

            rec = dict(statistic=stat, pca_dim=m, cca_dim=k,
                       pca_explained=float(explained[:m].sum()),
                       val_loss=float(np.mean(nrmse**2)),
                       n_train=len(tr), n_val=len(va))
            for j, name in enumerate(targets):
                rec[f'nrmse_{name}'] = float(nrmse[j])
                rec[f'rmse_{name}'] = float(rmse[j])
                rec[f'r2_{name}'] = float(r2[j])
                rec[f'bias_{name}'] = float(bias[j])
            for j in range(k):
                rec[f'r_train_{j+1}'] = pearson(C[tr, j], T[tr, j], wtr)
                rec[f'r_val_{j+1}'] = pearson(C[va, j], T[va, j], wva)
            records.append(rec)

    table = pd.DataFrame.from_records(records).sort_values(['statistic', 'pca_dim']).reset_index(drop=True)
    if outdir is not None:
        output = Path(outdir)
        output.mkdir(parents=True, exist_ok=True)
        table.to_csv(output / 'pca_cca_sensitivity.csv', index=False)
    return table, pipelines


def plot_pca_cca_sensitivity(table, *, statistics=None, outdir=None, show=True):
    """Plot validation diagnostics vs PCA dimension (one figure per ST block).

    4 panels: validation normalized RMSE, validation R2, train/validation
    canonical correlation, and aggregate validation loss plus PCA variance.
    Dotted vertical line is the PCA rank with minimum validation loss.
    Returns {statistic: figure}; does not use test data.
    """
    table = pd.DataFrame(table)
    stats = (list(table['statistic'].unique()) if statistics is None else
             [statistics] if isinstance(statistics, str) else list(statistics))
    figures = {}
    for stat in stats:
        df = table.loc[table['statistic'] == stat].sort_values('pca_dim')
        if df.empty:
            raise ValueError(f'No sweep results for {stat}.')
        x = df['pca_dim'].to_numpy()
        best_m = int(df.loc[df['val_loss'].idxmin(), 'pca_dim'])
        names = [c.removeprefix('nrmse_') for c in df if c.startswith('nrmse_')]
        dims = int(df['cca_dim'].iloc[0])
        fig, axs = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
        for name in names:
            axs[0, 0].plot(x, df[f'nrmse_{name}'], 'o-', label=name)
            axs[0, 1].plot(x, df[f'r2_{name}'], 'o-', label=name)
        axs[0, 0].set(xlabel='PCA dimension', ylabel='Validation RMSE / train SD',
                      title='Parameter prediction error')
        axs[0, 1].set(xlabel='PCA dimension', ylabel=r'Validation $R^2$',
                      title='Parameter prediction skill')
        axs[0, 0].legend(fontsize=9)
        axs[0, 1].axhline(0, ls=':', color='gray', lw=1)
        for i in range(1, dims + 1):
            color = f'C{(i-1) % 10}'
            axs[1, 0].plot(x, df[f'r_val_{i}'], 'o-', color=color, label=fr'$c_{i}$ val')
            axs[1, 0].plot(x, df[f'r_train_{i}'], '--', color=color, alpha=.65)
        axs[1, 0].set(xlabel='PCA dimension', ylabel=r'$\rho(c_i,t_i)$',
                       ylim=(-0.1, 1.05), title='Canonical r: solid val, dashed train')
        axs[1, 0].legend(fontsize=8)
        axs[1, 1].plot(x, df['val_loss'], 'o-', label='Mean validation nRMSE²')
        axs[1, 1].set(xlabel='PCA dimension', ylabel='Mean validation nRMSE²',
                       title='Selection objective')
        # Optional variance information is separately plotted on a second axis.
        ax2 = axs[1, 1].twinx()
        ax2.plot(x, df['pca_explained'], 's:', color='gray', alpha=.65,
                 label='Cumulative PCA explained variance')
        ax2.set_ylabel('Cumulative PCA explained variance', color='gray')
        ax2.set_ylim(bottom=0, top=1.02)
        for ax in axs.flat:
            ax.axvline(best_m, color='black', ls=':', alpha=.65)
            ax.grid(ls=':', alpha=.25)
        fig.suptitle(f'{stat}: PCA -> CCA sensitivity (best validation m={best_m})')
        if outdir is not None:
            folder = Path(outdir)
            folder.mkdir(parents=True, exist_ok=True)
            fig.savefig(folder / f'pca_cca_sensitivity_{stat}.png', dpi=180)
        if show:
            plt.show()
        figures[stat] = fig
    return figures
