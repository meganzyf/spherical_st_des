"""NG catalog, queue and measurement-audit helpers extracted from graph_ST_util&checks.

The original 64-cosmology holdout is supplied in queues/heldout_cosmologies.csv.
select_heldout_64 reproduces the notebook selection when explicitly called.
Run python utils.py --help for catalog, queue and audit commands.
Output-writing commands require --overwrite to replace an existing file.
A complete output audit belongs in a compute allocation for large queues.
"""
import argparse
import csv
import json
import os
import re
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_ROOT = Path('/pscratch/sd/m/mzhao2/spherical_st_des')
MEASUREMENTS = {
    'graph': ('path_measurement', 'graph_st_ng', 'graphst', 'graph_st', 91),
    'spherical': ('path_measurement_sph', 'spherical_st_ng', 'sphst', 'spherical_st', 7310),
    'spherical-refined': ('path_measurement_sph_refined', 'spherical_st_ng_refined', 'sphst', 'spherical_st', 7310),
    'flat': ('path_measurement_flat', 'flat_st_ng', 'flatst', 'flat_st', 7310),
    'flat-gpu': ('path_measurement_flat_gpu', 'flat_st_ng_gpu', 'flatst', 'flat_st', 7310),
}



# Notebook cell 28.
def save_cosmology_parameters_csv(
    out_dir,
    output_csv=None,
    expected_unique=723,
    *, overwrite=False,
):
    """
    Read cosmology.json from realization folders such as

        runsP_run009_r0_n0
        runsP_run009_r0_n1
        runsP_run009_r1_n0
        ...

    collapse all r/n realizations belonging to the same cosmology, and save

        cosmology_id, Omega_m, S8, w0, wa

    to a CSV.

    S8 is computed as

        S8 = sigma8_target * sqrt(Omega_m / 0.3)
    """

    out_dir = Path(out_dir)

    if output_csv is None:
        output_csv = out_dir / "cosmology_parameters.csv"
    else:
        output_csv = Path(output_csv)

    if output_csv.exists() and not overwrite:
        raise FileExistsError(output_csv)

    # Example:
    # runsP_run009_r3_n1 -> runsP_run009
    pattern = re.compile(
        r"^(?P<cosmo>runs[^_]+_run\d+)_r\d+_n\d+$"
    )

    cosmologies = {}
    for folder in sorted(out_dir.iterdir()):
        if not folder.is_dir():
            continue
        match = pattern.match(folder.name)
        if match is None:
            continue
        cosmo_id = match.group("cosmo")
        cosmology_file = folder / "cosmology.json"
        if not cosmology_file.exists():
            print(f"WARNING: missing {cosmology_file}")
            continue
        with cosmology_file.open() as f:
            cosmo = json.load(f)
        required = [
            "Omega_m",
            "sigma8_target",
            "w0",
            "wa",
        ]
        missing = [key for key in required if key not in cosmo]
        if missing:
            raise KeyError(f"{cosmology_file} is missing keys: {missing}")

        omega_m = float(cosmo["Omega_m"])
        sigma8 = float(cosmo["sigma8_target"])
        w0 = float(cosmo["w0"])
        wa = float(cosmo["wa"])

        s8 = sigma8 * np.sqrt(omega_m / 0.3)
        row = {
            "cosmology_id": cosmo_id,
            "Omega_m": omega_m,
            "S8": float(s8),
            "w0": w0,
            "wa": wa,
        }

        # ----------------------------------------------------------
        # Multiple r/n folders should have exactly the same cosmology.
        # Check this rather than silently keeping one.
        # ----------------------------------------------------------
        if cosmo_id in cosmologies:
            old = cosmologies[cosmo_id]
            for key in ["Omega_m", "S8", "w0", "wa"]:
                if not np.isclose(
                    old[key],
                    row[key],
                    rtol=1e-10,
                    atol=1e-12,
                ):
                    raise RuntimeError(
                        f"Inconsistent cosmology for {cosmo_id}: "
                        f"{key} = {old[key]} vs {row[key]} "
                        f"in {cosmology_file}"
                    )

        else:
            cosmologies[cosmo_id] = row

    # --------------------------------------------------------------
    # Natural sort:
    # runsP_run009 -> family=P, run=9
    # --------------------------------------------------------------
    def sort_key(row):
        m = re.match(
            r"runs([^_]+)_run(\d+)",
            row["cosmology_id"],
        )
        if m:
            return m.group(1), int(m.group(2))
        return row["cosmology_id"], -1

    rows = sorted(
        cosmologies.values(),
        key=sort_key,
    )
    print(f"Unique cosmologies found: {len(rows)}")
    if expected_unique is not None and len(rows) != expected_unique:
        raise RuntimeError(
            f"Expected {expected_unique} unique cosmologies, "
            f"but found {len(rows)}"
        )
    output_csv.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = [
        "cosmology_id",
        "Omega_m",
        "S8",
        "w0",
        "wa",
    ]

    with output_csv.open("w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved: {output_csv}")

    return rows


# Notebook cell 35.
def select_heldout_64(
    csv_file,
    om_range=(0.2, 0.4),
    s8_range=(0.6, 0.9),
    w_range=(-1.0, -0.5),
):
    df = pd.read_csv(csv_file).copy()

    cols = ["Omega_m", "S8", "w0"]
    ranges = [om_range, s8_range, w_range]
    edges = [np.linspace(*r, 5) for r in ranges]  # 4 bins each
    centers = [0.5 * (e[:-1] + e[1:]) for e in edges]

    selected = []
    used = set()

    occupancy = np.zeros((4, 4, 4), dtype=int)

    for target in product(*centers):
        target = np.asarray(target)
        idx = [
            np.digitize(target[i], edges[i][1:-1])
            for i in range(3)
        ]
    
        mask = np.ones(len(df), dtype=bool)
        for i, col in enumerate(cols):
            lo, hi = edges[i][idx[i]], edges[i][idx[i] + 1]
            mask &= (df[col] >= lo) & (df[col] <= hi)
    
        occupancy[tuple(idx)] = mask.sum()
    
        candidates = df.index[mask & ~df.index.isin(used)]

        # If cell is empty, use nearest unused cosmology.
        if len(candidates) == 0:
            candidates = df.index[~df.index.isin(used)]

        x = df.loc[candidates, cols].to_numpy()
        widths = np.array([(b - a) / 4 for a, b in ranges])
        j = candidates[np.argmin(np.sum(((x - target) / widths) ** 2, axis=1))]

        used.add(j)
        selected.append(j)

    heldout = df.loc[selected].reset_index(drop=True)

    assert len(heldout) == 64
    assert heldout["cosmology_id"].nunique() == 64
    print("Cell occupancy [Omega_m, S8, w0]:\n", occupancy)
    print(
        f"empty={np.sum(occupancy == 0)}/64, "
        f"min={occupancy.min()}, "
        f"median={np.median(occupancy):.1f}, "
        f"max={occupancy.max()}"
    )

    return heldout


# Notebook cell 43.
def subset_csv_b_by_a(csv_a, csv_b, output_csv, *, overwrite=False):
    """
    Keep rows from CSV B whose `path_maps` value appears in CSV A.

    All columns, row order, and duplicate rows from B are preserved.
    """
    csv_a = Path(csv_a)
    csv_b = Path(csv_b)
    output_csv = Path(output_csv)

    if output_csv.exists() and not overwrite:
        raise FileExistsError(output_csv)

    df_a = pd.read_csv(csv_a)
    df_b = pd.read_csv(csv_b)

    for name, df in [("A", df_a), ("B", df_b)]:
        if "path_maps" not in df.columns:
            raise ValueError(f"CSV {name} does not contain a 'path_maps' column")

    paths_in_a = set(df_a["path_maps"].dropna().astype(str))
    subset_b = df_b[df_b["path_maps"].astype(str).isin(paths_in_a)].copy()

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    subset_b.to_csv(output_csv, index=False)

    print(f"Rows in A:       {len(df_a)}")
    print(f"Rows in B:       {len(df_b)}")
    print(f"Rows retained:   {len(subset_b)}")
    print(f"Unique matched paths: {subset_b['path_maps'].nunique()}")
    print(f"Saved to: {output_csv}")

    return subset_b


# Notebook cell 48.
def remap_paths(df, col="path"):
    return df[col].str.replace("graph_st_full_production", "spherical_st_out", regex=False) \
                  .str.replace("cl+graphst", "cl+sphst", regex=False)


# Queue builder imported by notebook cells 40-41, extracted to avoid runner imports.
def build_run_queue_ng(
    ng_out_dir,
    graph_out_dir,
    run_queue_csv,
    *,
    survey="des_decade",
    tomo_bins=(0, 1, 2, 3),
    overwrite=False,
):
    """Create a master queue CSV from completed ``NG.py`` map products.

    ``ng_out_dir`` must contain realization directories named
    ``<simulation>_r<rotation>_n<noise_id>``. Each realization must contain
    ``maps/{survey}_mask.npy``, all requested zero-based tomographic map files,
    and ``cosmology.json``. The resulting CSV has the exact required columns
    consumed by :func:`load_master_run_queue`.

    ``delta_rot`` is written as zero because NG maps have already been rotated;
    the NG loader deliberately ignores that DES-Y6 preprocessing field.
    """
    ng_out_dir = Path(ng_out_dir).expanduser().resolve()
    graph_out_dir = Path(graph_out_dir).expanduser().resolve()
    run_queue_csv = Path(run_queue_csv).expanduser().resolve()
    if run_queue_csv.exists() and not overwrite:
        raise FileExistsError(run_queue_csv)
    tomo_bins = tuple(int(tomo) for tomo in tomo_bins)

    if not ng_out_dir.is_dir():
        raise FileNotFoundError(f"NG output directory not found: {ng_out_dir}")
    if not tomo_bins:
        raise ValueError("tomo_bins must contain at least one bin")

    tag_pattern = re.compile(r"^(?P<sim>.+)_r(?P<rot>\d+)_n(?P<noise>\d+)$")
    tomo_tag = "tomo_" + "-".join(str(tomo) for tomo in tomo_bins)
    rows = []
    incomplete = []

    for realization_dir in sorted(path for path in ng_out_dir.iterdir() if path.is_dir()):
        match = tag_pattern.match(realization_dir.name)
        if match is None:
            continue

        maps_dir = realization_dir / "maps"
        required = [maps_dir / f"{survey}_mask.npy"]
        required.extend(
            maps_dir / f"{survey}_bin{tomo}_kappa.npy"
            for tomo in tomo_bins
        )
        required.append(realization_dir / "cosmology.json")
        missing = [path for path in required if not path.is_file()]
        if missing:
            incomplete.append((realization_dir, missing))
            continue

        sim = match.group("sim")
        rotation = int(match.group("rot"))
        noise_id = int(match.group("noise"))
        path_measurement = (
            graph_out_dir
            / realization_dir.name
            / f"cl+graphst_ng_{survey}_{tomo_tag}.npy"
        )
        rows.append({
            "path_maps": str(realization_dir),
            "rot": rotation,
            "delta_rot": 0,
            "noise_rel": noise_id,
            "path_measurement": str(path_measurement),
            "experiment": f"NG_{survey}",
            "run_family": sim.split("_", 1)[0],
            "simulation": sim,
            "survey": survey,
        })

    if not rows:
        raise RuntimeError(
            f"No complete NG realizations for survey {survey!r} were found "
            f"under {ng_out_dir}"
        )

    run_queue_csv.parent.mkdir(parents=True, exist_ok=True)
    temporary = run_queue_csv.with_name(
        f".{run_queue_csv.name}.{os.getpid()}.tmp"
    )
    fieldnames = [
        "global_index",
        "path_maps",
        "rot",
        "delta_rot",
        "noise_rel",
        "path_measurement",
        "experiment",
        "run_family",
        "simulation",
        "survey",
    ]
    try:
        with temporary.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            for global_index, row in enumerate(rows):
                writer.writerow({"global_index": global_index, **row})
        temporary.replace(run_queue_csv)
    finally:
        if temporary.exists():
            temporary.unlink()

    print(
        f"NG run queue: wrote {len(rows)} complete realizations to "
        f"{run_queue_csv}; skipped {len(incomplete)} incomplete directories"
    )
    return run_queue_csv


def add_measurement_paths(frame, output_root=DEFAULT_OUTPUT_ROOT):
    """Extend a graph queue using the notebook's NG filename/root mapping.

    Each output column keeps the realization directory and tomographic suffix.
    Input map paths, realization ordering and parameter columns are preserved.
    """
    frame = frame.copy()
    original = [Path(value) for value in frame['path_measurement']]
    for column, directory, token, _, _ in MEASUREMENTS.values():
        frame[column] = [str(Path(output_root) / directory / path.parent.name /
                             path.name.replace('graphst', token)) for path in original]
        if frame[column].duplicated().any():
            raise ValueError(f'Duplicate measurement destinations in {column}')
    return frame


def validate_output(path, *, stat_key='spherical_st', expected_pairs=None,
                    required_keys=None, expected_width=None, analysis_id=None):
    """Notebook cell 52 validation with explicit dependencies and ST-family selection.

    Returns (status, detail). Shape/finite checks establish file readability.
    Supply analysis_id to additionally check a flat estimator identity.
    """
    path = Path(path)
    if not path.is_file():
        return 'missing', ''
    if expected_pairs is None:
        expected_pairs = [(i, j) for i in range(4) for j in range(i, 4)]
    expected_pairs = [tuple(pair) for pair in expected_pairs]
    required = {stat_key, 'pair_index', 'sims_pars'}
    if required_keys is not None:
        required.update(required_keys)
    try:
        payload = np.load(path, allow_pickle=True).item()
        if not isinstance(payload, dict):
            return 'invalid', 'saved object is not a dict'
        missing = required - set(payload)
        if missing:
            return 'invalid', f'missing keys {sorted(missing)}'
        vector = np.asarray(payload[stat_key])
        if vector.ndim != 2 or vector.shape[0] != len(expected_pairs) or not vector.shape[1]:
            return 'invalid', f'unexpected {stat_key} shape {vector.shape}'
        if expected_width is not None and vector.shape[1] != expected_width:
            return 'invalid', f'expected {expected_width} features per pair, got {vector.shape[1]}'
        if not np.isfinite(vector).all() or not np.any(vector):
            return 'invalid', 'nonfinite or identically zero ST'
        if [tuple(pair) for pair in payload['pair_index']] != expected_pairs:
            return 'invalid', 'unexpected pair_index'
        if analysis_id is not None and payload.get('analysis_id') != analysis_id:
            return 'invalid', 'analysis_id mismatch'
        return 'complete', f'{stat_key}_shape={vector.shape}'
    except Exception as error:
        return 'corrupt', repr(error)


def _save_frame(frame, path, overwrite=False):
    """Write one CSV atomically, keeping an existing destination unless requested."""
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    try:
        frame.to_csv(temporary, index=False)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def audit_run_queue(queue_csv, audit_csv, resume_csv, invalid_csv, *,
                    method='spherical', limit=None, analysis_id=None, overwrite=False):
    """Notebook cells 52-54 audit and resume tables for one measurement family.

    The queue columns and original row order are retained in the resume table.
    Measurement arrays are read without invoking a scattering transform.
    """
    outputs = [Path(path) for path in (audit_csv, resume_csv, invalid_csv)]
    if len(set(path.resolve() for path in outputs)) != len(outputs):
        raise ValueError('Audit, resume and invalid outputs must be distinct')
    if Path(queue_csv).resolve() in {path.resolve() for path in outputs}:
        raise ValueError('Audit outputs must have separate paths from the input queue')
    for path in outputs:
        if path.exists() and not overwrite:
            raise FileExistsError(path)
    column, _, _, key, width = MEASUREMENTS[method]
    frame = pd.read_csv(queue_csv)
    if limit is not None:
        if limit < 1:
            raise ValueError('limit must be positive')
        frame = frame.iloc[:limit].copy()
    results = [validate_output(path, stat_key=key, expected_width=width,
                               analysis_id=analysis_id) for path in frame[column]]
    audit = frame.assign(status=[status for status, _ in results],
                         detail=[detail for _, detail in results])
    _save_frame(audit, audit_csv, overwrite)
    _save_frame(frame.loc[audit.status != 'complete'], resume_csv, overwrite)
    _save_frame(audit.loc[audit.status.isin(['invalid', 'corrupt'])], invalid_csv, overwrite)
    print(audit.status.value_counts().to_string())
    return audit


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    catalog = commands.add_parser('catalog', help='Read cosmology.json files and save one row per cosmology')
    catalog.add_argument('--ng-out-dir', type=Path, required=True)
    catalog.add_argument('--output-csv', type=Path, required=True)
    catalog.add_argument('--expected-unique', type=int, default=723)
    catalog.add_argument('--overwrite', action='store_true')
    queue = commands.add_parser('queue', help='Build a common NG measurement queue from saved map directories')
    queue.add_argument('--ng-out-dir', type=Path, required=True)
    queue.add_argument('--output-csv', type=Path, default=PROJECT_DIR / 'queues/ng_run_queue.csv')
    queue.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    queue.add_argument('--survey', default='des_decade')
    queue.add_argument('--tomo-bins', type=int, nargs='+', default=[0, 1, 2, 3])
    queue.add_argument('--overwrite', action='store_true')
    audit = commands.add_parser('audit', help='Write output status, resume queue and invalid-output tables')
    audit.add_argument('--queue-csv', type=Path, default=PROJECT_DIR / 'queues/ng_run_queue.csv')
    audit.add_argument('--method', choices=MEASUREMENTS, default='spherical')
    audit.add_argument('--output-dir', type=Path, required=True)
    audit.add_argument('--limit', type=int)
    audit.add_argument('--analysis-id')
    audit.add_argument('--overwrite', action='store_true')
    args = parser.parse_args(argv)
    if args.command == 'catalog':
        return save_cosmology_parameters_csv(args.ng_out_dir, args.output_csv,
            args.expected_unique, overwrite=args.overwrite)
    if args.command == 'queue':
        build_run_queue_ng(args.ng_out_dir, args.output_root / 'graph_st_ng',
            args.output_csv, survey=args.survey, tomo_bins=args.tomo_bins,
            overwrite=args.overwrite)
        frame = add_measurement_paths(pd.read_csv(args.output_csv), args.output_root)
        _save_frame(frame, args.output_csv, overwrite=True)
        return frame
    return audit_run_queue(args.queue_csv, args.output_dir / 'output_audit.csv',
        args.output_dir / 'resume_run_queue.csv', args.output_dir / 'invalid_outputs.csv',
        method=args.method, limit=args.limit, analysis_id=args.analysis_id, overwrite=args.overwrite)


if __name__ == '__main__':
    main()

