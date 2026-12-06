"""Compute DES tomographic C_ell and spherical scattering coefficients.

This is the spherical/``somapy.harmonic`` counterpart of
``run_st_DES_crossbin_graph_new.py``. For each mock it loads and preprocesses
the four DES tomographic maps, computes C_ell, performs only four map-to-alm
transforms, constructs the ten auto/cross fields in harmonic space, and runs
``HealpixScatterTransform.from_alm`` on all ten fields.

Usage: python run_st_DES_crossbin_ducc.py --config config/config_ducc.yml

The run is restart-safe: complete existing outputs are skipped and incomplete
or corrupt outputs are recomputed. Files are written atomically.
"""

# Set thread limits before importing NumPy/healpy. Four preprocessing workers
# sharing one Slurm allocation should not each spawn all CPU threads.
import os

_DEFAULT_TOMO_WORKERS = int(os.environ.get("TOMO_WORKERS", "4"))
_TOTAL_CPUS = int(
    os.environ.get(
        "SLURM_CPUS_PER_TASK",
        os.environ.get("SLURM_CPUS_ON_NODE", os.environ.get("OMP_NUM_THREADS", "16")),
    )
)
_THREADS_PER_WORKER = max(1, _TOTAL_CPUS // max(1, _DEFAULT_TOMO_WORKERS))
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, str(_THREADS_PER_WORKER))

import argparse
import csv
import gc
import hashlib
import json
from pathlib import Path
import shutil
import timeit
import traceback

import healpy as hp
import numpy as np
import yaml
import h5py
from multiprocessing import Pool, Manager

from run_measurements_DES_DECADE import load_maps_h5, pre_process_maps_parallel


def load_ng_kappa_maps(realization_dir, survey, tomo_bins, nside):
    """Load already-preprocessed NG.py RING kappa maps, mask, and cosmology."""
    realization_dir = Path(realization_dir)
    maps_dir = realization_dir / "maps"
    mask_path = maps_dir / f"{survey}_mask.npy"
    cosmology_path = realization_dir / "cosmology.json"
    if not mask_path.is_file():
        raise FileNotFoundError(f"NG survey mask not found: {mask_path}")
    if not cosmology_path.is_file():
        raise FileNotFoundError(f"NG cosmology file not found: {cosmology_path}")
    mask_ring = np.asarray(np.load(mask_path, allow_pickle=False), dtype=bool)
    expected_npix = hp.nside2npix(int(nside))
    if mask_ring.shape != (expected_npix,):
        raise ValueError(f"NG mask {mask_path} has shape {mask_ring.shape}; expected ({expected_npix},) for nside={nside}")
    maps_ring = []
    for tomo in tomo_bins:
        map_path = maps_dir / f"{survey}_bin{int(tomo)}_kappa.npy"
        if not map_path.is_file():
            raise FileNotFoundError(f"NG kappa map not found: {map_path}")
        field = np.asarray(np.load(map_path, allow_pickle=False))
        if field.shape != (expected_npix,):
            raise ValueError(f"NG kappa map {map_path} has shape {field.shape}; expected ({expected_npix},)")
        maps_ring.append(field)
    maps_ring = np.stack(maps_ring, axis=0)
    with cosmology_path.open() as stream:
        cosmology = json.load(stream)
    if not isinstance(cosmology, dict) or not cosmology:
        raise ValueError(f"Invalid cosmology dictionary in {cosmology_path}")
    maps_dict = {tomo: {"E": maps_ring[i]} for i, tomo in enumerate(tomo_bins)}
    return maps_ring, maps_dict, mask_ring, cosmology


def calculate_ng_cl(maps_ring, mask_ring, lmax, ell_min, n_ell_bins):
    """Return a binned auto/cross pseudo-C_ell vector for direct NG maps.

    The return layout is ``(values, ell_centres)`` so existing consumers that
    use ``output['cl'][0]`` continue to receive the flattened data vector.
    Pair ordering is ``(0,0), (0,1), ...`` as for graph-ST ``pair_index``.
    """
    maps_ring = np.asarray(maps_ring)
    mask_ring = np.asarray(mask_ring, dtype=bool)
    lmax = min(int(lmax), 3 * hp.npix2nside(mask_ring.size) - 1)
    edges = np.geomspace(int(ell_min), lmax + 1, int(n_ell_bins) + 1)
    edges = np.rint(edges).astype(int)
    edges[0] = int(ell_min)
    edges[-1] = lmax + 1
    if np.any(np.diff(edges) <= 0):
        raise ValueError("Cl bin edges are not strictly increasing")

    ell = np.arange(lmax + 1)
    ell_centres = np.empty(n_ell_bins, dtype=float)
    binned_pairs = []
    f_sky = float(mask_ring.mean())
    if f_sky <= 0:
        raise ValueError("NG mask contains no valid pixels")

    for i in range(maps_ring.shape[0]):
        for j in range(i, maps_ring.shape[0]):
            cl = hp.anafast(
                maps_ring[i], maps_ring[j], lmax=lmax, iter=0,
            ) / f_sky
            binned = np.empty(n_ell_bins, dtype=float)
            for k, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
                selection = (ell >= lo) & (ell < hi)
                weights = 2.0 * ell[selection] + 1.0
                binned[k] = np.average(cl[selection], weights=weights)
                if i == 0 and j == 0:
                    ell_centres[k] = np.average(ell[selection], weights=weights)
            binned_pairs.append(binned)

    return np.concatenate(binned_pairs), ell_centres


def log_progress(log_file, message, t_start=None, t_step=None, t_end=None):
    """Write one timing line to stdout and the per-task log."""
    now = timeit.default_timer() if t_end is None else float(t_end)
    parts = [message]
    if t_step is not None:
        parts.append("step_time={:.3f}s".format(now - t_step))
    if t_start is not None:
        parts.append("wall_time={:.3f}s".format(now - t_start))
    line = " | ".join(parts) + "\n"
    with open(log_file, "a") as stream:
        stream.write(line)
    print(line, end="", flush=True)
    # Exclude log I/O from the next step's timer.
    return timeit.default_timer()


def infer_slurm_shard(default_id=0, default_n=1):
    """Infer a zero-based shard id and shard count from Slurm array variables."""
    if "SLURM_ARRAY_TASK_ID" not in os.environ:
        return default_id, default_n
    task_id = int(os.environ["SLURM_ARRAY_TASK_ID"])
    task_min = int(os.environ.get("SLURM_ARRAY_TASK_MIN", "0"))
    task_count = int(os.environ.get("SLURM_ARRAY_TASK_COUNT", str(default_n)))
    return task_id - task_min, task_count


def load_master_run_queue(csv_path):
    """Load runs as [path_maps, rot, delta_rot, noise_rel, path_measurement]."""
    runs = []
    experiments = set()
    letters = set()
    with open(csv_path, "r", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"path_maps", "rot", "delta_rot", "noise_rel", "path_measurement"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{csv_path} is missing required columns: {sorted(missing)}")
        for row in reader:
            runs.append(
                [
                    row["path_maps"],
                    int(row["rot"]),
                    int(row["delta_rot"]),
                    int(row["noise_rel"]),
                    row["path_measurement"],
                ]
            )
            if row.get("experiment"):
                experiments.add(row["experiment"])
            if row.get("run_family"):
                family = row["run_family"]
                letters.add(family[4:] if family.startswith("runs") else family)
    return runs, sorted(experiments), sorted(letters)


def resolve_measurement_path(
    queue_path,
    out_dir,
    *,
    use_queue_output_paths=False,
    queue_output_token="cl+graphst",
    output_token="cl+sphst",
):
    """Map a graph queue path to a non-colliding spherical output path."""
    queue_path = Path(queue_path)
    if use_queue_output_paths:
        return str(queue_path)
    name = queue_path.name
    if queue_output_token and queue_output_token in name:
        name = name.replace(queue_output_token, output_token, 1)
    elif output_token and not name.startswith(output_token):
        name = f"{output_token}_{name}"
    return str(Path(out_dir) / queue_path.parent.name / name)


def save_runs_csv(
    runs,
    out_dir,
    *,
    shard_id,
    n_shards,
    start_index,
    max_runs,
    path_resolver,
):
    """Atomically save the exact queue assigned to this task for auditing."""
    out_path = Path(out_dir) / f"run_queue_shard_{shard_id:04d}_of_{n_shards:04d}.csv"
    tmp_path = out_path.with_name(out_path.name + f".tmp.{os.getpid()}")
    fieldnames = [
        "local_index", "global_index", "path_maps", "rot", "delta_rot",
        "noise_rel", "queue_path_measurement", "path_measurement", "shard_id",
        "n_shards", "start_index", "max_runs",
    ]
    with open(tmp_path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for local_index, run in enumerate(runs):
            path_maps, rot, delta_rot, noise_rel, queue_path = run
            writer.writerow(
                {
                    "local_index": local_index,
                    "global_index": shard_id + (start_index + local_index) * n_shards,
                    "path_maps": path_maps,
                    "rot": rot,
                    "delta_rot": delta_rot,
                    "noise_rel": noise_rel,
                    "queue_path_measurement": queue_path,
                    "path_measurement": path_resolver(queue_path),
                    "shard_id": shard_id,
                    "n_shards": n_shards,
                    "start_index": start_index,
                    "max_runs": "" if max_runs is None else max_runs,
                }
            )
    os.replace(tmp_path, out_path)
    return str(out_path)


def _load_map(value, dtype=np.float64):
    """Load either an in-memory map or a path emitted by preprocessing."""
    if isinstance(value, (str, bytes, os.PathLike)):
        value = np.load(value, allow_pickle=True)
    return np.asarray(value, dtype=dtype)


def _block_until_ready(tree):
    """Synchronize a JAX pytree across supported JAX releases."""
    import jax
    try:
        jax.block_until_ready(tree)
    except (AttributeError, TypeError):
        jax.tree_util.tree_map(
            lambda value: value.block_until_ready() if hasattr(value, "block_until_ready") else value,
            tree,
        )


def _standardize_scattering_result(result, n_pairs):
    """Convert somapy's tuple to consistently shaped NumPy arrays."""
    if not isinstance(result, (tuple, list)) or len(result) != 6:
        raise RuntimeError(
            "HealpixScatterTransform.from_alm must return "
            "(mean, var, S1, P00, C01, C11)."
        )
    mean, var, s1, p00, c01, c11 = [np.asarray(value) for value in result]
    return {
        "mean": mean,
        "var": var,
        "S1": s1.reshape(n_pairs, -1),
        "P00": p00.reshape(n_pairs, -1),
        "C01": c01.reshape(n_pairs, -1),
        "C11": c11.reshape(n_pairs, -1),
    }


def measure_spherical_pools(st, alm, pools, *, threads=None):
    """Evaluate the existing spherical wavelets on one or more pooling grids.

    Pool descriptors contain native RING pixels or per-band positions and
    weights. The full-survey input and spherical modulus are shared by all pools.
    """
    from pixell import curvedsky
    from run_st_DES_crossbin_flat import pool_st_fields

    alm = st._prepare(alm)
    modulus = {}
    for inner in range(st.J_min + 1, st.J + 1):
        if getattr(st, "modulus_refinement", 1) > 1:
            modulus[inner] = [m for _, m in st._modulus_modes(alm, inner)]
        else:
            wave = st.wavelet(alm, st.L - 1, inner)
            modulus[inner] = [st.analysis(st.xp.abs(w), inner) for w in wave]
            del wave

    def sample(modes, lmax_in, j, pool):
        band = st.Lj[j]
        a = st._transfer(modes, lmax_in, band)
        info = st.ainfos[band]
        comps = []
        for spin in st.orders:
            filtered = np.asarray(a * st.fl[j, spin])
            source = (filtered[None] if spin == 0
                      else np.stack([-filtered, np.zeros_like(filtered)]))
            if "positions" in pool:
                values = curvedsky.alm2map_pos(source, pool["positions"][band],
                                              ainfo=info, spin=[spin], nthread=threads)
            else:
                values = curvedsky.alm2map_healpix(source, ainfo=info, spin=[spin],
                                                 nside=pool["nside"], nthread=threads)
                values = values[:, pool["pixels"]]
            comps.append(values[0])
            if spin:
                comps.append(-values[1])
        return np.asarray(st.G) @ np.stack(comps)

    return {
        name: pool_st_fields(
            st, lambda j: sample(alm, st.L - 1, j, pool),
            lambda j, inner, g: sample(modulus[inner][g], st.binfos[inner].lmax, j, pool),
            lambda j: ((pool["weights"][st.Lj[j]], pool["areas"][st.Lj[j]])
                       if "positions" in pool else (pool["pixel_area"], pool["area"])),
        )
        for name, pool in pools.items()
    }


def calculate_full_tomo_st_timed(
    maps_dict,
    st,
    *,
    alm_lmax,
    tomo_bins=(0, 1, 2, 3),
    combine="mean",
    mask=None,
    input_ordering="RING",
    zero_outside_mask=True,
    batched_st_fn=None,
    jax_batch_size=2,
    jax_device=None,
    verbose=False,
    pooling_pixels=None,
):
    """Compute spherical ST statistics for all unique tomographic pairs.

    Four maps are transformed to harmonic space once. Linearity then gives all
    auto/cross-pair alms, avoiding six redundant ``map2alm`` calls.
    """
    tomo_bins = list(tomo_bins)
    pair_index = [
        (tomo_bins[i], tomo_bins[j])
        for i in range(len(tomo_bins))
        for j in range(i, len(tomo_bins))
    ]
    n_pairs = len(pair_index)
    ordering = str(input_ordering).upper()
    if ordering not in {"RING", "R", "NESTED", "NEST"}:
        raise ValueError("input_ordering must be RING/R or NESTED/NEST")
    if combine not in {"mean", "sum"}:
        raise ValueError("combine must be 'mean' or 'sum'")
    if batched_st_fn is not None and int(jax_batch_size) < 1:
        raise ValueError("jax_batch_size must be >= 1")

    # Disk I/O is reported separately from the statistic-compute time.
    t0 = timeit.default_timer()
    kappa = {}
    mask_ring = None if mask is None else np.asarray(mask, dtype=bool)
    for tomo in tomo_bins:
        field = _load_map(maps_dict[tomo]["E"])
        if ordering in {"NESTED", "NEST"}:
            field = hp.reorder(field, n2r=True)
        if mask_ring is not None and field.shape != mask_ring.shape:
            raise ValueError(
                f"Map/mask shape mismatch for tomo {tomo}: {field.shape} vs {mask_ring.shape}"
            )
        if zero_outside_mask:
            if mask_ring is None:
                raise ValueError("zero_outside_mask=True requires a mask")
            valid = mask_ring & np.isfinite(field)
            cleaned = np.zeros_like(field)
            cleaned[valid] = field[valid]
            field = cleaned
        elif not np.all(np.isfinite(field)):
            raise ValueError(f"Non-finite pixels found in tomo bin {tomo}")
        kappa[tomo] = field
    t_load = timeit.default_timer() - t0

    t_compute0 = timeit.default_timer()
    t0 = timeit.default_timer()
    alms = {
        tomo: hp.map2alm(kappa[tomo], lmax=int(alm_lmax), iter=int(st.niter))
        for tomo in tomo_bins
    }
    t_map2alm = timeit.default_timer() - t0
    del kappa

    t0 = timeit.default_timer()
    pair_alms = []
    for tomo_i, tomo_j in pair_index:
        if tomo_i == tomo_j:
            pair_alm = alms[tomo_i]
        elif combine == "mean":
            pair_alm = 0.5 * (alms[tomo_i] + alms[tomo_j])
        else:
            pair_alm = alms[tomo_i] + alms[tomo_j]
        pair_alms.append(pair_alm)
    pair_alms = np.stack(pair_alms, axis=0)
    t_pair_build = timeit.default_timer() - t0
    del alms

    t0 = timeit.default_timer()
    if pooling_pixels is not None:
        pixel_area = hp.nside2pixarea(hp.npix2nside(mask_ring.size))
        pool = dict(pixels=pooling_pixels, nside=hp.npix2nside(mask_ring.size),
                    pixel_area=pixel_area, area=pixel_area * len(pooling_pixels))
        rows = []
        for alm in pair_alms:
            if jax_device is not None:
                import jax
                alm = jax.device_put(alm, jax_device)
            monopole = float(np.abs(alm[0]) / (2*np.sqrt(np.pi)))
            power = np.abs(np.asarray(alm))**2
            variance = (power[1:alm_lmax+1].sum() + 2*power[alm_lmax+1:].sum()) / (4*np.pi)
            vectors = measure_spherical_pools(st, alm, {"matched": pool})["matched"]
            rows.append((monopole, variance, *vectors))
        native_result = tuple(np.stack(column) for column in zip(*rows))
    elif batched_st_fn is not None:
        import jax
        import jax.numpy as jnp
        batches = [[] for _ in range(6)]
        for start in range(0, n_pairs, int(jax_batch_size)):
            stop = min(start + int(jax_batch_size), n_pairs)
            host_batch = pair_alms[start:stop]
            if jax_device is None:
                alm_batch = jnp.asarray(host_batch)
            else:
                alm_batch = jax.device_put(host_batch, device=jax_device)
            result_batch = batched_st_fn(alm_batch)
            _block_until_ready(result_batch)
            result_batch = jax.device_get(result_batch)
            for destination, value in zip(batches, result_batch):
                destination.append(np.asarray(value))
            del alm_batch, result_batch
        native_result = tuple(np.concatenate(parts, axis=0) for parts in batches)
    else:
        serial = [[] for _ in range(6)]
        for pair_alm in pair_alms:
            result_one = st.from_alm(pair_alm)
            values = [np.asarray(value) for value in result_one]
            for destination, value in zip(serial, values):
                destination.append(value)
        native_result = tuple(np.stack(parts, axis=0) for parts in serial)
    t_st = timeit.default_timer() - t0

    components = _standardize_scattering_result(native_result, n_pairs)
    st_out = np.concatenate(
        [components["S1"], components["P00"], components["C01"], components["C11"]],
        axis=1,
    )
    t_compute = timeit.default_timer() - t_compute0
    timing = {
        "load_four_maps_s": t_load,
        "map2alm_4_tomo_s": t_map2alm,
        "build_pair_alms_s": t_pair_build,
        "st_all_pairs_s": t_st,
        "compute_total_s": t_compute,
        "with_disk_load_s": t_load + t_compute,
    }

    if verbose:
        print("\n========== spherical ST: one DES mock ==========")
        print(f"load four maps       : {t_load:9.3f} s")
        print(f"4 x map2alm          : {t_map2alm:9.3f} s")
        print(f"build pair alms      : {t_pair_build:9.3f} s")
        print(f"ST all {n_pairs:2d} pairs     : {t_st:9.3f} s")
        print("------------------------------------------------")
        print(f"COMPUTE TOTAL        : {t_compute:9.3f} s")
        print(f"including disk load  : {t_load + t_compute:9.3f} s")
        print("pair ordering:", pair_index)
        print("full ST shape:", st_out.shape)
        print("================================================\n")

    return {
        "st": st_out,
        "S1": components["S1"],
        "S2": components["P00"],
        "S3": components["C01"],
        "S4": components["C11"],
        "P00": components["P00"],
        "C01": components["C01"],
        "C11": components["C11"],
        "mean": components["mean"],
        "var": components["var"],
        "pair_index": pair_index,
        "timing": timing,
    }


def _mask_fingerprint(mask):
    """Compact exact fingerprint ensuring a cached ST sees one fixed mask."""
    packed = np.packbits(np.asarray(mask, dtype=bool), bitorder="little")
    return hashlib.blake2b(packed, digest_size=16).hexdigest()


def build_scatter_transform(
    mask_ring,
    *,
    harmonic_lmax,
    N,
    J_min,
    cut,
    lmax_trunc,
    niter,
    backend,
    jax_platform,
    jax_device_index,
    jax_enable_x64,
    jax_batch_size,
):
    """Construct somapy ST once and, for JAX, its vmapped JIT callable."""
    backend = str(backend).lower()
    if backend not in {"jax", "numpy"}:
        raise ValueError("backend must be 'jax' or 'numpy'")

    jax_device = None
    batched_st_fn = None
    if backend == "jax":
        import jax
        jax.config.update("jax_enable_x64", bool(jax_enable_x64))
        platform = None if str(jax_platform).lower() == "auto" else str(jax_platform).lower()
        devices = jax.devices(platform)
        if not devices:
            raise RuntimeError(f"No JAX devices found for platform={jax_platform!r}")
        if not 0 <= int(jax_device_index) < len(devices):
            raise ValueError(
                f"jax_device_index={jax_device_index} is invalid; available devices={devices}"
            )
        jax_device = devices[int(jax_device_index)]

    from somapy import harmonic
    kwargs = dict(
        lmax=int(harmonic_lmax),
        N=int(N),
        J_min=int(J_min),
        mask=np.asarray(mask_ring, dtype=bool),
        cut=bool(cut),
        lmax_trunc=bool(lmax_trunc),
        niter=int(niter),
        backend=backend,
    )
    if jax_device is None:
        transform = harmonic.HealpixScatterTransform(**kwargs)
    else:
        import jax
        jax.config.update("jax_enable_x64", True) 
        with jax.default_device(jax_device):
            transform = harmonic.HealpixScatterTransform(**kwargs)
            batched_st_fn = jax.jit(jax.vmap(transform.from_alm))

    metadata = {
        "lmax": int(harmonic_lmax),
        "N": int(N),
        "J_min": int(J_min),
        "cut": bool(cut),
        "lmax_trunc": bool(lmax_trunc),
        "niter": int(niter),
        "backend": backend,
        "jax_platform": str(jax_platform),
        "jax_device_index": int(jax_device_index),
        "jax_enable_x64": bool(jax_enable_x64),
        "jax_batch_size": int(jax_batch_size),
        "device": None if jax_device is None else str(jax_device),
    }
    return transform, batched_st_fn, jax_device, metadata


def output_is_complete(path, expected_n_pairs):
    """Return ``(complete, reason)`` for a saved spherical-ST output."""
    try:
        payload = np.load(path, allow_pickle=True).item()
        required = {"cl", "st", "spherical_st", "pair_index", "sims_pars"}
        missing = required - set(payload)
        if missing:
            return False, f"missing keys {sorted(missing)}"
        st_out = np.asarray(payload["spherical_st"])
        if st_out.ndim != 2 or st_out.shape[0] != expected_n_pairs:
            return False, f"unexpected spherical_st shape {st_out.shape}"
        if not np.all(np.isfinite(st_out)) or not np.any(st_out):
            return False, "spherical_st is non-finite or identically zero"
        if len(payload["pair_index"]) != expected_n_pairs:
            return False, "pair_index length mismatch"
        return True, "ok"
    except Exception as error:
        return False, f"cannot read output: {error}"


def atomic_save_npy(path, payload):
    """Write one NumPy payload without exposing a partial final file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + f".tmp.{os.getpid()}")
    try:
        with open(tmp_path, "wb") as stream:
            np.save(stream, payload, allow_pickle=True)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def remove_mock_temp_dir(temp_dir, temp_root):
    """Remove one mock directory, refusing targets outside ``temp_root``."""
    target = Path(temp_dir).resolve()
    root = Path(temp_root).resolve()
    if target == root or root not in target.parents:
        raise RuntimeError(
            f"Refusing unsafe temporary-directory cleanup: target={target}, root={root}"
        )
    shutil.rmtree(target)
def main(
    out_dir,
    *,
    master_queue_csv,
    use_des_y6_mocks=True,
    ng_survey="des_decade",
    shard_id=0,
    n_shards=1,
    total_max_runs=None,
    max_runs=None,
    start_index=0,
    temp_folder="/pscratch/sd/m/mzhao2/_spherical_st_temp",
    tomo_workers=4,
    nside=1024,
    tomo_bins=(0, 1, 2, 3),
    cl_lmin=50,
    cl_lmax=2000,
    ell_min=30,
    n_ell_bins=25,
    harmonic_lmax=None,
    N=3,
    J_min=7,
    cut=True,
    lmax_trunc=True,
    niter=3,
    backend="jax",
    jax_platform="auto",
    jax_device_index=0,
    jax_enable_x64=False,
    jax_batch_size=2,
    crossbin_mode="mean",
    input_ordering="RING",
    zero_outside_mask=True,

    # Kept only for compatibility with existing config_ducc.yml.
    # We no longer require every mock to have the same mask; instead,
    # one HealpixScatterTransform is cached per distinct mask.
    verify_mask_consistency=True,

    validate_existing_outputs=True,
    use_queue_output_paths=False,
    queue_output_token="cl+graphst",
    output_token="cl+sphst",
    verbose_st=False,
    cleanup_temp=True,
    matched_flat_config=None,
    matched_modulus_refinement=1,
):
    """Run the complete C_ell + spherical-ST production pipeline."""

    # ------------------------------------------------------------------
    # Job setup
    # ------------------------------------------------------------------
    t_job_start = timeit.default_timer()

    out_dir = str(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(temp_folder, exist_ok=True)

    if int(n_shards) < 1 or not 0 <= int(shard_id) < int(n_shards):
        raise ValueError(
            f"Require 0 <= shard_id < n_shards; got "
            f"{shard_id}, {n_shards}"
        )

    if int(start_index) < 0:
        raise ValueError("start_index must be non-negative")

    tomo_bins = list(tomo_bins)

    if not tomo_bins or len(set(tomo_bins)) != len(tomo_bins):
        raise ValueError(
            "tomo_bins must be non-empty and unique"
        )

    if crossbin_mode not in {"mean", "sum"}:
        raise ValueError(
            "crossbin_mode must be 'mean' or 'sum'"
        )

    # ------------------------------------------------------------------
    # Harmonic bandlimit
    # ------------------------------------------------------------------
    max_healpix_lmax = 3 * int(nside) - 1

    if harmonic_lmax is None:
        harmonic_lmax = max_healpix_lmax

    harmonic_lmax = int(harmonic_lmax)

    if not 0 <= harmonic_lmax <= max_healpix_lmax:
        raise ValueError(
            f"harmonic_lmax must be between 0 and "
            f"{max_healpix_lmax} for nside={nside}"
        )

    pooling_cache = {}
    pooling_id = None
    if matched_flat_config is not None:
        import run_st_DES_crossbin_flat as flat
        from somapy import harmonic
        flat_cfg = flat.load_run_config(matched_flat_config)
        if use_des_y6_mocks or use_queue_output_paths or not validate_existing_outputs:
            raise ValueError("Matched pooling requires NG input, isolated output routing and restart validation")
        common = dict(nside=nside, ng_survey=ng_survey, tomo_bins=list(tomo_bins),
                      harmonic_lmax=harmonic_lmax, N=N, J_min=J_min, niter=niter,
                      crossbin_mode=crossbin_mode, lmax_trunc=lmax_trunc,
                      zero_outside_mask=zero_outside_mask)
        if flat_cfg["pooling"] != "healpix" or any(flat_cfg[key] != value for key, value in common.items()):
            raise ValueError("Spherical science settings must match the flat HEALPix-pooling config")
        signature = dict(common=common, cut=cut, backend=backend,
                         modulus_refinement=matched_modulus_refinement,
                         paths=[hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in
                                (__file__, flat.__file__, harmonic.__file__, matched_flat_config)])
        pooling_id = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------
    job_id = os.environ.get(
        "SLURM_JOB_ID",
        "nojid",
    )

    task_id = os.environ.get(
        "SLURM_ARRAY_TASK_ID",
        str(shard_id),
    )

    log_file = os.path.join(
        out_dir,
        f"log_job{job_id}_task{task_id}.txt",
    )

    with open(log_file, "w") as stream:
        stream.write(
            "=== run_st_DES_crossbin_ducc.py "
            f"out_dir={out_dir} "
            f"job_id={job_id} "
            f"task_id={task_id} "
            f"shard_id={shard_id} "
            f"n_shards={n_shards} ===\n"
        )

    # ------------------------------------------------------------------
    # Load fixed master queue
    # ------------------------------------------------------------------
    t_setup_start = timeit.default_timer()

    mock_type = "DES-Y6 HDF5 shear-map mocks" if use_des_y6_mocks else f"NG NumPy kappa-map mocks (survey={ng_survey})"
    log_progress(log_file, f"SETUP: mock_type={mock_type}")

    log_progress(
        log_file,
        "SETUP: loading fixed master queue",
    )

    runs_all, experiments, letters = load_master_run_queue(
        master_queue_csv
    )

    n_before_cap = len(runs_all)

    if total_max_runs is not None:
        runs_all = runs_all[: int(total_max_runs)]

    runs = runs_all[
        int(shard_id) :: int(n_shards)
    ]

    if start_index:
        runs = runs[int(start_index) :]

    if max_runs is not None:
        runs = runs[: int(max_runs)]

    # ------------------------------------------------------------------
    # Output path resolver
    # ------------------------------------------------------------------
    def path_resolver(queue_path):
        return resolve_measurement_path(
            queue_path,
            out_dir,
            use_queue_output_paths=use_queue_output_paths,
            queue_output_token=queue_output_token,
            output_token=output_token,
        )

    # ------------------------------------------------------------------
    # Save exact queue assigned to this task
    # ------------------------------------------------------------------
    queue_audit_path = save_runs_csv(
        runs,
        out_dir,
        shard_id=int(shard_id),
        n_shards=int(n_shards),
        start_index=int(start_index),
        max_runs=max_runs,
        path_resolver=path_resolver,
    )

    log_progress(
        log_file,
        "SETUP: queue ready "
        f"before_cap={n_before_cap} "
        f"total_considered={len(runs_all)} "
        f"shard_runs={len(runs)} "
        f"experiments={experiments} "
        f"letters={letters} "
        f"audit_csv={queue_audit_path}",
        t_start=t_setup_start,
    )

    log_progress(
        log_file,
        "SETUP: CPU threading "
        f"total_cpus={_TOTAL_CPUS} "
        f"tomo_workers={tomo_workers} "
        f"threads_per_worker="
        f"{os.environ.get('OMP_NUM_THREADS')}",
        t_start=t_setup_start,
    )

    # ==================================================================
    # MASK-DEPENDENT SPHERICAL-TRANSFORM CACHE
    # ==================================================================
    # HealpixScatterTransform is mask-dependent because the mask is
    # supplied when the transform is constructed:
    #
    #     HealpixScatterTransform(..., mask=mask_ring, cut=cut, ...)
    #
    # Gower ST mocks can use rotated versions of the DES footprint.
    # Therefore one transform built from the first mock must NOT be
    # blindly applied to every later mock.
    #
    # Instead:
    #
    #   mask fingerprint
    #          |
    #          +--> transform
    #          +--> batched_st_fn
    #          +--> jax_device
    #          +--> spherical_config
    #
    # Each distinct mask is built only once per Slurm task.
    # ==================================================================
    transform_cache = {}

    expected_n_pairs = (
        len(tomo_bins)
        * (len(tomo_bins) + 1)
        // 2
    )

    completed = 0
    skipped = 0
    failed = 0

    # ==================================================================
    # Main mock loop
    # ==================================================================
    for local_idx, (
        path_maps,
        rot,
        delta_rot,
        noise_rel,
        queue_output,
    ) in enumerate(runs):

        run_count = (
            int(shard_id)
            + (
                int(start_index)
                + local_idx
            )
            * int(n_shards)
        )

        path_measurement = path_resolver(
            queue_output
        )

        log_progress(
            log_file,
            f"RUN {run_count}: starting "
            f"file={path_maps} "
            f"rot={rot} "
            f"delta={delta_rot} "
            f"noise_rel={noise_rel}",
        )

        maps_raw = None
        maps_dict = None
        maps_sm_dict = None
        cl = None
        mask = None
        temp_dir = None

        try:
            # ==========================================================
            # Restart safety
            # ==========================================================
            if os.path.exists(path_measurement):

                if validate_existing_outputs:
                    complete, reason = output_is_complete(
                        path_measurement,
                        expected_n_pairs,
                    )
                else:
                    complete = True
                    reason = "validation disabled"

                if complete and pooling_id is not None:
                    saved = np.load(path_measurement, allow_pickle=True).item()
                    source_mask = Path(path_maps) / "maps" / f"{ng_survey}_mask.npy"
                    current = _mask_fingerprint(np.load(source_mask, allow_pickle=False).astype(bool))
                    complete = (saved.get("patch_plan", {}).get("pooling_analysis_id") == pooling_id
                                and saved.get("patch_plan", {}).get("input_mask_fingerprint") == current
                                and saved.get("source_path_maps") == path_maps)
                    reason = "matched-pooling provenance differs"
                if complete:
                    skipped += 1

                    log_progress(
                        log_file,
                        f"RUN {run_count}: "
                        f"complete output exists, skipping "
                        f"path={path_measurement}",
                    )

                    continue

                if pooling_id is not None:
                    raise FileExistsError(f"Incompatible output ({reason}); use a fresh destination: {path_measurement}")
                log_progress(
                    log_file,
                    f"RUN {run_count}: "
                    f"existing output is incomplete "
                    f"({reason}); recomputing",
                )

            # ==========================================================
            # Per-mock temporary/output directories
            # ==========================================================
            Path(
                path_measurement
            ).parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            measurement_stem = Path(
                path_measurement
            ).stem

            run_tag = Path(
                path_measurement
            ).parent.name

            temp_dir = os.path.join(
                temp_folder,
                run_tag,
                measurement_stem,
            )

            os.makedirs(
                temp_dir,
                exist_ok=True,
            )

            # ==========================================================
            # Step 1: load raw mock
            # ==========================================================
            run_wall_start = (
                t_step
            ) = timeit.default_timer()

            if use_des_y6_mocks:
                maps_raw = load_maps_h5(
                    path_maps
                )

                sims_pars = maps_raw[
                    "sims_parameters"
                ]

                t_step = log_progress(
                    log_file,
                    f"RUN {run_count}: "
                    f"step1 load_maps_h5 done",
                    t_start=run_wall_start,
                    t_step=t_step,
                )

                # ==========================================================
                # Step 2 + 3:
                # preprocessing + C_ell
                # ==========================================================
                (
                    maps_dict,
                    maps_sm_dict,
                    mask,
                    cl,
                ) = pre_process_maps_parallel(
                    maps_raw,
                    int(nside),
                    int(cl_lmin),
                    int(cl_lmax),
                    tomo_bins,
                    [],
                    int(rot),
                    int(delta_rot),
                    temp_dir,
                    n_workers=int(tomo_workers),
                    return_cl=True,
                    ell_min=int(ell_min),
                    n_ell_bins=int(n_ell_bins),
                )

            else:
                # Already noisy, masked RING kappa maps: no shear preprocessing
                # or repeated rotations, ell cuts, or mean subtraction.
                maps_ring, maps_dict, mask, sims_pars = load_ng_kappa_maps(
                    path_maps, ng_survey, tomo_bins, nside,
                )
                cl = calculate_ng_cl(
                    maps_ring, mask, cl_lmax, ell_min, n_ell_bins,
                )
                del maps_ring
                t_step = log_progress(
                    log_file, f"RUN {run_count}: direct NG kappa load + Cl done",
                    t_start=run_wall_start, t_step=t_step,
                )

            # ----------------------------------------------------------
            # Validate C_ell
            # ----------------------------------------------------------
            cl_arr = np.asarray(
                cl[0]
            )

            if (
                not np.all(
                    np.isfinite(cl_arr)
                )
                or not np.any(cl_arr)
            ):
                raise RuntimeError(
                    "C_ell data vector is "
                    "non-finite or identically zero"
                )

            t_step = log_progress(
                log_file,
                f"RUN {run_count}: "
                f"step2 preprocess + "
                f"step3 Cl done",
                t_start=run_wall_start,
                t_step=t_step,
            )

            # ==========================================================
            # Step 4a:
            # identify current survey mask
            # ==========================================================
            mask_ring = np.asarray(
                mask,
                dtype=bool,
            )

            mask_fingerprint = (
                _mask_fingerprint(
                    mask_ring
                )
            )

            # ==========================================================
            # Step 4b:
            # get/build transform for THIS MASK
            # ==========================================================
            #
            # This replaces:
            #
            #     if transform is None:
            #         ...
            #     elif verify_mask_consistency ...
            #         raise RuntimeError(...)
            #
            # Different rotated Gower footprints are therefore allowed,
            # while each exact mask still gets the correct somapy
            # HealpixScatterTransform.
            # ==========================================================
            if mask_fingerprint not in transform_cache:

                t_build_start = (
                    timeit.default_timer()
                )

                (
                    transform,
                    batched_st_fn,
                    jax_device,
                    spherical_config,
                ) = build_scatter_transform(
                    mask_ring,
                    harmonic_lmax=harmonic_lmax,
                    N=N,
                    J_min=J_min,
                    cut=cut,
                    lmax_trunc=lmax_trunc,
                    niter=niter,
                    backend=backend,
                    jax_platform=jax_platform,
                    jax_device_index=jax_device_index,
                    jax_enable_x64=jax_enable_x64,
                    jax_batch_size=jax_batch_size,
                )

                # Store all objects associated with this mask.
                transform_cache[
                    mask_fingerprint
                ] = (
                    transform,
                    batched_st_fn,
                    jax_device,
                    spherical_config,
                )

                t_build_end = (
                    timeit.default_timer()
                )

                log_progress(
                    log_file,
                    "SETUP: "
                    "new HealpixScatterTransform "
                    f"cached "
                    f"mask={mask_fingerprint} "
                    f"cache_size={len(transform_cache)} "
                    f"lmax={harmonic_lmax} "
                    f"N={N} "
                    f"J_min={J_min} "
                    f"cut={cut} "
                    f"lmax_trunc={lmax_trunc} "
                    f"niter={niter} "
                    f"backend={backend} "
                    f"device="
                    f"{spherical_config['device']}",
                    t_start=t_setup_start,
                    t_step=t_build_start,
                    t_end=t_build_end,
                )

            else:
                # ------------------------------------------------------
                # Reuse previously constructed transform for this exact
                # survey mask.
                # ------------------------------------------------------
                (
                    transform,
                    batched_st_fn,
                    jax_device,
                    spherical_config,
                ) = transform_cache[
                    mask_fingerprint
                ]

                log_progress(
                    log_file,
                    f"RUN {run_count}: "
                    f"reusing cached spherical transform "
                    f"mask={mask_fingerprint} "
                    f"cache_size={len(transform_cache)}",
                )

            # ==========================================================
            # Step 4c:
            # spherical ST
            # ==========================================================
            pooling_pixels = patch_plan = None
            if pooling_id is not None:
                if getattr(transform, "modulus_refinement", 1) != matched_modulus_refinement:
                    raise RuntimeError("Spherical transform refinement differs from the matched analysis identity")
                if mask_fingerprint not in pooling_cache:
                    matched_mask, plan = flat.accepted_pooling_mask(mask_ring, flat_cfg)
                    plan.update(pooling_analysis_id=pooling_id,
                                quadrature="equal-area native HEALPix RING pixel centers")
                    pooling_cache[mask_fingerprint] = (np.flatnonzero(matched_mask), plan)
                pooling_pixels, patch_plan = pooling_cache[mask_fingerprint]
            t_spherical_start = (
                timeit.default_timer()
            )

            spherical = (
                calculate_full_tomo_st_timed(
                    maps_dict,
                    transform,
                    alm_lmax=harmonic_lmax,
                    tomo_bins=tomo_bins,
                    combine=crossbin_mode,

                    # IMPORTANT:
                    # current mock's mask is used here too.
                    mask=mask_ring,

                    input_ordering=input_ordering if use_des_y6_mocks else "RING",
                    zero_outside_mask=zero_outside_mask,

                    # These belong to the SAME mask-dependent
                    # transform retrieved above.
                    batched_st_fn=batched_st_fn,
                    jax_batch_size=int(
                        jax_batch_size
                    ),
                    jax_device=jax_device,
                    pooling_pixels=pooling_pixels,
                    verbose=bool(
                        verbose_st
                    ),
                )
            )

            t_spherical_end = (
                timeit.default_timer()
            )

            # ----------------------------------------------------------
            # Validate ST
            # ----------------------------------------------------------
            st_out = np.asarray(
                spherical["st"]
            )

            if (
                not np.all(
                    np.isfinite(st_out)
                )
                or not np.any(st_out)
            ):
                raise RuntimeError(
                    "Spherical-ST data vector is "
                    "non-finite or identically zero"
                )

            log_progress(
                log_file,
                f"RUN {run_count}: "
                f"step4 spherical scattering done",
                t_start=run_wall_start,
                t_step=t_spherical_start,
                t_end=t_spherical_end,
            )

            # ==========================================================
            # Timing information
            # ==========================================================
            timing = spherical[
                "timing"
            ]

            log_progress(
                log_file,
                "SPHERICAL_ST_TIMING: "
                f"run={run_count} "
                f"load_four_maps="
                f"{timing['load_four_maps_s']:.3f}s "
                f"map2alm_4="
                f"{timing['map2alm_4_tomo_s']:.3f}s "
                f"build_pair_alms="
                f"{timing['build_pair_alms_s']:.3f}s "
                f"st_{expected_n_pairs}_pairs="
                f"{timing['st_all_pairs_s']:.3f}s "
                f"compute_total="
                f"{timing['compute_total_s']:.3f}s "
                f"including_disk_load="
                f"{timing['with_disk_load_s']:.3f}s",
            )

            # ==========================================================
            # Step 5:
            # save output
            # ==========================================================
            out_dict = {
                "cl": cl,

                "st": st_out,
                "spherical_st": st_out,

                "S1": spherical["S1"],
                "S2": spherical["S2"],
                "S3": spherical["S3"],
                "S4": spherical["S4"],

                "P00": spherical["P00"],
                "C01": spherical["C01"],
                "C11": spherical["C11"],

                "mean": spherical["mean"],
                "var": spherical["var"],

                "pair_index": spherical[
                    "pair_index"
                ],

                "sims_pars": sims_pars,

                "stat_type":
                    "somapy_harmonic_scattering",

                "spherical_config": {
                    **spherical_config,

                    "nside": int(nside),
                    "tomo_bins": list(
                        tomo_bins
                    ),

                    "crossbin_mode":
                        crossbin_mode,

                    "input_ordering":
                        input_ordering if use_des_y6_mocks else "RING",

                    "zero_outside_mask":
                        bool(
                            zero_outside_mask
                        ),

                    # Save exact mask ID used for this transform.
                    "mask_fingerprint":
                        mask_fingerprint,
                },

                "timing": timing,

                "source_path_maps":
                    path_maps,

                "source_queue_output":
                    queue_output,

                "rot": int(rot),
                "delta_rot":
                    int(delta_rot),
                "noise_rel":
                    int(noise_rel),
            }

            t_save_start = (
                timeit.default_timer()
            )

            if patch_plan is not None:
                out_dict["patch_plan"] = patch_plan
            atomic_save_npy(
                path_measurement,
                out_dict,
            )

            t_save_end = (
                timeit.default_timer()
            )

            completed += 1

            log_progress(
                log_file,
                f"RUN {run_count}: "
                f"step5 saved "
                f"path={path_measurement}",
                t_start=run_wall_start,
                t_step=t_save_start,
                t_end=t_save_end,
            )

        # ==============================================================
        # Failure handling
        # ==============================================================
        except Exception as error:

            failed += 1

            log_progress(
                log_file,
                f"RUN {run_count}: FAILED "
                f"file={path_maps} "
                f"error={error}",
            )

            traceback.print_exc()

        # ==============================================================
        # Per-mock cleanup
        # ==============================================================
        finally:

            maps_raw = None
            maps_dict = None
            maps_sm_dict = None
            cl = None
            mask = None

            gc.collect()

            if (
                cleanup_temp
                and temp_dir is not None
            ):

                try:
                    remove_mock_temp_dir(
                        temp_dir,
                        temp_folder,
                    )

                    log_progress(
                        log_file,
                        f"RUN {run_count}: "
                        f"removed temp_dir="
                        f"{temp_dir}",
                    )

                except FileNotFoundError:
                    pass

                except Exception as cleanup_error:

                    # Science output, if already written, is still valid.
                    log_progress(
                        log_file,
                        f"RUN {run_count}: "
                        f"WARNING failed to remove "
                        f"temp_dir={temp_dir} "
                        f"error={cleanup_error}",
                    )

    # ==================================================================
    # Final summary
    # ==================================================================
    t_job_end = (
        timeit.default_timer()
    )

    log_progress(
        log_file,
        f"ALL DONE "
        f"completed={completed} "
        f"skipped={skipped} "
        f"failed={failed} "
        f"unique_masks={len(transform_cache)}",
        t_start=t_job_start,
        t_end=t_job_end,
    )

    if failed:
        raise RuntimeError(
            f"{failed} run(s) failed; "
            f"inspect {log_file}"
        )


_DEFAULT_RUN_CONFIG = {
    "out_dir": None,
    "use_des_y6_mocks": True,
    "ng_survey": "des_decade",
    "master_queue_csv": "/pscratch/sd/m/mzhao2/graph_st_full_production/master_production_run_queue.csv",
    "shard_id": None,
    "n_shards": None,
    "total_max_runs": None,
    "max_runs": None,
    "start_index": 0,
    "temp_folder": "/pscratch/sd/m/mzhao2/_spherical_st_temp",
    "tomo_workers": 4,
    "nside": 1024,
    "tomo_bins": [0, 1, 2, 3],
    "cl_lmin": 50,
    "cl_lmax": 2000,
    "ell_min": 30,
    "n_ell_bins": 25,
    # None means 3*nside - 1 (3071 at nside=1024).
    "harmonic_lmax": None,
    "N": 3,
    "J_min": 7,
    "cut": True,
    "lmax_trunc": True,
    "niter": 3,
    "backend": "jax",
    "jax_platform": "auto",
    "jax_device_index": 0,
    "jax_enable_x64": False,
    "jax_batch_size": 2,
    "crossbin_mode": "mean",
    "input_ordering": "RING",
    "zero_outside_mask": True,
    "verify_mask_consistency": True,
    "matched_flat_config": None,
    "validate_existing_outputs": True,
    # False relocates output below out_dir and changes cl+graphst -> cl+sphst.
    "use_queue_output_paths": False,
    "queue_output_token": "cl+graphst",
    "output_token": "cl+sphst",
    "verbose_st": False,
    # Remove each mock-specific preprocessing directory in a finally block,
    # both after successful runs and after failed attempts. Set false only when
    # retaining intermediates for debugging.
    "cleanup_temp": True,
}


def load_run_config(config_path):
    """Load a strict YAML config layered over ``_DEFAULT_RUN_CONFIG``."""
    config_path = Path(config_path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path) as stream:
        user_config = yaml.safe_load(stream) or {}
    if not isinstance(user_config, dict):
        raise ValueError(f"Top level of {config_path} must be a YAML mapping")
    unknown = set(user_config) - set(_DEFAULT_RUN_CONFIG)
    if unknown:
        raise ValueError(f"Unknown key(s) in {config_path}: {sorted(unknown)}")

    config = dict(_DEFAULT_RUN_CONFIG)
    config.update(user_config)
    if config["matched_flat_config"] is not None:
        config["matched_flat_config"] = str((config_path.parent / config["matched_flat_config"]).resolve())
    if not isinstance(config["use_des_y6_mocks"], bool):
        raise TypeError("use_des_y6_mocks must be true or false")
    if not config["ng_survey"]:
        raise ValueError("ng_survey must be a non-empty survey name")
    if config["out_dir"] is None:
        raise ValueError(f"'out_dir' is required in {config_path}")
    if not config["master_queue_csv"]:
        raise ValueError("'master_queue_csv' must be set")
    config["backend"] = str(config["backend"]).lower()
    if config["backend"] not in {"jax", "numpy"}:
        raise ValueError("backend must be 'jax' or 'numpy'")
    config["jax_platform"] = str(config["jax_platform"]).lower()
    if config["jax_platform"] not in {"auto", "cpu", "gpu"}:
        raise ValueError("jax_platform must be 'auto', 'cpu', or 'gpu'")
    config["input_ordering"] = str(config["input_ordering"]).upper()
    if config["input_ordering"] not in {"RING", "R", "NESTED", "NEST"}:
        raise ValueError("input_ordering must be RING/R or NESTED/NEST")
    if config["crossbin_mode"] not in {"mean", "sum"}:
        raise ValueError("crossbin_mode must be 'mean' or 'sum'")
    return config


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compute C_ell + somapy spherical-scattering statistics for DES mocks"
    )
    parser.add_argument("--config", default=str(Path(__file__).resolve().parent / "config" / "config_ducc.yml"), help="YAML run configuration")
    args = parser.parse_args()
    cfg = load_run_config(args.config)
    default_shard_id, default_n_shards = infer_slurm_shard()
    cfg["shard_id"] = default_shard_id if cfg["shard_id"] is None else int(cfg["shard_id"])
    cfg["n_shards"] = default_n_shards if cfg["n_shards"] is None else int(cfg["n_shards"])
    main(**cfg)
