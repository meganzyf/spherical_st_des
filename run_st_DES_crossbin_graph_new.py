# NEW VERSION WITH CPU & GPU
# This file calculates cross bin Cl & ST
 
# -----------------------------------
# imports
# -----------------------------------
import os
_DEFAULT_TOMO_WORKERS = int(os.environ.get("TOMO_WORKERS", "4"))
_TOTAL_CPUS = int(os.environ.get(
    "SLURM_CPUS_PER_TASK",
    os.environ.get("SLURM_CPUS_ON_NODE", os.environ.get("OMP_NUM_THREADS", "16")),
))
_THREADS_PER_WORKER = max(1, _TOTAL_CPUS // max(1, _DEFAULT_TOMO_WORKERS))
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = str(_THREADS_PER_WORKER)
 
import unittest.mock
import sys
sys.modules["mpi4py"] = unittest.mock.MagicMock()
sys.modules["mpi4py.MPI"] = unittest.mock.MagicMock()
import gc
import json
import numpy as np
import re
import timeit
from pathlib import Path
from run_measurements_DES_DECADE import pre_process_maps_parallel, load_maps_h5
sys.path.append(os.path.abspath("../"))
from calc_cl import calc_cl_one_map
from dataclasses import asdict
from calc_st_graph import (
    GraphScatConfig,
    make_fixed_graph_filter_bank,
    prepare_graph_bank_backend,
    load_healpix_one_map,
    preprocess_input_map,
    compute_summaries_graph_scat,
    reset_chebyshev_profile,
    get_chebyshev_profile,
    set_chebyshev_profile,
    format_chebyshev_profile,
    resolve_cheb_order,
    CUPY_AVAILABLE,
    _get_xp,
    _to_cpu,
    _to_backend,
)
import csv
import yaml
import healpy as hp
from scipy import sparse
from concurrent.futures import ThreadPoolExecutor
 
def log_progress(log_file, message, t_start=None, t_step=None, t_end=None):
    """Write one timing/logging line using wall-clock timestamps.

    ``step_time`` measures the individual operation from ``t_step`` to the
    event being logged. ``wall_time`` measures the enclosing operation from
    ``t_start`` to the same event. ``t_end`` can be supplied explicitly so
    synchronization/metadata work can be kept outside the measured interval.

    The returned timestamp is taken AFTER logging completes, so assigning it
    to the next ``t_step`` does not charge logging I/O to the following step.
    """
    now = timeit.default_timer() if t_end is None else float(t_end)
    parts = [message]
    if t_step is not None:
        parts.append("  step_time={:.2f}s".format(now - t_step))
    if t_start is not None:
        parts.append("  wall_time={:.2f}s".format(now - t_start))
    line = " | ".join(parts) + "\n"
    with open(log_file, "a") as f:
        f.write(line)
    print(line, end="")
    return timeit.default_timer()

def save_runs_csv(
    runs,
    out_dir,
    *,
    shard_id=None,
    n_shards=None,
    start_index=0,
    max_runs=None,
    filename=None,
):
    """
    Save the final run list assigned to this job/shard.
 
    Each row of `runs` is expected to be:
        [path_maps, rot, delta_rot, path_measurement]
    """
    os.makedirs(out_dir, exist_ok=True)
 
    if filename is None:
        if shard_id is None or n_shards is None:
            filename = "run_queue.csv"
        else:
            filename = "run_queue_shard_{0:04d}_of_{1:04d}.csv".format(
                shard_id, n_shards
            )
 
    out_path = os.path.join(out_dir, filename)
    tmp_path = out_path + ".tmp.{}".format(os.getpid())
 
    fieldnames = [
        "local_index",
        "global_index",
        "path_maps",
        "rot",
        "delta_rot",
        "path_measurement",
        "shard_id",
        "n_shards",
        "start_index",
        "max_runs",
    ]
 
    with open(tmp_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
 
        for local_index, run in enumerate(runs):
            path_maps, rot, delta_rot, path_measurement = run
 
            if shard_id is not None and n_shards is not None:
                global_index = shard_id + (start_index + local_index) * n_shards
            else:
                global_index = local_index
 
            writer.writerow({
                "local_index": local_index,
                "global_index": global_index,
                "path_maps": path_maps,
                "rot": rot,
                "delta_rot": delta_rot,
                "path_measurement": path_measurement,
                "shard_id": "" if shard_id is None else shard_id,
                "n_shards": "" if n_shards is None else n_shards,
                "start_index": start_index,
                "max_runs": "" if max_runs is None else max_runs,
            })
 
    # Atomic replace: avoids leaving a half-written CSV if the job dies.
    os.replace(tmp_path, out_path)
    return out_path
 
 
 
def build_graph_scat_config(
    nside,
    *,
    nest=True,
    lap_type="normalized",
    indexes=None,
    use_4=False,
    std=None,
    full=False,
    dtype="float32",
    J_min=0,
    J_max=5,
    cheb_order=30,
    cache_dir=None,
    gauss_base=2.0,
    gauss_width_ratio=0.60,
    gauss_xi0=0.85,
    lmax_safety=1.02,
    cheb_scale=1.0,
    cheb_n_quad=None,
    include_lowpass=True,
    crossbin_mode="mean",
    input_ordering="RING",
    fill_value=0.0,
    compute_s1=True,
    compute_s2=True,
    compute_second_order=True,
    second_order_rule="j2>=j1",
    compute_s3=True,
    compute_s4=True,
    s3_rule=None,
    s4_pair_rule=None,
    delta_j=None,
    cov_subtract_mean=False,
    batch_crossbin_pairs=False,
    backend="cpu",
    gpu_device=0,
    shared_recurrence=True,
    gpu_batch_crossbin_pairs=False,
    gpu_keep_intermediates=True,
):
    """
    Build GraphScatConfig once and reuse for all DES mocks.
 
    The graph-scattering replacement works directly on HEALPix E-mode maps
    using the fixed explicit HEALPix weight-matrix graph, so there is no
    equiangular projection, s2scat encoder, JAX pmap, or Wigner precomputation.
 
    cheb_order : int, list[int], or str, default 30
        Chebyshev truncation order(s). Either a plain int (or int-parseable
        string), or a path to a .npy file with one order per wavelet scale,
        resolved via `resolve_cheb_order`.
 
    gauss_base, gauss_width_ratio, gauss_xi0 : fixed Gaussian-in-lambda
        wavelet bank parameters; see
        `calc_st_cnn.make_gaussian_lambda_filter_functions`.
 
    lmax_safety : float, default 1.02
        Safety margin multiplying the Lanczos-estimated max eigenvalue
        (`eval_max` from `sparse_linalg.eigsh` in
        `calc_st_cnn.build_rescaled_laplacian_with_lmax`) to get the graph
        spectral radius `bank_lmax` used to place the Gaussian wavelet bands.
 
    dtype : str, default "float32"
        Name of a numpy dtype (e.g. "float32", "float64"), converted via
        `np.dtype(dtype).type` before being passed to GraphScatConfig.
 
    batch_crossbin_pairs : bool, default False
        True stacks all crossbin pairs into one (n_pairs, n_pix) call per
        filter. Measured on the real nside=1024 graph (~12.6M nodes), this
        cost ~0.884s/matvec for 10 columns vs ~0.070s/matvec for a single
        column (12.6x -- worse than the 10x you'd get from batching giving
        zero benefit), so the per-pair loop (False) is ~21% faster overall
        and is now the default. Left settable in case this changes on a
        different graph size / scipy version / machine.

    backend : {"cpu", "gpu"}, default "cpu"
        "cpu" is the reference path (NumPy + SciPy CSR) and stays the
        regression baseline. "gpu" runs the same functions on CuPy +
        cupyx.scipy.sparse CSR; it requires a usable CuPy and that `main()`
        has passed the bank through `prepare_graph_bank_backend` once before
        the mock loop.

    gpu_device : int, default 0
        CUDA device ordinal used for the bank mirrors and every per-mock
        transfer.

    shared_recurrence : bool, default True
        Evaluate all filters acting on the same input map from a single
        Chebyshev basis sweep {T_k(L) x}. Same recurrence and same per-filter
        accumulation order, so on CPU it is bit-for-bit identical to
        `shared_recurrence=False` -- which is retained as the exact regression
        path. With cheb_order=[6,10,16,25,38,55,45] this takes first order
        from 195 to 55. With the default inclusive S4 rule j_out >= j_in,
        S4 changes from 694 to 330 sparse matvecs per field, so the total is
        889 -> 385 per field (~8890 -> ~3850 per mock).

    gpu_batch_crossbin_pairs : bool, default False
        GPU counterpart of `batch_crossbin_pairs`, kept separate on purpose:
        the CPU benchmark (batching loses) says nothing about cuSPARSE, so
        this needs its own 1/2/4/10-RHS benchmark before a default is picked.

    gpu_keep_intermediates : bool, default True
        Keep intermediate device maps resident rather than returning blocks to
        the CuPy pool between groups. At nside=1024 a float32 map is ~48 MiB;
        the inclusive default produces 21 cascade maps (~1.0 GiB), which fits
        comfortably on an A100.
    """
    cfg = GraphScatConfig(
        nside=nside,
        nest=nest,
        lap_type=lap_type,
        indexes=indexes,
        use_4=use_4,
        std=std,
        full=full,
        dtype=np.dtype(dtype).type if isinstance(dtype, str) else dtype,
        cheb_order=resolve_cheb_order(cheb_order),
        J_min=J_min,
        J_max=J_max,
        gauss_base=gauss_base,
        gauss_width_ratio=gauss_width_ratio,
        gauss_xi0=gauss_xi0,
        lmax_safety=lmax_safety,
        cheb_scale=cheb_scale,
        cheb_n_quad=cheb_n_quad,
        include_lowpass=include_lowpass,
        input_ordering=input_ordering,
        fill_value=fill_value,
        compute_s1=compute_s1,
        compute_s2=compute_s2,
        compute_second_order=compute_second_order,
        second_order_rule=second_order_rule,
        compute_s3=compute_s3,
        compute_s4=compute_s4,
        s3_rule=s3_rule,
        s4_pair_rule=s4_pair_rule,
        delta_j=delta_j,
        cov_subtract_mean=cov_subtract_mean,
        batch_crossbin_pairs=batch_crossbin_pairs,
        backend=backend,
        gpu_device=gpu_device,
        shared_recurrence=shared_recurrence,
        gpu_batch_crossbin_pairs=gpu_batch_crossbin_pairs,
        gpu_keep_intermediates=gpu_keep_intermediates,
    )
    # crossbin_mode / include_*_pairs are NOT GraphScatConfig fields (they drive
    # the cross-bin pairing below, not the single-map scattering). Carry them on
    # the returned object so downstream code can read them without a TypeError.
    cfg.crossbin_mode = crossbin_mode
    cfg.include_auto_pairs = True
    cfg.include_cross_pairs = True
    return cfg
 
 
def _combine_crossbin_field(kappa_i, kappa_j, mode):
    """Build the joint field for a tomographic pair (i, j).
 
    Auto pairs (i == j, identical arrays) reduce to kappa_i for every mode.
    Follows Cheng et al. 2404.16085 sec 2.4: cross fields are formed on the
    combined maps with no galaxy-density weighting and no auto-term subtraction.

    Backend-neutral by construction: addition, subtraction, multiplication and
    scalar multiplication all work unchanged on NumPy and CuPy arrays, so the
    cross fields are built wherever the inputs already live and no device
    array is ever pulled back to host here.
    """
    if mode == "mean":
        return 0.5 * (kappa_i + kappa_j)
    if mode == "sum":
        return kappa_i + kappa_j
    if mode == "product":
        return kappa_i * kappa_j
    if mode == "difference":
        return kappa_i - kappa_j
    raise ValueError("Unknown crossbin_mode {!r} (use mean/sum/product/difference)".format(mode))
 
 
def calculate_crossbin_graph_scat_one_map(
    kappa_hp,
    *,
    config,
    bank,
    tomo_bins=None,
    preprocess=False,
    diag_pair=None,
    mask=None
):
    """Fixed graph-scattering summaries for all tomographic auto/cross pairs of one realization.
 
    Parameters
    ----------
    kappa_hp : ndarray, shape (n_tomo, n_pix)
        Per-bin HEALPix maps in the graph ordering (usually NESTED). When
        `preprocess=False` (the driver's default) they are assumed already
        preprocessed by `pre_process_maps_parallel`.
    config : GraphScatConfig
        Carries `crossbin_mode` / `include_auto_pairs` / `include_cross_pairs`
        (attached in `build_graph_scat_config`).
    bank : FixedGraphScatBank
        From `make_fixed_graph_filter_bank`.
    tomo_bins : sequence, optional
        Bin labels for `pair_index`; defaults to range(n_tomo).
    diag_pair : tuple[int, int], optional
        If given, additionally return a diagnostics block (filtered maps, covs,
        input field, and a small bank summary) for that ONE labelled pair, for
        use by diagnostics.py. Kept for a single pair only to bound file size.
 
    Returns
    -------
    graph_st_out : ndarray, shape (n_pairs, n_graph_st_features)
    pair_index : list[tuple]
    diag : dict or None
        Present (non-None) only when `diag_pair` matches one of the pairs.
    """
    # ------------------------------------------------------------------
    # CPU/GPU boundary. This function owns BOTH transfers:
    #     host   -> device : the (n_tomo, n_pix) kappa stack + the mask, ONCE
    #     device -> host   : the finished graph-ST vector, ONCE
    # Everything in between stays on the device. The sparse Laplacian is never
    # transferred here -- that happened once in main() through
    # prepare_graph_bank_backend, and doing it per mock would cost far more
    # than the filtering it is meant to accelerate.
    # ------------------------------------------------------------------
    backend = str(getattr(config, "backend", "cpu")).lower()
    on_gpu = backend == "gpu"
    dtype = getattr(config, "dtype", np.float32)
    xp = _get_xp(backend)

    kappa_hp = np.asarray(kappa_hp)
    if kappa_hp.ndim == 1:
        kappa_hp = kappa_hp[None, :]
    n_tomo = kappa_hp.shape[0]

    if tomo_bins is None:
        tomo_bins = list(range(n_tomo))
    tomo_bins = list(tomo_bins)

    # The main-pass profile includes the per-mock host->device transfers, the
    # graph-ST computation, and the final device->host summary transfer.
    # Reset BEFORE any transfer so H2D/D2H accounting is not erased.
    reset_chebyshev_profile()

    if on_gpu:
        # Validate mask_nest on the host once (shape + non-empty) so no inner
        # GPU function has to synchronize to check it, then move it across.
        # It is the caller's job to have reordered it to NESTED to match the
        # maps: a RING mask against NESTED maps silently selects ~f_sky worth
        # of effectively random pixels instead of the survey footprint.
        if mask is not None:
            mask = np.asarray(mask).astype(bool)
            if mask.shape != (kappa_hp.shape[-1],):
                raise ValueError(
                    "mask must have shape ({},), got {}".format(
                        kappa_hp.shape[-1], mask.shape
                    )
                )
            if not np.any(mask):
                raise ValueError("mask contains no valid pixels.")
            mask = _to_backend(mask, "gpu")
        kappa_hp = _to_backend(kappa_hp, "gpu", dtype=dtype)

    crossbin_mode = getattr(config, "crossbin_mode", "mean")
    include_auto = bool(getattr(config, "include_auto_pairs", True))
    include_cross = bool(getattr(config, "include_cross_pairs", True))

    # Optionally preprocess each bin map (driver passes preprocess=False).
    # preprocess_input_map is CPU-only by design, so this is only reachable on
    # the CPU path; on GPU the maps arrive already preprocessed.
    if preprocess and on_gpu:
        raise ValueError(
            "preprocess=True is not supported with backend='gpu'; preprocess on "
            "the host (load_healpix_one_map(..., preprocess=True)) before transfer."
        )
    maps = [
        preprocess_input_map(kappa_hp[i], config) if preprocess else kappa_hp[i]
        for i in range(n_tomo)
    ]

    # Upper-triangular pair order (i <= j): autos first within each row.
    index_pairs = [
        (i, j)
        for i in range(n_tomo)
        for j in range(i, n_tomo)
        if (i == j and include_auto) or (i < j and include_cross)
    ]

    diag_pair = tuple(diag_pair) if diag_pair is not None else None

    # Build one combined field per pair. If batching is enabled below, these
    # fields are stacked into one (n_pairs, n_pix) array; otherwise they remain
    # separate so we avoid allocating an unused ~480 MiB batch at nside=1024.
    # The fields are built wherever the maps already live (host or device);
    # _combine_crossbin_field is backend-neutral.
    fields = []
    pair_index = []
    for i, j in index_pairs:
        field = maps[i] if i == j else _combine_crossbin_field(maps[i], maps[j], crossbin_mode)
        fields.append(field if on_gpu else np.asarray(field))
        pair_index.append((tomo_bins[i], tomo_bins[j]))

    # A/B toggle. On CPU, profiling on the real ~12.6M-node graph shows the
    # batched multi-column matmul costing ~12.9x a single column (worse than
    # the naive 10x you would get from batching providing zero benefit), even
    # with a contiguous RHS, so `batch_crossbin_pairs=False` is the CPU
    # default. That result says nothing about cuSPARSE SpMM, which has a very
    # different memory-bandwidth story, so the GPU path reads its OWN flag
    # `gpu_batch_crossbin_pairs` (default False until 1/2/4/10-RHS widths have
    # been benchmarked) rather than silently inheriting the CPU verdict.
    if on_gpu:
        batch_pairs = bool(getattr(config, "gpu_batch_crossbin_pairs", False))
    else:
        batch_pairs = bool(getattr(config, "batch_crossbin_pairs", False))

    if batch_pairs:
        # Only allocate the potentially large (n_pairs, n_pix) batch when it
        # will actually be used. With 10 nside=1024 float32 fields this avoids
        # an unnecessary ~480 MiB allocation when batching is disabled.
        field_batch = xp.stack(fields, axis=0)
        graph_st_out = compute_summaries_graph_scat(
            field_batch, bank, config=config, mask=mask
        )  # (n_pairs, n_graph_st_features)
    else:
        graph_st_out = xp.stack(
            [compute_summaries_graph_scat(f, bank, config=config, mask=mask) for f in fields],
            axis=0,
        )

    # Diagnostics for one labelled pair, if requested, are computed separately
    # (keep_covs=True also retains the filtered maps). This REPEATS the full
    # filter chain (all J_min..J_max wavelets + second-order pairs) for just
    # that one pair, as an unbatched single-column call -- at nside=1024 this
    # is not negligible (it can cost nearly as much wall-time as the entire
    # 10-pair pass above, since sparse-matvec cost here is dominated by
    # streaming the ~100M-nonzero Laplacian rather than by RHS width).
    # Only runs when GRAPH_ST_DIAG_PAIR is set (off by default in production);
    # leave it unset for production/timing runs. Every diagnostic array is
    # explicitly pulled to host here -- this is the one place where extra
    # device -> host traffic is intentional.
    diag = None
    pre_diag_main_profile = get_chebyshev_profile()
    if diag_pair is not None and diag_pair in pair_index:
        pair_pos = pair_index.index(diag_pair)
        reset_chebyshev_profile()
        summ, covs = compute_summaries_graph_scat(
            fields[pair_pos], bank, config=config, mask=mask, keep_covs=True
        )
        diag_pass_profile = get_chebyshev_profile()
        diag = {
            "pair": diag_pair,
            "input_map": np.asarray(_to_cpu(fields[pair_pos]), dtype=np.float32),
            "wavelet_maps": {int(k): np.asarray(_to_cpu(v), dtype=np.float32)
                             for k, v in covs.get("wavelet_maps", {}).items()},
            "lowpass_map": (None if covs.get("lowpass_map") is None
                            else np.asarray(_to_cpu(covs["lowpass_map"]), dtype=np.float32)),
            "covs": {k: _to_cpu(covs[k]) for k in
                     ("S0", "S1", "S2", "S3", "S4", "scale_keys",
                      "s3_pairs", "s4_cascade_pairs", "s4_triplets")
                     if k in covs},
            "bank": {
                "lmax": float(bank.lmax),
                "wavelet_coeffs": {int(k): np.asarray(v) for k, v in bank.wavelet_coeffs.items()},
                "lowpass_coeffs": (None if bank.lowpass_coeffs is None
                                   else np.asarray(bank.lowpass_coeffs)),
            },
            "chebyshev_profile": diag_pass_profile,
        }
        # Do not restore the main-pass profile here. The final summary D2H
        # transfer still has to be timed; the complete main-pass snapshot is
        # taken after that transfer below.

    # If diagnostics reset the global profiler, restore the pre-diagnostic
    # main-pass counters now so the final summary D2H time is added to the
    # correct profile rather than to the diagnostic profile.
    if diag is not None:
        set_chebyshev_profile(pre_diag_main_profile)

    # Single device -> host transfer of the finished summary. Everything the
    # rest of the driver and the saved .npy files see is NumPy, exactly as
    # before, so nothing downstream needs to know a GPU was involved.
    graph_st_out = np.asarray(_to_cpu(graph_st_out))

    # Snapshot only after the final D2H transfer so the main-pass profile
    # includes both transfer directions as well as graph filtering. The global
    # profiler now already contains this complete main-pass profile.
    main_pass_profile = get_chebyshev_profile()

    return graph_st_out, pair_index, diag
 
def infer_slurm_shard(default_id=0, default_n=1):
    """
    Return a zero-based shard id and number of shards from Slurm array env vars.
    Works for both --array=0-N and --array=1-N because it subtracts TASK_MIN.
    """
    if "SLURM_ARRAY_TASK_ID" not in os.environ:
        return default_id, default_n
 
    task_id = int(os.environ["SLURM_ARRAY_TASK_ID"])
    task_min = int(os.environ.get("SLURM_ARRAY_TASK_MIN", "0"))
    task_count = int(os.environ.get("SLURM_ARRAY_TASK_COUNT", str(default_n)))
    return task_id - task_min, task_count

def build_run_queue(out_dir, tomo_bins):
    """
    Build the full production queue, excluding cosmologies listed
    in the held-out CSV.

    heldout CSV expected column:
        run_path

    Example run_path:
        /global/cfs/cdirs/m5099/DESY6_mocks/runsU/run134

    All realizations belonging to a held-out cosmology are excluded.
    """
    import pandas as pd
    experiments = ["DESY6"]
    #letters = ["U", "T", "W"]
    letters = ['V']

    heldout_csv = "/pscratch/sd/m/mzhao2/graph_st_out/held_out_cosmologies.csv"

    # ------------------------------------------------------------
    # 1. Read held-out cosmology directories
    # ------------------------------------------------------------
    df = pd.read_csv(heldout_csv)

    if "run_path" not in df.columns:
        raise ValueError(
            f"{heldout_csv} must contain a 'run_path' column."
        )

    # Path() normalizes things such as a trailing "/".
    heldout = {
        Path(x.strip())
        for x in df["run_path"].dropna().astype(str)
        if x.strip()
    }

    print(f"Held-out cosmologies = {len(heldout)}")

    # ------------------------------------------------------------
    # 2. Build full deterministic production queue
    # ------------------------------------------------------------
    runs = []

    tomo_tag = "tomo_" + "-".join(str(x) for x in tomo_bins)

    n_cosmologies_found = 0
    n_cosmologies_excluded = 0
    n_cosmologies_retained = 0
    n_missing_realizations = 0

    for letter in letters:

        base = Path(
            f"/global/cfs/cdirs/m5099/DESY6_mocks/runs{letter}"
        )

        # Do NOT require one particular realization such as 3_0_0.
        # Just collect every runXXX directory.
        have = sorted(
            p for p in base.glob("run*")
            if p.is_dir()
        )

        n_cosmologies_found += len(have)

        for path in have:

            path_resolved = path.resolve()

            # Entire cosmology is held out.
            if path_resolved in heldout:
                n_cosmologies_excluded += 1
                continue

            n_cosmologies_retained += 1

            # ----------------------------------------------------
            # All possible realizations for this cosmology
            # ----------------------------------------------------
            for rot in [0, 1, 2, 3]:
                for experiment in experiments:
                    for delta_rot in [0, 1]:
                        for noise_rel in [0, 1]:

                            path_maps = path / (
                                f"maps_Gower_baryonified_"
                                f"{rot}_{delta_rot}_{noise_rel}_{experiment}.h5"
                            )

                            # Some cosmologies may not contain every
                            # realization; simply skip missing files.
                            if not path_maps.is_file():
                                n_missing_realizations += 1
                                continue

                            run_family = path.parent.name   # e.g. runsU
                            run_name = path.name            # e.g. run134
                            run_id = f"{run_family}_{run_name}"

                            run_out_dir = os.path.join(
                                out_dir,
                                run_id,
                            )

                            path_measurement = os.path.join(
                                run_out_dir,
                                (
                                    f"cl+graphst_baryonified_"
                                    f"{rot}_{delta_rot}_{noise_rel}_{experiment}_"
                                    f"{tomo_tag}.npy"
                                ),
                            )

                            # Build FULL deterministic queue.
                            # Existing outputs are skipped later in main().
                            runs.append([
                                str(path_maps),
                                rot,
                                delta_rot,
                                noise_rel,
                                path_measurement,
                            ])

    # ------------------------------------------------------------
    # 3. Hard check: no held-out cosmology is present
    # ------------------------------------------------------------
    leaked = sorted({
        Path(path_maps).parent.resolve()
        for path_maps, _, _, _, _ in runs
        if Path(path_maps).parent.resolve() in heldout
    })

    if leaked:
        raise RuntimeError(
            "Held-out cosmologies leaked into production queue:\n"
            + "\n".join(str(x) for x in leaked)
        )

    # ------------------------------------------------------------
    # 4. Summary
    # ------------------------------------------------------------
    print(f"Cosmology directories found    = {n_cosmologies_found}")
    print(f"Held-out cosmologies excluded  = {n_cosmologies_excluded}")
    print(f"Cosmologies retained           = {n_cosmologies_retained}")
    print(f"Missing realization files      = {n_missing_realizations}")
    print(f"Realizations queued            = {len(runs)}")

    return runs, experiments, letters


def build_run_queue_ng(
    ng_out_dir,
    graph_out_dir,
    run_queue_csv,
    *,
    survey="des_decade",
    tomo_bins=(0, 1, 2, 3),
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


def load_ng_kappa_maps(realization_dir, survey, tomo_bins, graph_config):
    """Load one ``NG.py`` realization directly into the graph-ST format.

    NG maps are already masked, noisy, ell-cut, footprint-mean-subtracted,
    full-sky HEALPix arrays in RING ordering. This loader therefore performs
    no DES shear preprocessing: it only validates the files, applies the
    existing graph mask/fill handling, and converts RING to NESTED ordering.
    """
    realization_dir = Path(realization_dir)
    maps_dir = realization_dir / "maps"
    mask_path = maps_dir / f"{survey}_mask.npy"
    cosmology_path = realization_dir / "cosmology.json"

    if not mask_path.is_file():
        raise FileNotFoundError(f"NG survey mask not found: {mask_path}")
    if not cosmology_path.is_file():
        raise FileNotFoundError(f"NG cosmology file not found: {cosmology_path}")

    mask_ring = np.asarray(np.load(mask_path, allow_pickle=False), dtype=bool)
    expected_npix = hp.nside2npix(int(graph_config.nside))
    if mask_ring.shape != (expected_npix,):
        raise ValueError(
            f"NG mask {mask_path} has shape {mask_ring.shape}; expected "
            f"({expected_npix},) for nside={graph_config.nside}"
        )

    maps_ring = []
    for tomo in tomo_bins:
        map_path = maps_dir / f"{survey}_bin{int(tomo)}_kappa.npy"
        if not map_path.is_file():
            raise FileNotFoundError(f"NG kappa map not found: {map_path}")
        this_map = np.asarray(
            np.load(map_path, allow_pickle=False),
            dtype=graph_config.dtype,
        )
        if this_map.shape != (expected_npix,):
            raise ValueError(
                f"NG kappa map {map_path} has shape {this_map.shape}; "
                f"expected ({expected_npix},)"
            )
        maps_ring.append(this_map)

    maps_ring = np.stack(maps_ring, axis=0)
    kappa_hp = preprocess_input_map(
        maps_ring,
        config=graph_config,
        input_ordering="RING",
        to_nested=True,
        mask=mask_ring,
    )
    mask_nest = hp.reorder(mask_ring.astype(np.uint8), r2n=True).astype(bool)

    with cosmology_path.open() as stream:
        cosmology = json.load(stream)
    if not isinstance(cosmology, dict) or not cosmology:
        raise ValueError(f"Invalid cosmology dictionary in {cosmology_path}")

    return maps_ring, kappa_hp, mask_ring, mask_nest, cosmology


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

# USE THIS in actual production run (cheaper)
def load_master_run_queue(csv_path):
    """
    Load the fixed master production queue.

    Returns
    -------
    runs : list
        Each entry is
        [path_maps, rot, delta_rot, path_measurement]

    experiments : list[str]
    letters : list[str]
        e.g. ["U"]
    """

    runs = []
    experiments = set()
    letters = set()

    with open(csv_path, "r", newline="") as f:

        reader = csv.DictReader(f)

        required = {
            "path_maps",
            "rot",
            "delta_rot",
            "noise_rel",
            "path_measurement",
        }

        columns = set(reader.fieldnames or [])

        missing = required - columns

        if missing:
            raise ValueError(
                f"{csv_path} is missing required columns: "
                f"{sorted(missing)}"
            )

        for row in reader:

            path_maps = row["path_maps"]
            rot = int(row["rot"])
            delta_rot = int(row["delta_rot"])
            noise_rel = int(row['noise_rel'])
            path_measurement = row["path_measurement"]

            runs.append([
                path_maps,
                rot,
                delta_rot,
                noise_rel,
                path_measurement,
            ])

            if "experiment" in row and row["experiment"]:
                experiments.add(row["experiment"])

            if "run_family" in row and row["run_family"]:
                run_family = row["run_family"]

                # runsU -> U
                if run_family.startswith("runs"):
                    letters.add(run_family[4:])
                else:
                    letters.add(run_family)

    return (
        runs,
        sorted(experiments),
        sorted(letters),
    )

def flush_graph_st_batch(pending, graph_config, graph_bank, log_file, mask=None):
    """Run graph scattering for a group of preprocessed mocks and save outputs.

    Timing conventions
    ------------------
    * graph ``step_time`` measures only the end-to-end graph-ST call for that
      mock (including H2D + GPU compute + D2H on GPU);
    * save ``step_time`` measures only ``np.save``;
    * per-run ``wall_time`` is measured from map loading in ``main()`` through
      the event being logged;
    * the final batch ``wall_time`` measures the complete flush.

    If ``st_batch_size > 1``, queue wait is logged separately. It belongs to
    end-to-end run wall time but not to graph-ST compute time.
    """
    if len(pending) == 0:
        return

    batch_start = timeit.default_timer()
    run_ids = [str(item["run_count"]) for item in pending]
    log_progress(log_file, "GRAPH_ST_BATCH: starting runs=[{}]".format(",".join(run_ids)))

    _diag_env = os.environ.get("GRAPH_ST_DIAG_PAIR")
    diag_pair = None
    if _diag_env:
        _a, _b = _diag_env.split(",")
        diag_pair = (int(_a), int(_b))

    on_gpu = str(getattr(graph_config, "backend", "cpu")).lower() == "gpu"
    if on_gpu:
        import cupy as cp

    for item in pending:
        run_wall_start = item.get("run_wall_start")
        if run_wall_start is None:
            run_wall_start = timeit.default_timer()

        graph_ready_time = item.get("graph_ready_time")
        if graph_ready_time is not None:
            graph_begin = timeit.default_timer()
            log_progress(
                log_file,
                "RUN {}: graph-ST queue wait".format(item["run_count"]),
                t_step=graph_ready_time,
                t_end=graph_begin,
            )

        reset_chebyshev_profile()

        # CUDA is asynchronous. Synchronize before and after so graph step_time
        # is a true end-to-end wall time for this call.
        if on_gpu:
            cp.cuda.get_current_stream().synchronize()
        t_graph_start = timeit.default_timer()

        graph_st_out, pair_index, diag = calculate_crossbin_graph_scat_one_map(
            item["kappa_hp"],
            config=graph_config,
            bank=graph_bank,
            tomo_bins=item.get("tomo_bins"),
            preprocess=False,
            diag_pair=diag_pair,
            mask=item.get("mask_nest", mask),
        )
        # ------------------------------------------------------------
        # Sanity-check graph-ST output before saving
        # ------------------------------------------------------------
        if not np.all(np.isfinite(graph_st_out)):
            raise RuntimeError(
                f"Non-finite graph-ST values: "
                f"path={item['path_measurement']}"
            )
        
        if not np.any(graph_st_out):
            raise RuntimeError(
                f"Graph-ST vector is identically zero: "
                f"path={item['path_measurement']}"
            )
        
        
        if on_gpu:
            cp.cuda.get_current_stream().synchronize()
        t_graph_end = timeit.default_timer()

        # Log timing before profile formatting/logging so reporting work is not
        # included in graph compute time.
        log_progress(
            log_file,
            "RUN {}: graph scattering done".format(item["run_count"]),
            t_start=run_wall_start,
            t_step=t_graph_start,
            t_end=t_graph_end,
        )

        log_progress(
            log_file,
            "GRAPH_ST_BATCH: run={} main_pass {}".format(
                item["run_count"], format_chebyshev_profile()
            ),
        )
        if diag is not None and "chebyshev_profile" in diag:
            log_progress(
                log_file,
                "GRAPH_ST_BATCH: run={} diag_pass(pair={}) {}".format(
                    item["run_count"],
                    diag["pair"],
                    format_chebyshev_profile(diag["chebyshev_profile"]),
                ),
            )

        out_dict = {
            "cl":            item["cl"],
            "st":            graph_st_out,
            "graph_st":      graph_st_out,
            "pair_index":    pair_index,
            "sims_pars":     item["sims_pars"],
            "stat_type":     "fixed_graph_scattering",
            "graph_config":  asdict(graph_config),
        }
        if diag is not None:
            out_dict["diag"] = diag

        t_save_start = timeit.default_timer()
        np.save(item["path_measurement"], out_dict)
        t_save_end = timeit.default_timer()

        # wall_time here is the complete run from load start through save end.
        log_progress(
            log_file,
            "RUN {}: saved path={}".format(item["run_count"], item["path_measurement"]),
            t_start=run_wall_start,
            t_step=t_save_start,
            t_end=t_save_end,
        )

    for item in pending:
        item["kappa_hp"] = None
        item["mask_nest"] = None
    gc.collect()

    batch_end = timeit.default_timer()
    log_progress(
        log_file,
        "GRAPH_ST_BATCH: finished runs=[{}]".format(",".join(run_ids)),
        t_start=batch_start,
        t_end=batch_end,
    )
def flush_graph_st_async(item,graph_config,graph_bank,log_file):
    # CUDA current device is thread-local.
    if str(graph_config.backend).lower() == "gpu":
        import cupy as cp
        cp.cuda.Device(int(graph_config.gpu_device)).use()

    flush_graph_st_batch(
        [item],
        graph_config,
        graph_bank,
        log_file,
    )
def save_graph_geometry_cache(bank, cache_dir):
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    sparse.save_npz(
        cache_dir / "L_raw.npz",
        bank.L_raw.tocsr(),
        compressed=False,
    )

    sparse.save_npz(
        cache_dir / "L_cheb.npz",
        bank.L_cheb_csr.tocsr(),
        compressed=False,
    )

    np.save(
        cache_dir / "lmax.npy",
        np.array(bank.lmax, dtype=np.float64),
    )


def load_graph_bank_from_cache(config, cache_dir):
    cache_dir = Path(cache_dir)

    L_raw = sparse.load_npz(
        cache_dir / "L_raw.npz"
    )

    L_cheb = sparse.load_npz(
        cache_dir / "L_cheb.npz"
    )

    lmax = float(
        np.load(cache_dir / "lmax.npy")
    )

    return make_fixed_graph_filter_bank(
        config,
        L_raw=L_raw,
        L_cheb=L_cheb,
        lmax=lmax,
    )
def main(
    out_dir,
    use_des_y6_mocks=True,
    master_queue_csv="/pscratch/sd/m/mzhao2/graph_st_full_production/resume_run_queue2_good.csv",
    ng_survey="des_decade",
    shard_id=0,
    n_shards=1,
    total_max_runs=None,
    max_runs=None,
    start_index=0,
    temp_folder = '/pscratch/sd/m/mzhao2/_graph_st_temp',
    tomo_workers=4,
    equi_workers=4,          # kept for CLI/backward compatibility; unused by graph ST
    st_batch_size=1,         # controls how many preprocessed mocks are queued before flushing
    batch_per_device=1,      # kept for CLI/backward compatibility; unused by graph ST
    nside=1024,
    nest=True,
    tomo_bins = (0,1,2,3),
    lap_type="normalized",
    indexes=None,
    use_4=False,
    std=None,
    full=False,
    dtype="float32",
    J_min=0,
    J_max=5,
    cheb_order=30,  # int, list[int], or path to a .npy file; see resolve_cheb_order
    cache_dir =  None,
    gauss_base=2.0,
    gauss_width_ratio=0.60,
    gauss_xi0=0.85,
    lmax_safety=1.02,
    cheb_scale=1.0,
    cheb_n_quad=None,
    include_lowpass=True,
    crossbin_mode="mean",
    input_ordering="RING",
    fill_value=0.0,
    compute_s1=True,
    compute_s2=True,
    compute_second_order=True,
    second_order_rule="j2>=j1",
    compute_s3=True,
    compute_s4=True,
    s3_rule=None,
    s4_pair_rule=None,
    delta_j=None,
    cov_subtract_mean=False,
    batch_crossbin_pairs=False,
    backend="cpu",
    gpu_device=0,
    shared_recurrence=True,
    gpu_batch_crossbin_pairs=False,
    gpu_keep_intermediates=True,
):
 
    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------
    # Full process wall-clock timer: setup + all runs + final flush.
    t_job_start = timeit.default_timer()

    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(temp_folder, exist_ok=True)
 
    job_id = os.environ.get("SLURM_JOB_ID", "nojid")
    task_id = os.environ.get("SLURM_ARRAY_TASK_ID", str(shard_id))
    log_file = os.path.join(out_dir, f"log_job{job_id}_task{task_id}.txt")
    with open(log_file, "w") as f:
        f.write(
            "=== run_st_DES.py out_dir={} job_id={} task_id={} shard_id={} n_shards={} ===\n".format(
                out_dir, job_id, task_id, shard_id, n_shards
            )
        )
 
    t_setup_start = timeit.default_timer()
    log_progress(log_file, "SETUP: initialising parameters + building run queue")

    mock_kind = (
        "DES Y6 HDF5 shear mocks"
        if use_des_y6_mocks
        else f"NG NumPy kappa-map mocks (survey={ng_survey})"
    )
    log_progress(log_file, f"SETUP: mock source = {mock_kind}")
 
    lmax             = 2000
    lmin             = 50
    #smoothing_scales = [3, 6, 12, 24, 48, 96, 192]
    smoothing_scales = [] # only need smoothed maps for computing moments, set to [] for speed up until needed
    tomo_bin = list(tomo_bins)
    ell_min = 30
    n_ell_bins = 25
    log_progress(
        log_file,
        "SETUP: CPU threading total_cpus={} tomo_workers={} threads_per_worker={}".format(
            _TOTAL_CPUS, tomo_workers, os.environ.get("OMP_NUM_THREADS")
        ),
        t_start=t_setup_start,
    )
 
    # ------------------------------------------------------------------
    # Build graph-scattering config + fixed graph wavelet bank ONCE.
    # ------------------------------------------------------------------
    log_progress(log_file, "SETUP: building GraphScatConfig + fixed graph filter bank")
    t_bank_start = timeit.default_timer()
    graph_config = build_graph_scat_config(
        nside,
        nest=nest,
        lap_type=lap_type,
        indexes=indexes,
        use_4=use_4,
        std=std,
        full=full,
        dtype=dtype,
        J_min=J_min,
        J_max=J_max,
        cheb_order=cheb_order,
        cache_dir=cache_dir,
        gauss_base=gauss_base,
        gauss_width_ratio=gauss_width_ratio,
        gauss_xi0=gauss_xi0,
        lmax_safety=lmax_safety,
        cheb_scale=cheb_scale,
        cheb_n_quad=cheb_n_quad,
        include_lowpass=include_lowpass,
        crossbin_mode=crossbin_mode,
        input_ordering=input_ordering,
        fill_value=fill_value,
        compute_s1=compute_s1,
        compute_s2=compute_s2,
        compute_second_order=compute_second_order,
        second_order_rule=second_order_rule,
        compute_s3=compute_s3,
        compute_s4=compute_s4,
        s3_rule=s3_rule,
        s4_pair_rule=s4_pair_rule,
        delta_j=delta_j,
        cov_subtract_mean=cov_subtract_mean,
        batch_crossbin_pairs=batch_crossbin_pairs,
        backend=backend,
        gpu_device=gpu_device,
        shared_recurrence=shared_recurrence,
        gpu_batch_crossbin_pairs=gpu_batch_crossbin_pairs,
        gpu_keep_intermediates=gpu_keep_intermediates,
    )
    #graph_bank = make_fixed_graph_filter_bank(graph_config)
    if cache_dir is not None:
        graph_bank = load_graph_bank_from_cache(
            graph_config,
            cache_dir,
        )
    else:
        graph_bank = make_fixed_graph_filter_bank(
            graph_config
        )
    log_progress(
        log_file,
        "SETUP: graph filter bank ready nside={} J=[{},{}] K={} crossbin_mode={} "
        "gauss_base={} gauss_width_ratio={} gauss_xi0={} lmax_safety={} lmax={} "
        "backend={} shared_recurrence={}".format(
            nside, J_min, J_max, graph_config.cheb_order, crossbin_mode,
            graph_config.gauss_base, graph_config.gauss_width_ratio, graph_config.gauss_xi0,
            graph_config.lmax_safety, graph_bank.lmax,
            graph_config.backend, graph_config.shared_recurrence,
        ),
        t_start=t_setup_start,
        t_step=t_bank_start,
    )
 
    # ------------------------------------------------------------------
    # One-time backend preparation. On GPU this selects the device and moves
    # L_cheb_csr (~100M nonzeros) plus the Chebyshev coefficient arrays across
    # ONCE, before the mock loop. Doing it per mock would dominate the runtime
    # this whole refactor exists to reduce. It is a separate, explicit call so
    # the transfer cost appears on its own line in the log rather than hiding
    # inside bank construction.
    # ------------------------------------------------------------------
    if str(graph_config.backend).lower() == "gpu":
        if not CUPY_AVAILABLE:
            raise RuntimeError(
                "backend='gpu' requested but CuPy is not importable. On Perlmutter: "
                "`module load cudatoolkit` and install a matching cupy-cuda12x wheel, "
                "or set backend: cpu in the config."
            )
        import cupy as cp

        cp.cuda.Device(int(gpu_device)).use()

        # CUDA operations are asynchronous. Synchronize on both sides so this
        # is the actual one-time bank preparation/transfer wall time.
        cp.cuda.get_current_stream().synchronize()
        t_gpu_start = timeit.default_timer()
        graph_bank = prepare_graph_bank_backend(graph_bank, graph_config)
        cp.cuda.get_current_stream().synchronize()
        t_gpu_end = timeit.default_timer()

        # Metadata queries are intentionally outside the measured interval.
        n_nnz = int(graph_bank.L_cheb_csr.nnz)
        free_bytes, total_bytes = cp.cuda.runtime.memGetInfo()
        log_progress(
            log_file,
            "SETUP: graph bank moved to GPU device={} name={} nnz={} "
            "gpu_mem_free={:.2f}GiB/{:.2f}GiB".format(
                gpu_device,
                cp.cuda.runtime.getDeviceProperties(int(gpu_device))["name"].decode(),
                n_nnz,
                free_bytes / 2 ** 30,
                total_bytes / 2 ** 30,
            ),
            t_start=t_setup_start,
            t_step=t_gpu_start,
            t_end=t_gpu_end,
        )
    else:
        graph_bank = prepare_graph_bank_backend(graph_bank, graph_config)  # no-op on CPU
 
    # ------------------------------------------------------------------
    # Build run queue 
    # ------------------------------------------------------------------
    # Both DES-Y6 and NG queues use the schema consumed by this loader.
    runs_all, experiments, letters = load_master_run_queue(master_queue_csv)
    n_unprocessed_before_cap = len(runs_all)
 
    if total_max_runs is not None:
        runs_all = runs_all[:total_max_runs]
 
    runs = runs_all[shard_id::n_shards]
 
    if start_index > 0:
        runs = runs[start_index:]
    if max_runs is not None:
        # Per-shard cap, mainly for debugging one Slurm array task.
        runs = runs[:max_runs]
    #runs_csv = save_runs_csv(runs,out_dir,shard_id=shard_id,n_shards=n_shards,start_index=start_index,max_runs=max_runs,)
    print(f'length of runs is {len(runs)}')
    
    log_progress(
        log_file,
        "SETUP: run queue built unprocessed_before_cap={} total_considered={} shard_runs={} shard_id={} n_shards={} experiments={} letters={}".format(
            n_unprocessed_before_cap, len(runs_all), len(runs), shard_id, n_shards,
            ", ".join(experiments), ", ".join(letters),
        ),
        t_start=t_setup_start,
    )
    #pending_st = []
    gpu_executor = ThreadPoolExecutor(max_workers=1)
    gpu_future = None
    gpu_future_run=None
 
    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    try:
        for local_idx, (pathx, rotx, delta_rot, noise_rel, path_measurementx) in enumerate(runs):
    
            run_count = shard_id + (start_index + local_idx) * n_shards
    
            log_progress(
                log_file,
                "RUN {rc}: starting file={f} rot={r} delta={d}".format(
                    rc=run_count,
                    f=pathx,
                    r=rotx,
                    d=delta_rot,
                ),
            )
    
            maps_ = maps_dict = maps_sm_dict = maps_ring = None
            cl = kappa_hp = sims_pars = None
            mask = mask_nest = None
    
            try:
                if os.path.exists(path_measurementx):
                    log_progress(
                        log_file,
                        "RUN {}: already exists, skipping".format(run_count),
                    )
                    continue
    
                # EXISTING CPU WORK:
                os.makedirs(os.path.dirname(path_measurementx), exist_ok=True)
                meas_stem = os.path.basename(path_measurementx).replace(".npy", "")
                run_tag = os.path.basename(os.path.dirname(path_measurementx))
                
                temp_dir = os.path.join(
                    temp_folder,
                    run_tag,
                    meas_stem,
                )
                os.makedirs(temp_dir, exist_ok=True)
                
                # Per-mock timer
                run_wall_start = t_step = timeit.default_timer()
                
                
                if use_des_y6_mocks:
                    # ------------------------------------------------------
                    # Original DES-Y6 branch: load shear products, perform
                    # mass-map preprocessing, and calculate Cl unchanged.
                    # ------------------------------------------------------
                    maps_ = load_maps_h5(pathx)
                    t_step = log_progress(
                        log_file,
                        "RUN {}: step1 load_maps_h5 done".format(run_count),
                        t_start=run_wall_start,
                        t_step=t_step,
                    )

                    maps_dict, maps_sm_dict, mask, cl = pre_process_maps_parallel(
                        maps_,
                        nside,
                        lmin,
                        lmax,
                        tomo_bin,
                        smoothing_scales,
                        rotx,
                        delta_rot,
                        temp_dir,
                        n_workers=tomo_workers,
                        return_cl=True,
                        ell_min=ell_min,
                        n_ell_bins=n_ell_bins,
                    )
                    mask_nest = (
                        hp.reorder(
                            np.asarray(mask, dtype=np.float64),
                            r2n=True,
                        )
                        > 0.5
                    )
                    kappa_hp = load_healpix_one_map(
                        maps_dict,
                        tomo_bins=tomo_bin,
                        config=graph_config,
                        preprocess=True,
                        to_nested=True,
                        mask=mask,
                    )
                    sims_pars = maps_["sims_parameters"]
                    branch_message = "DES-Y6 preprocess + Cl + HEALPix load"
                else:
                    # ------------------------------------------------------
                    # NG branch: maps are already noisy, masked kappa maps.
                    # Load them directly; do not repeat shear preprocessing,
                    # rotations, ell cuts, or footprint-mean subtraction.
                    # ------------------------------------------------------
                    (
                        maps_ring,
                        kappa_hp,
                        mask,
                        mask_nest,
                        sims_pars,
                    ) = load_ng_kappa_maps(
                        pathx,
                        ng_survey,
                        tomo_bin,
                        graph_config,
                    )
                    cl = calculate_ng_cl(
                        maps_ring,
                        mask,
                        lmax,
                        ell_min,
                        n_ell_bins,
                    )
                    branch_message = "direct NG kappa load + Cl"

                cl_arr = np.asarray(cl[0])
                if not np.all(np.isfinite(cl_arr)):
                    raise RuntimeError(
                        f"Non-finite Cl: path={pathx}, rot={rotx}"
                    )
                if not np.any(cl_arr):
                    raise RuntimeError(
                        f"Cl is identically zero: path={pathx}, rot={rotx}"
                    )

                t_step = log_progress(
                    log_file,
                    "RUN {}: {} done".format(run_count, branch_message),
                    t_start=run_wall_start,
                    t_step=t_step,
                )
                
                # Basic validation
                kappa_valid = kappa_hp[0][mask_nest]
                
                if not np.all(np.isfinite(kappa_valid)):
                    raise RuntimeError(
                        f"Non-finite kappa values inside mask: "
                        f"path={pathx}, rot={rotx}"
                    )
                
                if not np.any(kappa_valid):
                    raise RuntimeError(
                        f"Loaded kappa map is identically zero "
                        f"inside mask: path={pathx}, rot={rotx}"
                    )
                
                print(
                    f"rot={rotx} "
                    f"kappa std={np.std(kappa_valid):.4e} "
                    f"nonzero={np.count_nonzero(kappa_valid)}/{kappa_valid.size}"
                )
                
                t_step = log_progress(
                    log_file,
                    "RUN {}: step4a HEALPix load + graph preprocessing done".format(
                        run_count
                    ),
                    t_start=run_wall_start,
                    t_step=t_step,
                )
                    
                item = {
                    "run_count": run_count,
                    "path_measurement": path_measurementx,
                    "cl": cl,
                    "sims_pars": sims_pars,
                    "kappa_hp": kappa_hp,
                    "tomo_bins": tomo_bin,
                    "mask_nest": mask_nest,
                    "run_wall_start": run_wall_start,
                    "graph_ready_time": timeit.default_timer(),
                }
    
                # CPU work for the CURRENT mock has happened while
                # the PREVIOUS mock was on the GPU.
                #
                # Before submitting the current GPU job, make sure the
                # previous one has completed.
                # ----------------------------------------------------------
                # Harvest PREVIOUS async GPU job before submitting this one.
                #
                # CPU preprocessing for the CURRENT mock has already happened,
                # so CPU/GPU overlap is preserved.
                # ----------------------------------------------------------
                if gpu_future is not None:
                
                    # Save references first, then clear the active future.
                    # This prevents a failed Future from poisoning every
                    # subsequent iteration.
                    prev_future = gpu_future
                    prev_run = gpu_future_run
                
                    gpu_future = None
                    gpu_future_run = None
                
                    try:
                        prev_future.result()
                
                    except Exception as e:
                        log_progress(
                            log_file,
                            "RUN {}: FAILED during async GPU work error={}".format(
                                prev_run, e
                            ),
                        )
                        import traceback
                        traceback.print_exc()
                
                
                # ----------------------------------------------------------
                # Submit CURRENT mock to GPU
                # ----------------------------------------------------------
                gpu_future = gpu_executor.submit(
                    flush_graph_st_async,
                    item,
                    graph_config,
                    graph_bank,
                    log_file,
                )
                
                gpu_future_run = run_count
    
                # The item itself owns the arrays needed by the GPU thread.
                # Local references can be released.
                kappa_hp = None
    
            except Exception as e:
                log_progress(
                    log_file,
                    "RUN {}: FAILED file={} error={}".format(
                        run_count, pathx, e
                    ),
                )
                import traceback
                traceback.print_exc()
    
            finally:
                maps_ = None
                maps_dict = None
                maps_sm_dict = None
                maps_ring = None
                cl = None
                kappa_hp = None
                sims_pars = None
                mask = None
                mask_nest = None
                gc.collect()
    
        # ----------------------------------------------------------
        # Harvest LAST outstanding GPU job
        # ----------------------------------------------------------
        if gpu_future is not None:
        
            prev_future = gpu_future
            prev_run = gpu_future_run
        
            gpu_future = None
            gpu_future_run = None
        
            try:
                prev_future.result()
        
            except Exception as e:
                log_progress(
                    log_file,
                    "RUN {}: FAILED during async GPU work error={}".format(
                        prev_run, e
                    ),
                )
                import traceback
                traceback.print_exc()
    
    finally:
        gpu_executor.shutdown(wait=True)
        gc.collect()
             
    
 
    t_job_end = timeit.default_timer()
    log_progress(
        log_file,
        "ALL DONE",
        t_start=t_job_start,
        t_end=t_job_end,
    )
 
 
 
# Defaults for every run() parameter that a config.yml may set. "out_dir" has
# no default (None here just marks it required) -- every other value matches
# the previous argparse defaults exactly.
_DEFAULT_RUN_CONFIG = {
    "out_dir": None,
    "use_des_y6_mocks": True,
    "master_queue_csv": "/pscratch/sd/m/mzhao2/graph_st_full_production/resume_run_queue2_good.csv",
    "ng_survey": "des_decade",
    "shard_id": None,
    "n_shards": None,
    "total_max_runs": None,
    "max_runs": None,
    "start_index": 0,
    "temp_folder": "/pscratch/sd/m/mzhao2/_graph_st_temp",
    "tomo_workers": 4,
    "equi_workers": 4,
    "st_batch_size": 1,
    "batch_per_device": 1,
    "nside": 1024,
    "nest": True,
    "tomo_bins": [0,1,2,3],
    "lap_type": "normalized",
    "indexes": None,
    "use_4": False,
    "std": None,
    "full": False,
    "dtype": "float32",
    "J_min": 0,
    "J_max": 5,
    "cheb_order": 30,
    "cache_dir": None,
    "gauss_base": 2.0,
    "gauss_width_ratio": 0.60,
    "gauss_xi0": 0.85,
    "lmax_safety": 1.02,
    "cheb_scale": 1.0,
    "cheb_n_quad": None,
    "include_lowpass": True,
    "crossbin_mode": "mean",
    "input_ordering": "RING",
    "fill_value": 0.0,
    "compute_s1": True,
    "compute_s2": True,
    "compute_second_order": True,
    "second_order_rule": "j2>=j1",
    "compute_s3": True,
    "compute_s4": True,
    "s3_rule": None,
    "s4_pair_rule": None,
    "delta_j": None,
    "cov_subtract_mean": False,
    "batch_crossbin_pairs": False,
    "backend": "cpu",
    "gpu_device": 0,
    "shared_recurrence": True,
    "gpu_batch_crossbin_pairs": False,
    "gpu_keep_intermediates": True,
}
_BACKEND_CHOICES = {"cpu", "gpu"}
_INPUT_ORDERING_CHOICES = {"RING", "NESTED", "R", "NEST"}
 
 
def load_run_config(config_path):
    """
    Load run() parameters from a YAML config file, layered over
    `_DEFAULT_RUN_CONFIG` so an omitted key keeps its previous argparse
    default. Only "out_dir" is required.
    """
    config_path = Path(config_path)
    if not config_path.is_file():
        raise FileNotFoundError(
            f"Config file not found: {config_path}. Expected a YAML file with "
            f"keys from {sorted(_DEFAULT_RUN_CONFIG)} (out_dir is required)."
        )
 
    with open(config_path) as f:
        user_config = yaml.safe_load(f) or {}
 
    unknown_keys = set(user_config) - set(_DEFAULT_RUN_CONFIG)
    if unknown_keys:
        raise ValueError(f"Unknown key(s) in {config_path}: {sorted(unknown_keys)}")
 
    cfg = dict(_DEFAULT_RUN_CONFIG)
    cfg.update(user_config)
 
    if cfg["out_dir"] is None:
        raise ValueError(f"'out_dir' is required in {config_path}.")
    if not isinstance(cfg["use_des_y6_mocks"], bool):
        raise TypeError("use_des_y6_mocks must be true or false")
    if not cfg["master_queue_csv"]:
        raise ValueError("master_queue_csv must point to a run-queue CSV")
    if not cfg["ng_survey"]:
        raise ValueError("ng_survey must be a non-empty survey name")
    if cfg["input_ordering"] not in _INPUT_ORDERING_CHOICES:
        raise ValueError(
            f"input_ordering must be one of {sorted(_INPUT_ORDERING_CHOICES)}; "
            f"got {cfg['input_ordering']!r}."
        )
    cfg["backend"] = str(cfg["backend"]).lower()
    if cfg["backend"] not in _BACKEND_CHOICES:
        raise ValueError(
            f"backend must be one of {sorted(_BACKEND_CHOICES)}; got {cfg['backend']!r}."
        )
    return cfg
 
 
if __name__ == "__main__":
    import argparse
    import yaml
 
    parser = argparse.ArgumentParser(description="Compute Cl + fixed graph-scattering cross-bin statistics for DES mocks")
    parser.add_argument("--config", type=str, default=str(Path(__file__).resolve().parent / "config" / "config_new.yml"), help="Path to a YAML config file with the run parameters")
    args = parser.parse_args()
 
    cfg = load_run_config(args.config)
 
    default_shard_id, default_n_shards = infer_slurm_shard()
    shard_id = default_shard_id if cfg["shard_id"] is None else cfg["shard_id"]
    n_shards = default_n_shards if cfg["n_shards"] is None else cfg["n_shards"]
 
    main(
        cfg["out_dir"],
        use_des_y6_mocks=cfg["use_des_y6_mocks"],
        master_queue_csv=cfg["master_queue_csv"],
        ng_survey=cfg["ng_survey"],
        shard_id=shard_id,
        n_shards=n_shards,
        total_max_runs=cfg["total_max_runs"],
        max_runs=cfg["max_runs"],
        start_index=cfg["start_index"],
        temp_folder=cfg["temp_folder"],
        tomo_workers=cfg["tomo_workers"],
        equi_workers=cfg["equi_workers"],
        st_batch_size=cfg["st_batch_size"],
        batch_per_device=cfg["batch_per_device"],
        nside=cfg["nside"],
        nest=cfg["nest"],
        tomo_bins=cfg['tomo_bins'],
        lap_type=cfg["lap_type"],
        indexes=cfg["indexes"],
        use_4=cfg["use_4"],
        std=cfg["std"],
        full=cfg["full"],
        dtype=cfg["dtype"],
        J_min=cfg["J_min"],
        J_max=cfg["J_max"],
        cheb_order=cfg["cheb_order"],
        cache_dir=cfg["cache_dir"],
        gauss_base=cfg["gauss_base"],
        gauss_width_ratio=cfg["gauss_width_ratio"],
        gauss_xi0=cfg["gauss_xi0"],
        lmax_safety=cfg["lmax_safety"],
        cheb_scale=cfg["cheb_scale"],
        cheb_n_quad=cfg["cheb_n_quad"],
        include_lowpass=cfg["include_lowpass"],
        crossbin_mode=cfg["crossbin_mode"],
        input_ordering=cfg["input_ordering"],
        fill_value=cfg["fill_value"],
        compute_s1=cfg["compute_s1"],
        compute_s2=cfg["compute_s2"],
        compute_second_order=cfg["compute_second_order"],
        second_order_rule=cfg["second_order_rule"],
        compute_s3=cfg["compute_s3"],
        compute_s4=cfg["compute_s4"],
        s3_rule=cfg["s3_rule"],
        s4_pair_rule=cfg["s4_pair_rule"],
        delta_j=cfg["delta_j"],
        cov_subtract_mean=cfg["cov_subtract_mean"],
        batch_crossbin_pairs=cfg["batch_crossbin_pairs"],
        backend=cfg["backend"],
        gpu_device=cfg["gpu_device"],
        shared_recurrence=cfg["shared_recurrence"],
        gpu_batch_crossbin_pairs=cfg["gpu_batch_crossbin_pairs"],
        gpu_keep_intermediates=cfg["gpu_keep_intermediates"],
    )
