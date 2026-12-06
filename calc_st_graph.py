"""
Fixed-wavelet graph scattering on the sphere.
 
Replace the spherical scattering transform operation with fixed graph wavelet
filters on a HEALPix graph built using DeepSphere utilities. The filters are
not trainable CNN filters; they are fixed Chebyshev approximations to spectral
wavelet profiles h(lambda).
 
Workflow:
    HEALPix kappa map -> NESTED HEALPix graph -> fixed graph wavelet filters
    -> modulus/power/covariance summaries -> flatten data vector.
"""
 
from __future__ import annotations
 
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
 
import numpy as np
import healpy as hp
from scipy import sparse
from scipy.sparse import linalg as sparse_linalg
 
import deepsphere.utils as ds_utils
 
# Optional GPU backend. CuPy is imported lazily-but-once at module import time
# and NEVER required: `backend="cpu"` (the default) must keep working on a
# login node / CPU-only allocation with no CUDA runtime present. Every GPU
# code path below is guarded by `_require_cupy()`.
try:  # pragma: no cover - depends on the runtime having CUDA + CuPy
    import cupy as _cp
    import cupyx.scipy.sparse as _cusparse
 
    _CUPY_IMPORT_ERROR: Optional[BaseException] = None
except BaseException as _exc:  # ImportError, or CUDA runtime/driver errors
    _cp = None
    _cusparse = None
    _CUPY_IMPORT_ERROR = _exc
 
CUPY_AVAILABLE = _cp is not None
 
# Per-matvec CUDA synchronization for profiling. Default off: syncing after
# every L @ T serializes the stream and inflates wall time. With it off,
# `matmul_time` on GPU is the recurrence block time measured with a single
# sync at the end of the block, which is the honest number for the block but
# cannot separate matmul from accumulation. Set
# GRAPH_ST_GPU_PROFILE_SYNC=1 to get exact per-matvec matmul/accum splits.
_GPU_SYNC_EACH_MATVEC = bool(int(os.environ.get("GRAPH_ST_GPU_PROFILE_SYNC", "0")))
_PROFILE_ENABLED = bool(int(os.environ.get("GRAPH_ST_PROFILE", "1")))
 
 
def _require_cupy() -> None:
    """Raise a clear error if a GPU path is requested without a usable CuPy."""
    if _cp is None:
        raise RuntimeError(
            "backend='gpu' was requested but CuPy is unavailable "
            f"({type(_CUPY_IMPORT_ERROR).__name__}: {_CUPY_IMPORT_ERROR}). "
            "Install cupy matching the CUDA runtime (on Perlmutter: "
            "`module load cudatoolkit` + a cupy-cuda12x wheel) or set "
            "backend='cpu'."
        )
 
 
# =============================================================================
# 0. Chebyshev-filter profiling
# =============================================================================
#
# Lightweight, always-on accumulators for diagnosing where apply_chebyshev_filter
# time goes: converting L_cheb from COO -> CSR (+ astype) on every call, vs. the
# actual Chebyshev-recurrence sparse matmuls. timeit/time.perf_counter overhead
# is negligible next to a multi-million-nonzero sparse matvec, so this can stay
# on in production runs.
 
_PROFILE_KEYS: Tuple[str, ...] = (
    "n_calls",
    "n_matvecs",
    "n_passes",
    "n_filters",
    "convert_time",
    "matmul_time",
    "accum_time",
    "h2d_time",
    "d2h_time",
)
 
_CHEB_PROFILE: Dict[str, float] = {
    "n_calls": 0,        # number of apply_chebyshev_filter invocations
    "n_matvecs": 0,      # number of sparse L @ vec matmuls across all calls
    "n_passes": 0,       # number of shared-recurrence passes (one basis sweep)
    "n_filters": 0,      # number of filter outputs produced by those passes
    "convert_time": 0.0,  # seconds spent in L_cheb.tocsr().astype(dtype)
    "matmul_time": 0.0,   # seconds spent in the Chebyshev recurrence matmuls
    "accum_time": 0.0,    # seconds spent accumulating c_k T_k into filter outputs
    "h2d_time": 0.0,      # seconds spent on host -> device transfers
    "d2h_time": 0.0,      # seconds spent on device -> host transfers
}
 
 
def reset_chebyshev_profile() -> None:
    """Zero out the accumulated apply_chebyshev_filter profiling counters.
 
    Call this before processing each mock (or each pair) so the report below
    reflects just that unit of work rather than a running total.
    """
    for key in _PROFILE_KEYS:
        _CHEB_PROFILE[key] = 0 if key.startswith("n_") else 0.0
 
 
def get_chebyshev_profile() -> Dict[str, float]:
    """Return a copy of the current accumulated profiling counters."""
    return dict(_CHEB_PROFILE)
 
 
def set_chebyshev_profile(profile: Dict[str, float]) -> None:
    """Overwrite the accumulated profiling counters from a saved snapshot.
 
    Lets a caller do: reset -> run pass A -> snapshot A -> reset -> run pass B
    -> snapshot B -> restore snapshot A, so pass A's numbers are what's
    current afterward, without reaching into the module-private dict directly.
    """
    _CHEB_PROFILE.clear()
    _CHEB_PROFILE.update(profile)
 
 
def format_chebyshev_profile(profile: Optional[Dict[str, float]] = None) -> str:
    """Human-readable one-line summary of the apply_chebyshev_filter profile.
 
    Reports total time spent converting L_cheb (COO -> CSR + astype) versus
    time spent in the actual Chebyshev-recurrence matmuls, so it's easy to see
    what fraction of the wall-clock cost is avoidable conversion overhead.
    """
    p = profile if profile is not None else _CHEB_PROFILE
    get = (lambda k: float(p.get(k, 0.0)))
    total = get("convert_time") + get("matmul_time") + get("accum_time")
    conv_pct = 100.0 * get("convert_time") / total if total > 0 else 0.0
    mm_pct = 100.0 * get("matmul_time") / total if total > 0 else 0.0
    acc_pct = 100.0 * get("accum_time") / total if total > 0 else 0.0
    n_passes = int(get("n_passes"))
    n_filters = int(get("n_filters"))
    # Recurrence sharing factor: filter outputs produced per basis sweep. 1.0
    # means no sharing is happening (i.e. shared_recurrence is off, or the
    # grouping collapsed to one filter per pass).
    sharing = (n_filters / n_passes) if n_passes > 0 else 0.0
    return (
        "CHEB_PROFILE: n_calls={n_calls} n_matvecs={n_matvecs} "
        "n_passes={n_passes} n_filters={n_filters} sharing={sharing:.2f}x "
        "convert_time={convert_time:.3f}s ({conv_pct:.1f}%) "
        "matmul_time={matmul_time:.3f}s ({mm_pct:.1f}%) "
        "accum_time={accum_time:.3f}s ({acc_pct:.1f}%) "
        "h2d_time={h2d_time:.3f}s d2h_time={d2h_time:.3f}s "
        "total={total:.3f}s".format(
            n_calls=int(get("n_calls")),
            n_matvecs=int(get("n_matvecs")),
            n_passes=n_passes,
            n_filters=n_filters,
            sharing=sharing,
            convert_time=get("convert_time"),
            conv_pct=conv_pct,
            matmul_time=get("matmul_time"),
            mm_pct=mm_pct,
            accum_time=get("accum_time"),
            acc_pct=acc_pct,
            h2d_time=get("h2d_time"),
            d2h_time=get("d2h_time"),
            total=total,
        )
    )
 
 
# =============================================================================
# 1. Configuration
# =============================================================================
 
@dataclass
class GraphScatConfig:
    """
    Configuration for fixed graph scattering on a HEALPix graph.
 
    Notes
    -----
    * `input_ordering` describes how the input HEALPix maps are stored.
    * The graph is built in NESTED ordering, matching DeepSphere's HEALPix
      convention.
    * This pipeline uses one fixed graph definition: DeepSphere's explicit
      HEALPix weight-matrix construction (`healpix_weightmatrix` followed by
      `build_laplacian`). The graph-builder choice is intentionally not exposed
      as a runtime/configuration option.
    """
 
    # Graph geometry.
    nside: int = 1024
    nest: bool = True
    lap_type: str = "normalized"
    indexes: Optional[Any] = None
 
    # Explicit DeepSphere HEALPix weight-matrix options.
    use_4: bool = False
    std: Optional[float] = None
    full: bool = False
 
    # Sparse matrix and Chebyshev approximation options.
    dtype: Any = np.float32
    # Either a single non-negative int, broadcast to every wavelet scale (and
    # the lowpass filter, if present), or a list of non-negative ints ordered
    # as [psi_j for j in ascending order, ..., lowpass] -- length is ALWAYS
    # n_scales + 1 when include_lowpass=True (n_scales otherwise, with no
    # trailing lowpass entry). May also be a path to a .npy file holding that
    # same int or list; see `run_st_DES_crossbin_graph.resolve_cheb_order` and
    # `_resolve_cheb_orders`.
    cheb_order: Union[int, Sequence[int], str] = 30
    lmax_safety: float = 1.02
    cheb_scale: float = 1.0
 
    # Fixed Gaussian-in-lambda wavelet bank. Band j is centred at
    # xi_j = gauss_xi0 * bank_lmax / gauss_base**j for j = 0 .. (J_max-J_min),
    # with width sigma_j = gauss_width_ratio * xi_j; the low-pass reuses the
    # narrowest band's width. Bands are placed as fractions of the graph's
    # spectral radius, so no ell<->lambda calibration is required.
    J_min: int = 0
    J_max: int = 5
    gauss_base: float = 2.0
    gauss_width_ratio: float = 0.60
    gauss_xi0: float = 0.85
    include_lowpass: bool = True
    cheb_n_quad: Optional[int] = None
 
    # Input preprocessing.
    # The kappa amplitude and mean are preserved. Preprocessing only handles
    # invalid/masked pixels and HEALPix ordering.
    input_ordering: str = "RING"  # "RING" or "NESTED"
    fill_value: float = 0.0
 
    # Summary choices, used by later scattering-statistic functions.
    compute_s1: bool = True
    compute_s2: bool = True
    # Master switch for everything beyond first order. When False, both S3 and
    # S4 are skipped regardless of compute_s3 / compute_s4.
    compute_second_order: bool = True
    # Default scale-pair rule used by S3/S4 unless overridden below.
    # Cheng et al.'s scattering-spectra ordering allows equality:
    # |lambda| >= |lambda'|, which maps to j2 >= j1 because larger j is
    # lower frequency in this bank.
    second_order_rule: str = "j2>=j1"
 
    # --- Cheng et al. (2306.17210) S3 / S4 options -------------------------
    # S3 (their eq. 18) and S4 (their eq. 19). See `compute_graph_s3` /
    # `compute_graph_s4` for the exact graph-side definitions and for the
    # scale-ordering convention (larger j == coarser == LOWER frequency in
    # this bank, so Cheng's |lambda| >= |lambda'| becomes j_mod <= j_raw).
    compute_s3: bool = True
    compute_s4: bool = True
    # Per-statistic rule overrides. None -> fall back to second_order_rule.
    s3_rule: Optional[str] = None
    s4_pair_rule: Optional[str] = None
    # Mousset et al. (2407.07007) delta-j restriction: drop any S3 pair /S4
    # triplet whose scale indices span more than delta_j octaves. None (the
    # default) applies no restriction. This is the main lever on coefficient
    # count, which grows as ~J^2 for S3 and ~J^3 for S4.
    delta_j: Optional[int] = None
    # If True, S3/S4 use the covariance form Cov[X,Y] = <XY> - <X><Y>
    # (Mousset eqs. 14-15). The default is False so S3/S4 use the raw product
    # averages written in Cheng et al. eqs. 18-19.
    cov_subtract_mean: bool = False
 
    # Crossbin driver option (read via getattr in run_st_DES_crossbin_graph.py's
    # calculate_crossbin_graph_scat_one_map). True stacks all crossbin pairs
    # into one (n_pairs, n_pix) call per filter; False uses the per-pair loop
    # (still benefits from FixedGraphScatBank.L_cheb_csr either way). Default
    # False: measured on the real nside=1024 graph (~12.6M nodes), the batched
    # 10-column matmul cost ~0.884s vs ~0.070s for a single column (12.6x,
    # i.e. worse than the 10x you'd get from batching giving zero benefit) --
    # the per-pair loop was ~21% faster overall (462s vs 583s matmul_time).
    batch_crossbin_pairs: bool = False
 
    # --- Compute backend ---------------------------------------------------
    # "cpu"  : NumPy + SciPy CSR. The reference implementation; unchanged
    #          numerics, and the permanent regression baseline.
    # "gpu"  : CuPy + cupyx.scipy.sparse CSR. Requires a usable CuPy and that
    #          the bank has been passed through `prepare_graph_bank_backend`
    #          ONCE before the mock loop (never per mock).
    backend: str = "cpu"
    gpu_device: int = 0
    # Share one Chebyshev basis sweep {T_k(L) x} across every filter acting on
    # the same input map, instead of rebuilding it per filter. Mathematically
    # identical (same recurrence, same per-filter accumulation order), so it is
    # bit-for-bit reproducible against shared_recurrence=False on CPU.
    # With cheb_order=[6,10,16,25,38,55,45] this takes first-order filtering
    # from 6+10+16+25+38+55+45=195 to max(...)=55 sparse matvecs per field.
    # With the default inclusive S4 rule j_out >= j_in, S4 changes from
    # 694 to 6*55=330, so the total changes from 889 -> 385 per field.
    shared_recurrence: bool = True
    # GPU cross-bin batching. Deliberately SEPARATE from the CPU-benchmarked
    # `batch_crossbin_pairs` above: the CPU result (batching loses) does not
    # transfer to cuSPARSE, so this gets its own field and its own benchmark.
    gpu_batch_crossbin_pairs: bool = False
    # Keep intermediate device maps (wavelet/modulus/cascade) resident instead
    # of freeing them between groups. At nside=1024 one float32 map is ~48 MiB.
    # The inclusive default j_out >= j_in produces 21 cascade maps, about
    # 1.0 GiB total, which still fits comfortably on an A100.
    gpu_keep_intermediates: bool = True
 
 
@dataclass
class FixedGraphScatBank:
    """Container for a fixed graph wavelet bank.
 
    The CANONICAL objects are always the CPU ones (`L_raw`, `L_cheb`,
    `L_cheb_csr`, `wavelet_coeffs`, `lowpass_coeffs`). The `*_gpu` fields are
    optional device MIRRORS populated once by `prepare_graph_bank_backend`;
    they are never the source of truth, so the same bank object stays usable
    by both the CPU and the GPU branch.
    """
 
    config: GraphScatConfig
    L_raw: sparse.spmatrix
    L_cheb: sparse.spmatrix
    lmax: float
    wavelet_coeffs: Dict[int, np.ndarray]
    lowpass_coeffs: Optional[np.ndarray]
    scales: Dict[int, float]
    # Cached CSR copy of L_cheb (same matrix, same dtype), built once here so
    # apply_chebyshev_filter doesn't have to redo the COO -> CSR conversion
    # (and an astype copy) on every single call. L_cheb itself is kept as COO
    # for backward compatibility with any code that expects that field.
    L_cheb_csr: Optional[sparse.csr_matrix] = None
 
    # --- Optional GPU mirrors (see prepare_graph_bank_backend) -------------
    L_cheb_gpu: Optional[Any] = None          # cupyx.scipy.sparse.csr_matrix
    wavelet_coeffs_gpu: Optional[Dict[int, Any]] = None
    lowpass_coeffs_gpu: Optional[Any] = None
    gpu_device: Optional[int] = None
 
 
# =============================================================================
# 2. Small config helpers
# =============================================================================
 
def _cfg(config: Optional[Any], name: str, default: Any = None) -> Any:
    """Read `name` from a dataclass/object config or dict config."""
    if config is None:
        return default
    if isinstance(config, dict):
        return config.get(name, default)
    return getattr(config, name, default)
 
 
def _resolve(config: Optional[Any], name: str, explicit: Any, default: Any) -> Any:
    """
    Resolve a function argument consistently.
 
    Explicit keyword arguments override config values. If the explicit value is
    None, read from config. If neither is available, use the supplied default.
    """
    if explicit is not None:
        return explicit
    return _cfg(config, name, default)
 
 
# =============================================================================
# 2b. Backend helper layer
# =============================================================================
#
# Deliberately compact: the point of the dispatch-first design is that the
# scientific functions below stay single-implementation and just ask for `xp`
# instead of hard-coding `np`. Only the sparse Chebyshev kernels, the bank
# transfer, and the timing helpers know which device they are on.
 
def _is_gpu_array(x: Any) -> bool:
    """True if `x` is a CuPy ndarray (without importing CuPy on CPU-only runs)."""
    return _cp is not None and isinstance(x, _cp.ndarray)
 
 
def _normalize_backend(backend: Any) -> str:
    """Canonicalize a backend string ('cuda'/'gpu' -> 'gpu')."""
    name = str(backend).strip().lower()
    if name in {"gpu", "cuda", "cupy"}:
        return "gpu"
    if name in {"cpu", "numpy", "scipy"}:
        return "cpu"
    raise ValueError(f"Unknown backend={backend!r}; expected 'cpu' or 'gpu'.")
 
 
def _get_backend(
    config: Optional[Any] = None,
    bank: Optional[Any] = None,
    backend: Optional[str] = None,
) -> str:
    """Resolve the active backend: explicit argument -> config -> bank.config -> "cpu"."""
    if backend is not None:
        return _normalize_backend(backend)
 
    value = _cfg(config, "backend", None)
    if value is None and bank is not None:
        bank_config = bank.get("config", None) if isinstance(bank, dict) else getattr(bank, "config", None)
        value = _cfg(bank_config, "backend", None)
    if value is None:
        return "cpu"
    return _normalize_backend(value)
 
 
def _get_xp(
    backend: Optional[str] = None,
    config: Optional[Any] = None,
    bank: Optional[Any] = None,
):
    """Return the array module (`np` or `cupy`) for the active backend."""
    name = _get_backend(config=config, bank=bank, backend=backend)
    if name == "gpu":
        _require_cupy()
        return _cp
    return np
 
 
def _xp_of(x: Any):
    """Return the array module that owns `x` (duck-typed, no config needed)."""
    return _cp if _is_gpu_array(x) else np
 
 
def _asarray_backend(
    x: Any,
    dtype: Optional[Any] = None,
    *,
    backend: Optional[str] = None,
    config: Optional[Any] = None,
    bank: Optional[Any] = None,
) -> Any:
    """`np.asarray` / `cp.asarray` without ever pulling a device array to host.
 
    A CuPy input stays on the device even when the resolved backend is "cpu";
    silently copying a ~48 MiB map back to host inside a helper is exactly the
    failure mode this layer exists to prevent. Use `_to_cpu` explicitly at an
    output boundary instead.
    """
    if _is_gpu_array(x):
        return x if dtype is None else x.astype(dtype, copy=False)
 
    name = _get_backend(config=config, bank=bank, backend=backend)
    if name == "gpu":
        _require_cupy()
        return _cp.asarray(x, dtype=dtype)
    return np.asarray(x, dtype=dtype)
 
 
def _to_cpu(x: Any) -> Any:
    """Bring a value to host. NumPy/scalars pass through; CuPy is `asnumpy`'d.
 
    This is the ONLY sanctioned device -> host boundary; call it at output and
    diagnostic boundaries, never inside the filter chain.
    """
    if _is_gpu_array(x):
        _t0 = time.perf_counter()
        out = _cp.asnumpy(x)
        _CHEB_PROFILE["d2h_time"] += time.perf_counter() - _t0
        return out
    return x
 
 
def _to_backend(x: Any, backend: str, dtype: Optional[Any] = None) -> Any:
    """Move a host array onto the active backend, timing the H2D transfer."""
    if _normalize_backend(backend) == "cpu":
        return np.asarray(x, dtype=dtype) if not _is_gpu_array(x) else _to_cpu(x)
    _require_cupy()
    if _is_gpu_array(x):
        return x if dtype is None else x.astype(dtype, copy=False)
    if _PROFILE_ENABLED:
        _t0 = time.perf_counter()
    
    out = _cp.asarray(
        np.ascontiguousarray(x)
        if dtype is None
        else np.ascontiguousarray(x, dtype=dtype)
    )
    
    if _PROFILE_ENABLED:
        _cp.cuda.runtime.deviceSynchronize()
        _CHEB_PROFILE["h2d_time"] += time.perf_counter() - _t0
    
    return out
 
 
def _synchronize_backend(backend: Optional[str] = None, *, config: Optional[Any] = None) -> None:
    """Block until queued device work completes. No-op on CPU."""
    name = _get_backend(config=config, backend=backend)
    if name == "gpu" and _cp is not None:
        _cp.cuda.get_current_stream().synchronize()
 
 
def prepare_graph_bank_backend(
    bank: Any,
    config: Optional[Any] = None,
) -> Any:
    """Populate the bank's device mirrors for the configured backend, ONCE.
 
    Call this exactly once, after `make_fixed_graph_filter_bank` and before the
    mock loop:
 
        graph_bank = make_fixed_graph_filter_bank(graph_config)
        graph_bank = prepare_graph_bank_backend(graph_bank, graph_config)
 
    * backend == "cpu": returns `bank` untouched.
    * backend == "gpu": converts `bank.L_cheb_csr` to a
      `cupyx.scipy.sparse.csr_matrix` and every Chebyshev coefficient array to
      a CuPy array, stores them on the bank, and returns the same object.
 
    Idempotent: a second call with the mirrors already present and on the same
    device is a no-op, so it is safe to call defensively. The ~100M-nonzero
    Laplacian must NEVER be transferred per mock -- that transfer alone would
    dominate the per-mock budget it is meant to reduce.
    """
    backend = _get_backend(config=config, bank=bank)
    if backend == "cpu":
        return bank
 
    _require_cupy()
    device = int(_cfg(config, "gpu_device", None) or _cfg(getattr(bank, "config", None), "gpu_device", 0) or 0)
 
    existing = getattr(bank, "L_cheb_gpu", None) if not isinstance(bank, dict) else bank.get("L_cheb_gpu")
    existing_device = getattr(bank, "gpu_device", None) if not isinstance(bank, dict) else bank.get("gpu_device")
    if existing is not None and existing_device == device:
        return bank
 
    L_cpu = getattr(bank, "L_cheb_csr", None) if not isinstance(bank, dict) else bank.get("L_cheb_csr")
    if L_cpu is None:
        L_cpu = (getattr(bank, "L_cheb") if not isinstance(bank, dict) else bank["L_cheb"]).tocsr()
    dtype = _cfg(getattr(bank, "config", None) if not isinstance(bank, dict) else bank.get("config"), "dtype", np.float32)
    L_cpu = L_cpu.tocsr().astype(dtype)
 
    wavelet_coeffs = getattr(bank, "wavelet_coeffs") if not isinstance(bank, dict) else bank["wavelet_coeffs"]
    lowpass_coeffs = (
        getattr(bank, "lowpass_coeffs", None) if not isinstance(bank, dict) else bank.get("lowpass_coeffs")
    )
 
    _t0 = time.perf_counter()
    with _cp.cuda.Device(device):
        L_gpu = _cusparse.csr_matrix(L_cpu)
        wavelet_gpu = {int(j): _cp.asarray(c, dtype=dtype) for j, c in wavelet_coeffs.items()}
        lowpass_gpu = None if lowpass_coeffs is None else _cp.asarray(lowpass_coeffs, dtype=dtype)
        _cp.cuda.runtime.deviceSynchronize()
    _CHEB_PROFILE["h2d_time"] += time.perf_counter() - _t0
 
    if isinstance(bank, dict):
        bank["L_cheb_gpu"] = L_gpu
        bank["wavelet_coeffs_gpu"] = wavelet_gpu
        bank["lowpass_coeffs_gpu"] = lowpass_gpu
        bank["gpu_device"] = device
    else:
        bank.L_cheb_gpu = L_gpu
        bank.wavelet_coeffs_gpu = wavelet_gpu
        bank.lowpass_coeffs_gpu = lowpass_gpu
        bank.gpu_device = device
    return bank
 
 
def _bank_backend_arrays(
    bank: Any,
    b: Dict[str, Any],
    backend: str,
) -> Tuple[Any, Dict[int, Any], Optional[Any]]:
    """Return (L, wavelet_coeffs, lowpass_coeffs) for the active backend.
 
    On GPU this expects `prepare_graph_bank_backend` to have run already; if
    the mirrors are missing it transfers them once (and, for a real bank
    object, caches them so this never repeats), because a silent per-call
    transfer of the Laplacian would be a severe performance trap.
 
    NOTE: the returned coefficient arrays are the CPU (NumPy) ones even on GPU.
    The recurrence multiplies device maps by HOST scalars `float(c_k)`, which
    avoids a device-scalar kernel launch per term and is exact (float32 ->
    float64 -> float32 round-trips are lossless). The device coefficient
    mirrors are kept on the bank for callers that want them.
    """
    if backend == "cpu":
        L = b.get("L_cheb_csr", None)
        if L is None:
            L = b["L_cheb"]
        return L, b["wavelet_coeffs"], b.get("lowpass_coeffs", None)
 
    _require_cupy()
    L = b.get("L_cheb_gpu", None)
    if L is None:
        prepare_graph_bank_backend(bank, b.get("config", None))
        L = (bank.get("L_cheb_gpu") if isinstance(bank, dict) else getattr(bank, "L_cheb_gpu", None))
        if L is None:
            raise RuntimeError(
                "backend='gpu' but the bank has no device mirror of L_cheb. Call "
                "prepare_graph_bank_backend(bank, config) once before the mock loop."
            )
    return L, b["wavelet_coeffs"], b.get("lowpass_coeffs", None)
 
 
# =============================================================================
# 3. Input map handling
# =============================================================================
 
def validate_healpix_map_shape(
    kappa_hp: np.ndarray,
    nside: Optional[int] = None,
    *,
    check_finite: bool = True,
) -> int:
    """
    Validate that the last axis of an array is a full-sky HEALPix pixel axis.
 
    Parameters
    ----------
    kappa_hp
        Single map `(n_pix,)` or stack of maps `(..., n_pix)`.
    nside
        Optional expected HEALPix NSIDE.
    check_finite
        If True, require all entries to be finite.
 
    Returns
    -------
    inferred_nside
        NSIDE inferred from the last dimension.
 
    Notes
    -----
    For a device (CuPy) input this inspects the SHAPE ONLY and skips the
    finite check: `check_finite` on a device array would cost a full
    ~12.6M-element reduction plus a stream synchronization on every statistic
    function, and the production boundary already validates the host map
    before transfer (`preprocess_input_map` -> transfer -> filter). It never
    copies a device map to host just to validate it.
    """
    on_gpu = _is_gpu_array(kappa_hp)
    if not on_gpu:
        kappa_hp = np.asarray(kappa_hp)
 
    if kappa_hp.ndim < 1:
        raise ValueError(
            f"Expected a HEALPix map with at least one dimension; got shape {kappa_hp.shape}."
        )
 
    n_pix = int(kappa_hp.shape[-1])
    try:
        inferred_nside = int(hp.npix2nside(n_pix))
    except ValueError as exc:
        raise ValueError(
            f"Invalid HEALPix pixel count n_pix={n_pix}. "
            "A full-sky HEALPix map must have n_pix = 12 * nside**2."
        ) from exc
 
    expected_npix = int(hp.nside2npix(inferred_nside))
    if n_pix != expected_npix:
        raise ValueError(
            f"Invalid full-sky HEALPix shape: got n_pix={n_pix}, "
            f"but hp.nside2npix({inferred_nside})={expected_npix}."
        )
 
    if nside is not None and inferred_nside != int(nside):
        raise ValueError(
            f"Map nside mismatch: expected nside={nside}, "
            f"got nside={inferred_nside} from n_pix={n_pix}."
        )
 
    if check_finite and not on_gpu and not np.all(np.isfinite(kappa_hp)):
        raise ValueError("Input HEALPix map contains NaN or inf values.")
 
    return inferred_nside
 
 
def ensure_healpix_nested_order(
    kappa_hp: np.ndarray,
    *,
    input_ordering: str = "RING",
    nside: Optional[int] = None,
    dtype: Any = np.float32,
) -> np.ndarray:
    """
    Return HEALPix map(s) in NESTED ordering.
 
    DeepSphere's HEALPix graph convention is normally NESTED. This function
    keeps NESTED input unchanged and converts RING input with `hp.reorder`.
 
    Parameters
    ----------
    kappa_hp
        Single map `(n_pix,)` or stack of maps `(..., n_pix)`.
    input_ordering
        Ordering of the supplied map: "RING", "R", "NESTED", or "NEST".
    nside
        Optional expected NSIDE.
    dtype
        Output dtype.
    """
    arr = np.asarray(kappa_hp, dtype=dtype)
    inferred_nside = validate_healpix_map_shape(arr, nside=nside, check_finite=False)
    n_pix = hp.nside2npix(inferred_nside)
 
    ordering = input_ordering.upper()
    if ordering in {"NESTED", "NEST"}:
        return arr.astype(dtype, copy=False)
    if ordering not in {"RING", "R"}:
        raise ValueError(
            f"Unknown input_ordering={input_ordering!r}. Expected 'RING' or 'NESTED'."
        )
 
    if arr.ndim == 1:
        return hp.reorder(arr, r2n=True).astype(dtype, copy=False)
 
    original_shape = arr.shape
    flat = arr.reshape(-1, n_pix)
    out = np.empty_like(flat, dtype=dtype)
    for i in range(flat.shape[0]):
        out[i] = hp.reorder(flat[i], r2n=True)
    return out.reshape(original_shape)
 
 
def preprocess_input_map(
    kappa_hp: np.ndarray,
    config: Optional[GraphScatConfig] = None,
    *,
    input_ordering: Optional[str] = None,
    nside: Optional[int] = None,
    to_nested: bool = True,
    mask: Optional[np.ndarray] = None,
    fill_value: Optional[float] = None,
    dtype: Optional[Any] = None,
) -> np.ndarray:
    """
    Preprocess HEALPix map(s) before graph filtering.

    This routine deliberately preserves the physical mean and amplitude of
    each kappa map. It performs no per-map mean subtraction and no standard
    deviation normalization. It only:

      1. validates the HEALPix map shape,
      2. identifies finite/valid pixels using the optional survey mask,
      3. fills masked or non-finite pixels with `fill_value`, and
      4. optionally converts RING -> NESTED ordering.

    The mask is interpreted in the same ordering as the input map.
    """
    dtype = _resolve(config, "dtype", dtype, np.float32)
    input_ordering = _resolve(config, "input_ordering", input_ordering, "RING")
    nside = _resolve(config, "nside", nside, None)
    fill_value = float(_resolve(config, "fill_value", fill_value, 0.0))

    arr = np.asarray(kappa_hp, dtype=dtype)
    inferred_nside = validate_healpix_map_shape(arr, nside=nside, check_finite=False)
    n_pix = int(hp.nside2npix(inferred_nside))

    original_shape = arr.shape
    maps = arr.reshape(1, n_pix).copy() if arr.ndim == 1 else arr.reshape(-1, n_pix).copy()

    finite = np.isfinite(maps)
    if mask is not None:
        mask = np.asarray(mask).astype(bool)
        if mask.shape != (n_pix,):
            raise ValueError(f"mask must have shape ({n_pix},), got {mask.shape}.")
        valid = finite & mask[None, :]
    else:
        valid = finite

    for i in range(maps.shape[0]):
        valid_i = valid[i]
        if not np.any(valid_i):
            raise ValueError(f"Map {i} has no valid pixels after masking / finite checks.")

        # Preserve the original kappa values on valid pixels. Only masked or
        # non-finite pixels are replaced.
        maps[i, ~valid_i] = fill_value

    maps = maps.reshape(original_shape).astype(dtype, copy=False)

    if to_nested:
        maps = ensure_healpix_nested_order(
            maps,
            input_ordering=input_ordering,
            nside=inferred_nside,
            dtype=dtype,
        )

    validate_healpix_map_shape(maps, nside=inferred_nside, check_finite=True)
    return maps
 
 
def load_healpix_one_map(
    kappa_dict: Dict[Any, Dict[str, str]],
    tomo_bins: Optional[Sequence[Any]] = None,
    config: Optional[GraphScatConfig] = None,
    *,
    dtype: Optional[Any] = None,
    nside: Optional[int] = None,
    input_ordering: Optional[str] = None,
    to_nested: bool = True,
    preprocess: bool = False,
    mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Load HEALPix E-mode kappa maps from the DES preprocessing dictionary.
 
    Parameters
    ----------
    kappa_dict
        Dictionary returned by the preprocessing step. Expected structure:
        `kappa_dict[tomo]["E"] -> path_to_healpix_E_map`.
    tomo_bins
        Tomographic bins to load. If None, use sorted `kappa_dict.keys()`.
    config
        Optional graph-scattering config. Used for dtype, nside, and ordering.
    preprocess
        If True, apply mask/fill handling via `preprocess_input_map` while
        preserving the map mean and amplitude. If False, only validate and
        optionally convert RING -> NESTED.
 
    Returns
    -------
    kappa_hp
        Array with shape `(n_tomo, n_pix)`, ordered according to `tomo_bins`.
    """
    dtype = _resolve(config, "dtype", dtype, np.float32)
    nside = _resolve(config, "nside", nside, None)
    input_ordering = _resolve(config, "input_ordering", input_ordering, "RING")
 
    if tomo_bins is None:
        tomo_bins = sorted(kappa_dict.keys())
 
    maps = []
    for tomo in tomo_bins:
        if tomo not in kappa_dict:
            raise KeyError(f"Tomographic bin {tomo} not found in kappa_dict.")
        if "E" not in kappa_dict[tomo]:
            raise KeyError(f"kappa_dict[{tomo!r}] does not contain key 'E'.")
 
        path = kappa_dict[tomo]["E"]
        this_kappa = np.asarray(np.load(path, allow_pickle=True), dtype=dtype)
        validate_healpix_map_shape(this_kappa, nside=nside, check_finite=False)
        maps.append(this_kappa)
 
    kappa_hp = np.stack(maps, axis=0)
    validate_healpix_map_shape(kappa_hp, nside=nside, check_finite=False)
 
    if preprocess:
        return preprocess_input_map(
            kappa_hp,
            config=config,
            input_ordering=input_ordering,
            nside=nside,
            to_nested=to_nested,
            mask=mask,
            dtype=dtype,
        )
 
    if to_nested:
        kappa_hp = ensure_healpix_nested_order(
            kappa_hp,
            input_ordering=input_ordering,
            nside=nside,
            dtype=dtype,
        )
 
    validate_healpix_map_shape(kappa_hp, nside=nside, check_finite=True)
    return kappa_hp.astype(dtype, copy=False)
 
 
# =============================================================================
# 4. DeepSphere graph wrappers
# =============================================================================
 
def build_graph_laplacian(
    config: Optional[GraphScatConfig] = None,
    *,
    nside: Optional[int] = None,
    nest: Optional[bool] = None,
    lap_type: Optional[str] = None,
    indexes: Optional[Any] = None,
    dtype: Optional[Any] = None,
    use_4: Optional[bool] = None,
    std: Optional[float] = None,
    full: Optional[bool] = None,
) -> sparse.csr_matrix:
    """
    Build the raw HEALPix graph Laplacian using DeepSphere utilities.
 
    Explicit keyword arguments override config values. The returned matrix is
    the raw graph Laplacian, not the Chebyshev-rescaled matrix.
    """
    nside = _resolve(config, "nside", nside, None)
    nest = bool(_resolve(config, "nest", nest, True))
    lap_type = _resolve(config, "lap_type", lap_type, "normalized")
    indexes = _resolve(config, "indexes", indexes, None)
    dtype = _resolve(config, "dtype", dtype, np.float32)
    use_4 = bool(_resolve(config, "use_4", use_4, False))
    std = _resolve(config, "std", std, None)
    full = bool(_resolve(config, "full", full, False))
 
    if nside is None:
        raise ValueError("nside must be provided, either in config or as a keyword.")
    if lap_type not in {"normalized", "combinatorial"}:
        raise ValueError("lap_type must be 'normalized' or 'combinatorial'.")
    if not nest:
        raise NotImplementedError(
            "The explicit HEALPix weight-matrix graph requires nest=True."
        )
 
    L_raw = ds_utils.healpix_laplacian(
        nside=int(nside),
        nest=nest,
        lap_type=lap_type,
        indexes=indexes,
        dtype=dtype,
        use_4=use_4,
        std=std,
        full=full,
        new=False,
    )
    return L_raw.tocsr().astype(dtype)
 
 
def build_rescaled_laplacian_with_lmax(
    L_raw: sparse.spmatrix,
    *,
    lmax: Optional[float] = None,
    lmax_safety: float = 1.02,
    scale: float = 1.0,
    dtype: Any = np.float32,
) -> Tuple[sparse.coo_matrix, float]:
    """
    Rescale a raw graph Laplacian for Chebyshev filtering.
 
    The rescaled matrix has eigenvalues approximately in [-scale, scale].
    The returned `lmax` is the physical graph-laplacian maximum eigenvalue used
    to map Chebyshev coordinates back to lambda:
 
        lambda = 0.5 * lmax * (x + 1).
    """
    if not sparse.issparse(L_raw):
        L_raw = sparse.csr_matrix(L_raw, dtype=dtype)
    else:
        L_raw = L_raw.tocsr().astype(dtype)
 
    if lmax is None:
        eval_max = sparse_linalg.eigsh(
            L_raw,
            k=1,
            which="LM",
            return_eigenvectors=False,
        )[0]
        lmax = float(lmax_safety * eval_max)
    else:
        lmax = float(lmax)
 
    if not np.isfinite(lmax) or lmax <= 0:
        raise ValueError(f"lmax must be positive and finite; got {lmax}.")
 
    # ds_utils.rescale_L mutates its input, so pass a copy.
    L_cheb = ds_utils.rescale_L(L_raw.copy(), lmax=lmax, scale=scale).tocoo()
    return L_cheb.astype(dtype), lmax
 
 
def _chebyshev_coefficients_for_filter(
    fn,
    *,
    K: int,
    lmax: float,
    dtype: Any = np.float32,
    n_quad: Optional[int] = None,
) -> np.ndarray:
    """
    Compute Chebyshev coefficients for h(lambda) on lambda in [0, lmax].
 
    The Chebyshev expansion is represented as
 
        h(lambda(x)) ~= c_0 T_0(x) + sum_{k=1}^K c_k T_k(x),
 
    where lambda(x) = 0.5 * lmax * (x + 1).
    """
    if K < 0:
        raise ValueError(f"K must be non-negative; got {K}.")
    if n_quad is None:
        n_quad = max(200, 4 * (K + 1))
 
    m = np.arange(n_quad)
    theta = np.pi * (m + 0.5) / n_quad
    x = np.cos(theta)
    lam = 0.5 * lmax * (x + 1.0)
    y = fn(lam)
 
    coeffs = np.empty(K + 1, dtype=dtype)
    coeffs[0] = np.mean(y)
    for k in range(1, K + 1):
        coeffs[k] = 2.0 * np.mean(y * np.cos(k * theta))
    return coeffs
 
 
def resolve_cheb_order(value: Union[int, Sequence[int], str]) -> Union[int, List[int]]:
    """
    Resolve a `GraphScatConfig.cheb_order` value into a plain int or list[int].
 
    Accepts:
      - an int (or numpy integer), returned as-is;
      - a list/tuple/ndarray of ints, returned as a list of ints (see
        `_resolve_cheb_orders` for the required length: n_scales + 1,
        ordered [psi_j0, ..., psi_jN, lowpass], when include_lowpass=True;
        n_scales with no trailing lowpass entry otherwise);
      - a string that parses as an int, e.g. "30";
      - a string path to a .npy file holding that same int or per-scale
        array, loaded and returned as an int or list of ints.
    """
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (list, tuple, np.ndarray)):
        return [int(v) for v in value]
 
    text = str(value)
    try:
        return int(text)
    except ValueError:
        pass
 
    path = Path(text)
    if not path.is_file():
        raise ValueError(
            f"cheb_order value {text!r} is neither an integer, a list of "
            "integers, nor an existing .npy file path."
        )
    arr = np.atleast_1d(np.load(path))
    if arr.size == 1:
        return int(arr[0])
    return [int(v) for v in arr]
 
 
def _resolve_cheb_orders(
    cheb_order: Union[int, Sequence[int]],
    scale_keys: Sequence[int],
    *,
    include_lowpass: bool,
) -> Tuple[Dict[int, int], Optional[int]]:
    """
    Resolve `cheb_order` into a per-scale Chebyshev truncation order.
 
    `cheb_order` may be a single non-negative int, broadcast to every wavelet
    scale (and the lowpass filter, if present), or a sequence of non-negative
    ints ordered as `[psi_j0, psi_j1, ..., psi_jN, lowpass]` -- one entry per
    wavelet scale in ascending `j` order, plus ALWAYS a trailing lowpass
    entry when `include_lowpass` is True (so the sequence's length is always
    `n_scales + 1`), or exactly `n_scales` entries with no trailing lowpass
    entry when `include_lowpass` is False.
    """
    scale_keys = sorted(scale_keys)
    n_scales = len(scale_keys)
 
    if isinstance(cheb_order, (int, np.integer)):
        order = int(cheb_order)
        if order < 0:
            raise ValueError(f"cheb_order must be non-negative; got {order}.")
        order_by_j = {j: order for j in scale_keys}
        lowpass_order = order if include_lowpass else None
        return order_by_j, lowpass_order
 
    orders = [int(k) for k in cheb_order]
    for k in orders:
        if k < 0:
            raise ValueError(f"cheb_order entries must be non-negative; got {k}.")
 
    expected = n_scales + 1 if include_lowpass else n_scales
    if len(orders) != expected:
        raise ValueError(
            f"cheb_order list has length {len(orders)}, expected {expected} "
            f"([psi_j for j in {scale_keys}]"
            + (" + [lowpass])" if include_lowpass else "], include_lowpass=False)")
        )
 
    if include_lowpass:
        order_by_j = dict(zip(scale_keys, orders[:-1]))
        lowpass_order = orders[-1]
    else:
        order_by_j = dict(zip(scale_keys, orders))
        lowpass_order = None
 
    return order_by_j, lowpass_order
 
 
def make_gaussian_lambda_filter_functions(
    config: Optional[Any] = None,
    *,
    bank_lmax: float,
) -> Dict[str, Any]:
    """
    Build a fixed Gaussian-in-lambda graph wavelet bank.
 
    Band j is a difference-of-Gaussians profile centred at
    `xi_j = gauss_xi0 * bank_lmax / gauss_base**j`, with width
    `sigma_j = gauss_width_ratio * xi_j`, DC-corrected so psi_j(0) == 0:
 
        psi_j(lambda) = exp(-(lambda - xi_j)^2 / (2 sigma_j^2))
                        - dc_j * exp(-lambda^2 / (2 sigma_j^2)),
        dc_j = exp(-xi_j^2 / (2 sigma_j^2)),
        phi(lambda)   = exp(-lambda^2 / (2 sigma_{J-1}^2)),
 
    for j = 0 .. J-1 with J = J_max - J_min + 1. Bands are placed as
    fractions of the graph spectral radius `bank_lmax`, so unlike the ported
    s2scat filters this requires no ell<->lambda calibration. Returns the
    same shape as the other filter-function builders in this module:
        {"wavelets": {j: callable}, "lowpass": callable, "scales": {j: float}}
    keyed by j = J_min .. J_max, ready for make_fixed_graph_filter_bank's
    Chebyshev-coefficient loop.
    """
    J_min = int(_cfg(config, "J_min", 0))
    J_max = int(_cfg(config, "J_max", 5))
    if J_max < J_min:
        raise ValueError(f"Expected J_max >= J_min, got J_min={J_min}, J_max={J_max}.")
    n_scales = J_max - J_min + 1
 
    base = float(_cfg(config, "gauss_base", 2.0))
    width_ratio = float(_cfg(config, "gauss_width_ratio", 0.60))
    xi0 = float(_cfg(config, "gauss_xi0", 0.85))
    if base <= 1.0:
        raise ValueError(f"gauss_base must be > 1, got {base}.")
    if width_ratio <= 0.0:
        raise ValueError(f"gauss_width_ratio must be positive, got {width_ratio}.")
    if xi0 <= 0.0:
        raise ValueError(f"gauss_xi0 must be positive, got {xi0}.")
 
    xi = np.array(
        [xi0 * bank_lmax / base ** j for j in range(n_scales)], dtype=np.float64
    )
    sigma = width_ratio * xi
 
    def band(xi_j: float, sigma_j: float) -> Callable[[np.ndarray], np.ndarray]:
        dc = np.exp(-xi_j ** 2 / (2.0 * sigma_j ** 2))
 
        def profile(lam: np.ndarray) -> np.ndarray:
            lam = np.asarray(lam, dtype=np.float64)
            return np.exp(-(lam - xi_j) ** 2 / (2.0 * sigma_j ** 2)) - dc * np.exp(
                -lam ** 2 / (2.0 * sigma_j ** 2)
            )
 
        return profile
 
    def low(sigma_j: float) -> Callable[[np.ndarray], np.ndarray]:
        def profile(lam: np.ndarray) -> np.ndarray:
            lam = np.asarray(lam, dtype=np.float64)
            return np.exp(-lam ** 2 / (2.0 * sigma_j ** 2))
 
        return profile
 
    scale_keys = list(range(J_min, J_max + 1))
    wavelets = {
        j: band(xi[idx], sigma[idx]) for idx, j in enumerate(scale_keys)
    }
    scales = {j: float(xi[idx]) for idx, j in enumerate(scale_keys)}
    lowpass = low(sigma[-1])
 
    return {"wavelets": wavelets, "lowpass": lowpass, "scales": scales}
 
 
def make_fixed_graph_filter_bank(
    config: GraphScatConfig,
    *,
    L_raw: Optional[sparse.spmatrix] = None,
    L_cheb: Optional[sparse.spmatrix] = None,
    lmax: Optional[float] = None,
    indexes: Optional[Any] = None,
) -> FixedGraphScatBank:
    """
    Build the DeepSphere graph Laplacian and fixed Gaussian-in-lambda
    wavelet bank (see `make_gaussian_lambda_filter_functions`). No trainable
    DeepSphere CNN filters are used.
 
    Construction is ALWAYS on CPU (graph build, `eigsh` lmax estimate,
    rescaling, spectral profiles, Chebyshev coefficients, CSR caching),
    regardless of `config.backend`. The GPU mirrors are added by a separate,
    explicit step so the transfer cost shows up on its own in the log:
 
        bank = make_fixed_graph_filter_bank(config)
        bank = prepare_graph_bank_backend(bank, config)
    """
    dtype = _cfg(config, "dtype", np.float32)
    cheb_order = resolve_cheb_order(_cfg(config, "cheb_order", 30))
    include_lowpass = bool(_cfg(config, "include_lowpass", True))
    lmax_safety = float(_cfg(config, "lmax_safety", 1.02))
    cheb_scale = float(_cfg(config, "cheb_scale", 1.0))
    n_quad = _cfg(config, "cheb_n_quad", None)
 
    if L_raw is None:
        L_raw = build_graph_laplacian(
            config,
            indexes=indexes if indexes is not None else _cfg(config, "indexes", None),
        )
    else:
        L_raw = L_raw.tocsr().astype(dtype)
 
    if L_cheb is None or lmax is None:
        L_cheb, lmax = build_rescaled_laplacian_with_lmax(
            L_raw,
            lmax=lmax,
            lmax_safety=lmax_safety,
            scale=cheb_scale,
            dtype=dtype,
        )
    else:
        L_cheb = L_cheb.tocoo().astype(dtype)
        lmax = float(lmax)
 
    filters = make_gaussian_lambda_filter_functions(config, bank_lmax=lmax)
    wavelets = filters["wavelets"]
    lowpass = filters["lowpass"] if include_lowpass else None
    scales = filters["scales"]
    scale_keys = sorted(wavelets.keys())
 
    order_by_j, lowpass_order = _resolve_cheb_orders(
        cheb_order,
        scale_keys,
        include_lowpass=include_lowpass,
    )
 
    wavelet_coeffs: Dict[int, np.ndarray] = {}
    for j in scale_keys:
        wavelet_coeffs[j] = _chebyshev_coefficients_for_filter(
            wavelets[j],
            K=order_by_j[j],
            lmax=lmax,
            dtype=dtype,
            n_quad=n_quad,
        )
 
    if include_lowpass and lowpass is not None:
        lowpass_coeffs = _chebyshev_coefficients_for_filter(
            lowpass,
            K=lowpass_order,
            lmax=lmax,
            dtype=dtype,
            n_quad=n_quad,
        )
    else:
        lowpass_coeffs = None
 
    return FixedGraphScatBank(
        config=config,
        L_raw=L_raw.tocsr(),
        L_cheb=L_cheb.tocoo(),
        lmax=float(lmax),
        wavelet_coeffs=wavelet_coeffs,
        lowpass_coeffs=lowpass_coeffs,
        scales=scales,
        L_cheb_csr=L_cheb.tocsr().astype(dtype),
    )
 
 
# =============================================================================
# 5. Spectral wavelet definitions
# =============================================================================
 
def diffusion_wavelet_profile(t0: float, t1: float) -> Callable[[np.ndarray], np.ndarray]:
    """
    Return a diffusion band-pass graph-wavelet profile.
 
    The profile is defined on raw graph-Laplacian eigenvalues lambda >= 0 as
 
        psi(lambda) = exp(-t0 lambda) - exp(-t1 lambda),
 
    with t1 > t0. Larger t probes smoother / lower-frequency graph modes.
 
    Parameters
    ----------
    t0, t1
        Diffusion times. Require 0 < t0 < t1.
 
    Returns
    -------
    profile
        Callable mapping lambda arrays to filter response arrays.
    """
    t0 = float(t0)
    t1 = float(t1)
    if not np.isfinite(t0) or not np.isfinite(t1):
        raise ValueError(f"Diffusion times must be finite; got t0={t0}, t1={t1}.")
    if t0 <= 0 or t1 <= 0:
        raise ValueError(f"Diffusion times must be positive; got t0={t0}, t1={t1}.")
    if t1 <= t0:
        raise ValueError(f"Expected t1 > t0 for band-pass wavelet; got t0={t0}, t1={t1}.")
 
    def profile(lam: np.ndarray) -> np.ndarray:
        lam = np.asarray(lam)
        return np.exp(-t0 * lam) - np.exp(-t1 * lam)
 
    return profile
 
 
def diffusion_lowpass_profile(t: float) -> Callable[[np.ndarray], np.ndarray]:
    """
    Return a diffusion low-pass profile.
 
    The profile is defined on raw graph-Laplacian eigenvalues lambda >= 0 as
 
        phi(lambda) = exp(-t lambda).
    """
    t = float(t)
    if not np.isfinite(t) or t <= 0:
        raise ValueError(f"Low-pass diffusion time must be positive and finite; got t={t}.")
 
    def profile(lam: np.ndarray) -> np.ndarray:
        lam = np.asarray(lam)
        return np.exp(-t * lam)
 
    return profile
 
 
def make_wavelet_scales(
    config: Optional[GraphScatConfig] = None,
    *,
    J_min: Optional[int] = None,
    J_max: Optional[int] = None,
    wavelet_base: Optional[float] = None,
) -> Dict[int, float]:
    """
    Make the diffusion-time dictionary used by the graph wavelet bank.
 
    Returns times for j = J_min, ..., J_max + 1 because each band-pass wavelet
    psi_j uses the pair (t_j, t_{j+1}). The low-pass uses t_{J_max+1}.
    """
    J_min = int(_resolve(config, "J_min", J_min, 0))
    J_max = int(_resolve(config, "J_max", J_max, 5))
    wavelet_base = float(_resolve(config, "wavelet_base", wavelet_base, 2.0))
 
    if J_max < J_min:
        raise ValueError(f"Expected J_max >= J_min, got J_min={J_min}, J_max={J_max}.")
    if wavelet_base <= 1.0:
        raise ValueError(f"wavelet_base must be > 1, got {wavelet_base}.")
 
    return {j: wavelet_base ** j for j in range(J_min, J_max + 2)}
 
 
def make_spectral_filter_functions(
    config: Optional[GraphScatConfig] = None,
    *,
    J_min: Optional[int] = None,
    J_max: Optional[int] = None,
    wavelet_base: Optional[float] = None,
    include_lowpass: Optional[bool] = None,
) -> Dict[str, Any]:
    """
    Construct fixed spectral graph filter profiles.
 
    Returns
    -------
    filters
        Dictionary with keys:
            "wavelets" : dict mapping j -> callable psi_j(lambda)
            "lowpass"  : callable phi(lambda), or None
            "scales"   : dict mapping j -> diffusion time t_j
    """
    J_min = int(_resolve(config, "J_min", J_min, 0))
    J_max = int(_resolve(config, "J_max", J_max, 5))
    include_lowpass = bool(_resolve(config, "include_lowpass", include_lowpass, True))
 
    scales = make_wavelet_scales(
        config,
        J_min=J_min,
        J_max=J_max,
        wavelet_base=wavelet_base,
    )
 
    wavelets: Dict[int, Callable[[np.ndarray], np.ndarray]] = {}
    for j in range(J_min, J_max + 1):
        wavelets[j] = diffusion_wavelet_profile(scales[j], scales[j + 1])
 
    lowpass = diffusion_lowpass_profile(scales[J_max + 1]) if include_lowpass else None
    return {"wavelets": wavelets, "lowpass": lowpass, "scales": scales}
 
 
def chebyshev_coefficients(
    fn: Callable[[np.ndarray], np.ndarray],
    *,
    K: int,
    lmax: float,
    dtype: Any = np.float32,
    n_quad: Optional[int] = None,
) -> np.ndarray:
    """
    Compute Chebyshev coefficients for a spectral profile h(lambda).
 
    The graph filtering recurrence is applied to the rescaled Laplacian whose
    eigenvalues live approximately in [-1, 1]. Therefore the spectral profile
    h(lambda) is sampled through
 
        lambda(x) = 0.5 * lmax * (x + 1),    x in [-1, 1].
 
    The returned vector has length K + 1 and is meant to be used as
 
        h(L) f ~= sum_{k=0}^K coeffs[k] T_k(L_cheb) f.
    """
    return _chebyshev_coefficients_for_filter(
        fn,
        K=int(K),
        lmax=float(lmax),
        dtype=dtype,
        n_quad=n_quad,
    )
 
 
def make_chebyshev_filter_coefficients(
    spectral_filters: Dict[str, Any],
    *,
    K: int,
    lmax: float,
    dtype: Any = np.float32,
    n_quad: Optional[int] = None,
) -> Tuple[Dict[int, np.ndarray], Optional[np.ndarray]]:
    """
    Convert spectral wavelet/low-pass profiles to Chebyshev coefficients.
 
    Parameters
    ----------
    spectral_filters
        Output of `make_spectral_filter_functions`.
    K
        Maximum Chebyshev polynomial degree.
    lmax
        Raw graph-Laplacian maximum eigenvalue used for the lambda mapping.
 
    Returns
    -------
    wavelet_coeffs, lowpass_coeffs
        Wavelet coefficients keyed by scale j, and optional low-pass coeffs.
    """
    if "wavelets" not in spectral_filters:
        raise KeyError("spectral_filters must contain key 'wavelets'.")
 
    wavelet_coeffs: Dict[int, np.ndarray] = {}
    for j in sorted(spectral_filters["wavelets"].keys()):
        wavelet_coeffs[j] = chebyshev_coefficients(
            spectral_filters["wavelets"][j],
            K=K,
            lmax=lmax,
            dtype=dtype,
            n_quad=n_quad,
        )
 
    lowpass_fn = spectral_filters.get("lowpass", None)
    lowpass_coeffs = None
    if lowpass_fn is not None:
        lowpass_coeffs = chebyshev_coefficients(
            lowpass_fn,
            K=K,
            lmax=lmax,
            dtype=dtype,
            n_quad=n_quad,
        )
 
    return wavelet_coeffs, lowpass_coeffs
 
 
# =============================================================================
# 6. Fixed graph filtering
# =============================================================================
 
def _as_bank_dict(bank: Any) -> Dict[str, Any]:
    """Return a dict-like view of a FixedGraphScatBank or compatible dict."""
    if isinstance(bank, dict):
        # Dict-style banks (e.g. from older callers/tests) may not carry a
        # cached CSR matrix; fall back to None so callers convert on demand.
        bank.setdefault("L_cheb_csr", None)
        for _key in ("L_cheb_gpu", "wavelet_coeffs_gpu", "lowpass_coeffs_gpu", "gpu_device"):
            bank.setdefault(_key, None)
        return bank
    return {
        "config": getattr(bank, "config"),
        "L_raw": getattr(bank, "L_raw"),
        "L_cheb": getattr(bank, "L_cheb"),
        "lmax": getattr(bank, "lmax"),
        "wavelet_coeffs": getattr(bank, "wavelet_coeffs"),
        "lowpass_coeffs": getattr(bank, "lowpass_coeffs"),
        "scales": getattr(bank, "scales"),
        "L_cheb_csr": getattr(bank, "L_cheb_csr", None),
        "L_cheb_gpu": getattr(bank, "L_cheb_gpu", None),
        "wavelet_coeffs_gpu": getattr(bank, "wavelet_coeffs_gpu", None),
        "lowpass_coeffs_gpu": getattr(bank, "lowpass_coeffs_gpu", None),
        "gpu_device": getattr(bank, "gpu_device", None),
    }
 
 
def _prepare_cheb_operator(
    L_cheb: Any,
    *,
    dtype: Any,
    backend: str,
) -> Any:
    """Return the sparse operator in the right format/dtype for `backend`.
 
    The fast path is a no-op: `bank.L_cheb_csr` (CPU) or `bank.L_cheb_gpu`
    (GPU) is already CSR in the right dtype, so no conversion copy happens.
    Anything else is converted here and the cost is charged to `convert_time`.
    """
    _t0 = time.perf_counter()
    if backend == "gpu":
        _require_cupy()
        if _cusparse.isspmatrix_csr(L_cheb) and L_cheb.dtype == np.dtype(dtype):
            L = L_cheb
        elif _cusparse.issparse(L_cheb):
            L = L_cheb.tocsr().astype(dtype)
        elif sparse.issparse(L_cheb):
            # A host matrix reached a GPU kernel: convert, but this should
            # only ever happen in ad-hoc/diagnostic use, never in the mock
            # loop (see prepare_graph_bank_backend).
            L = _cusparse.csr_matrix(L_cheb.tocsr().astype(dtype))
        else:
            L = _cusparse.csr_matrix(_cp.asarray(L_cheb, dtype=dtype))
    else:
        if sparse.isspmatrix_csr(L_cheb) and L_cheb.dtype == np.dtype(dtype):
            # Already the right format/dtype (e.g. bank.L_cheb_csr) -- reuse
            # as-is instead of paying for another tocsr()+astype() copy on
            # every call.
            L = L_cheb
        elif not sparse.issparse(L_cheb):
            L = sparse.csr_matrix(L_cheb, dtype=dtype)
        else:
            L = L_cheb.tocsr().astype(dtype)
    _CHEB_PROFILE["convert_time"] += time.perf_counter() - _t0
    return L
 
 
def _prepare_cheb_input(
    x: Any,
    L: Any,
    *,
    dtype: Any,
    backend: str,
) -> Tuple[Any, Tuple[int, ...]]:
    """Validate `x` and return `(T0, original_shape)` with T0 as (n_pix, n_signal).
 
    NOTE on the layout: `flat.T` is a *view* -- for n_signal > 1 it's
    contiguous along the signal axis but strided by n_pix*itemsize along the
    shared graph-node axis. SciPy's CSR sparse-dense matmul gathers RHS rows
    (one value per signal, per nonzero) during the multiply, so that view
    forces a scattered, non-cache-friendly read pattern, and the penalty grows
    with graph size rather than shrinking (benchmarked at n=2e6 vs n=6e6
    nodes). Making T0 a genuine (n_pix, n_signal) contiguous copy up front is a
    one-time O(n_pix * n_signal) cost, negligible next to `cheb_order`
    repeated sparse matmuls. cuSPARSE SpMM prefers the same layout, and using
    one layout for both backends keeps the CPU/GPU control flow identical,
    which is what makes them comparable coefficient-by-coefficient.
    """
    xp = _cp if backend == "gpu" else np
    arr = _asarray_backend(x, dtype, backend=backend)
    if arr.ndim < 1:
        raise ValueError(f"x must have at least one dimension, got shape {arr.shape}.")
 
    n_pix = arr.shape[-1]
    if L.shape != (n_pix, n_pix):
        raise ValueError(
            f"L_cheb shape {L.shape} is incompatible with signal last axis n_pix={n_pix}."
        )
 
    original_shape = arr.shape
    flat = arr.reshape(-1, n_pix)                # n_signal x n_pix
    return xp.ascontiguousarray(flat.T), original_shape   # n_pix x n_signal
 
 
def _validate_cheb_coeffs(coeffs: Any, *, dtype: Any) -> np.ndarray:
    """Return the coefficient vector as a 1-D host float array.
 
    Coefficients stay on the HOST even for the GPU path: the recurrence
    multiplies device maps by host scalars `coeffs[k]`, which avoids one
    device-scalar kernel launch per term and is numerically exact. The device
    mirrors on the bank exist for callers that want them, not for this.
    """
    arr = np.asarray(_to_cpu(coeffs), dtype=dtype)
    if arr.ndim != 1:
        raise ValueError(f"coeffs must be one-dimensional, got shape {arr.shape}.")
    if arr.size == 0:
        raise ValueError("coeffs must contain at least c_0.")
    return arr
 
 
def _cheb_recurrence_single(
    T0: Any,
    L: Any,
    coeffs: np.ndarray,
    *,
    backend: str,
) -> Any:
    """Evaluate one filter: out = sum_k coeffs[k] T_k(L) T0.
 
    Identical control flow and accumulation order on CPU and GPU:
 
        T_0 = x,  T_1 = L x,  T_k = 2 L T_{k-1} - T_{k-2}.
    """
    out = coeffs[0] * T0
 
    if coeffs.size < 2:
        return out
 
    on_gpu = backend == "gpu"
    sync_each = on_gpu and _PROFILE_ENABLED and _GPU_SYNC_EACH_MATVEC
    _t_block = time.perf_counter()
 
    T1 = L @ T0
    if sync_each:
        _cp.cuda.get_current_stream().synchronize()
        _CHEB_PROFILE["matmul_time"] += time.perf_counter() - _t_block
        _t_acc = time.perf_counter()
    out += coeffs[1] * T1
    _CHEB_PROFILE["n_matvecs"] += 1
    if sync_each:
        _cp.cuda.get_current_stream().synchronize()
        _CHEB_PROFILE["accum_time"] += time.perf_counter() - _t_acc
 
    for k in range(2, coeffs.size):
        if sync_each:
            _t_mm = time.perf_counter()
        # T2 = 2*L@T1 - T0, computed in-place to avoid allocating extra
        # (n_pix, n_signal) temporaries beyond the sparse matmul's own output
        # -- this array can be ~500MB+ for batched multi-column input, so
        # cutting 3 of the 4 temporaries per iteration matters.
        T2 = L @ T1
        if sync_each:
            _cp.cuda.get_current_stream().synchronize()
            _CHEB_PROFILE["matmul_time"] += time.perf_counter() - _t_mm
            _t_acc = time.perf_counter()
        T2 *= 2.0
        T2 -= T0
        out += coeffs[k] * T2
        T0, T1 = T1, T2
        _CHEB_PROFILE["n_matvecs"] += 1
        if sync_each:
            _cp.cuda.get_current_stream().synchronize()
            _CHEB_PROFILE["accum_time"] += time.perf_counter() - _t_acc
 
    if not sync_each and _PROFILE_ENABLED:
        if on_gpu:
            _cp.cuda.get_current_stream().synchronize()
        _CHEB_PROFILE["matmul_time"] += time.perf_counter() - _t_block
    return out
 
 
def _cheb_recurrence_shared(
    T0: Any,
    L: Any,
    coeffs_by_filter: Dict[Any, np.ndarray],
    *,
    backend: str,
) -> Dict[Any, Any]:
    """Evaluate MANY filters from ONE Chebyshev basis sweep.
 
    All filters in a bank are polynomials in the same matrix L applied to the
    same input x, so the basis {T_k(L) x} need only be generated once:
 
        h_f(L) x ~= sum_{k=0}^{K_f} c^{(f)}_k T_k(L) x,
        T_0 = x,  T_1 = L x,  T_k = 2 L T_{k-1} - T_{k-2},
        n_matvecs = K_max = max_f K_f      (instead of sum_f K_f).
 
    `L @ T1` happens exactly ONCE per Chebyshev degree k regardless of how
    many filters use that degree; the only extra work is the per-filter
    accumulation `out[f] += c_k T_k`, which is a streaming O(n_pix) AXPY and
    far cheaper than re-reading the ~100M-nonzero Laplacian for another
    matvec.
 
    The sweep is STREAMING: only (T_prev, T_cur, T_next) plus the output maps
    are resident, so recurrence memory is O(n_pix), not O(K_max n_pix). This
    matters most on GPU, where K_max=55 retained maps would be ~2.6 GiB at
    nside=1024.
 
    Per-filter accumulation runs in ascending k, exactly as the single-filter
    kernel does, so on CPU the outputs are bit-for-bit identical to
    `shared_recurrence=False`.
    """
    if len(coeffs_by_filter) == 0:
        return {}
 
    names = list(coeffs_by_filter.keys())
    coeffs = {name: coeffs_by_filter[name] for name in names}
    Kmax = max(int(c.size) - 1 for c in coeffs.values())
 
    out = {name: coeffs[name][0] * T0 for name in names}
 
    _CHEB_PROFILE["n_passes"] += 1
    _CHEB_PROFILE["n_filters"] += len(names)
 
    if Kmax == 0:
        return out
 
    on_gpu = backend == "gpu"
    sync_each = on_gpu and _PROFILE_ENABLED and _GPU_SYNC_EACH_MATVEC
    _t_block = time.perf_counter()
 
    T1 = L @ T0
    if sync_each:
        _cp.cuda.get_current_stream().synchronize()
        _CHEB_PROFILE["matmul_time"] += time.perf_counter() - _t_block
        _t_acc = time.perf_counter()
    for name in names:
        if coeffs[name].size > 1:
            out[name] += coeffs[name][1] * T1
    _CHEB_PROFILE["n_matvecs"] += 1
    if sync_each:
        _cp.cuda.get_current_stream().synchronize()
        _CHEB_PROFILE["accum_time"] += time.perf_counter() - _t_acc
 
    for k in range(2, Kmax + 1):
        if sync_each:
            _t_mm = time.perf_counter()
        T2 = L @ T1
        if sync_each:
            _cp.cuda.get_current_stream().synchronize()
            _CHEB_PROFILE["matmul_time"] += time.perf_counter() - _t_mm
            _t_acc = time.perf_counter()
        T2 *= 2.0
        T2 -= T0
        for name in names:
            if k < coeffs[name].size:
                out[name] += coeffs[name][k] * T2
        T0, T1 = T1, T2
        _CHEB_PROFILE["n_matvecs"] += 1
        if sync_each:
            _cp.cuda.get_current_stream().synchronize()
            _CHEB_PROFILE["accum_time"] += time.perf_counter() - _t_acc
 
    if not sync_each and _PROFILE_ENABLED:
        if on_gpu:
            _cp.cuda.get_current_stream().synchronize()
        _CHEB_PROFILE["matmul_time"] += time.perf_counter() - _t_block
    return out
 
 
def _apply_chebyshev_filter_cpu(
    x: np.ndarray,
    L_cheb: sparse.spmatrix,
    coeffs: np.ndarray,
    *,
    dtype: Any = np.float32,
) -> np.ndarray:
    """NumPy + SciPy CSR single-filter kernel (the reference implementation)."""
    L = _prepare_cheb_operator(L_cheb, dtype=dtype, backend="cpu")
    _CHEB_PROFILE["n_calls"] += 1
    c = _validate_cheb_coeffs(coeffs, dtype=dtype)
    T0, original_shape = _prepare_cheb_input(x, L, dtype=dtype, backend="cpu")
    out = _cheb_recurrence_single(T0, L, c, backend="cpu")
    return np.asarray(out.T).reshape(original_shape).astype(dtype, copy=False)
 
 
def _apply_chebyshev_filter_gpu(
    x: Any,
    L_cheb: Any,
    coeffs: Any,
    *,
    dtype: Any = np.float32,
) -> Any:
    """CuPy + cuSPARSE CSR single-filter kernel; same recurrence as the CPU one.
 
    Returns a CuPy array. Nothing is copied back to host here.
    """
    _require_cupy()
    L = _prepare_cheb_operator(L_cheb, dtype=dtype, backend="gpu")
    _CHEB_PROFILE["n_calls"] += 1
    c = _validate_cheb_coeffs(coeffs, dtype=dtype)
    T0, original_shape = _prepare_cheb_input(x, L, dtype=dtype, backend="gpu")
    out = _cheb_recurrence_single(T0, L, c, backend="gpu")
    return out.T.reshape(original_shape).astype(dtype, copy=False)
 
 
def apply_chebyshev_filter(
    x: Any,
    L_cheb: Any,
    coeffs: Any,
    *,
    dtype: Any = np.float32,
    backend: Optional[str] = None,
    config: Optional[Any] = None,
) -> Any:
    """
    Apply a fixed Chebyshev graph filter to one map or a stack of maps.
 
    Public entry point and backend dispatcher. The backend is resolved from the
    explicit `backend` argument, then `config.backend`, then the type of
    `L_cheb`/`x` (a device operator or device signal implies GPU), then "cpu".
 
    Parameters
    ----------
    x
        Signal array of shape `(n_pix,)` or `(..., n_pix)`. The last axis must
        match the graph size.
    L_cheb
        Chebyshev-rescaled sparse Laplacian (SciPy CSR, or cupyx CSR on GPU).
    coeffs
        Chebyshev coefficients of length K + 1.
 
    Returns
    -------
    y
        Filtered signal with the same shape as `x`, on the active backend
        (NumPy for "cpu", CuPy for "gpu").
    """
    if backend is None:
        backend = _cfg(config, "backend", None)
    if backend is None:
        on_gpu = _is_gpu_array(x) or (_cusparse is not None and _cusparse.issparse(L_cheb))
        backend = "gpu" if on_gpu else "cpu"
    backend = _normalize_backend(backend)
 
    if backend == "gpu":
        return _apply_chebyshev_filter_gpu(x, L_cheb, coeffs, dtype=dtype)
    return _apply_chebyshev_filter_cpu(x, L_cheb, coeffs, dtype=dtype)
 
 
def _apply_chebyshev_filters_shared_cpu(
    x: np.ndarray,
    L_cheb: sparse.spmatrix,
    coeffs_by_filter: Dict[Any, np.ndarray],
    *,
    dtype: Any = np.float32,
) -> Dict[Any, np.ndarray]:
    """NumPy + SciPy CSR shared-recurrence kernel (validation reference)."""
    L = _prepare_cheb_operator(L_cheb, dtype=dtype, backend="cpu")
    _CHEB_PROFILE["n_calls"] += 1
    coeffs = {
        name: _validate_cheb_coeffs(c, dtype=dtype)
        for name, c in coeffs_by_filter.items()
    }
    T0, original_shape = _prepare_cheb_input(x, L, dtype=dtype, backend="cpu")
    raw = _cheb_recurrence_shared(T0, L, coeffs, backend="cpu")
    return {
        name: np.asarray(y.T).reshape(original_shape).astype(dtype, copy=False)
        for name, y in raw.items()
    }
 
 
def _apply_chebyshev_filters_shared_gpu(
    x: Any,
    L_cheb: Any,
    coeffs_by_filter: Dict[Any, Any],
    *,
    dtype: Any = np.float32,
) -> Dict[Any, Any]:
    """CuPy + cuSPARSE CSR shared-recurrence kernel (production GPU path)."""
    _require_cupy()
    L = _prepare_cheb_operator(L_cheb, dtype=dtype, backend="gpu")
    _CHEB_PROFILE["n_calls"] += 1
    coeffs = {
        name: _validate_cheb_coeffs(c, dtype=dtype)
        for name, c in coeffs_by_filter.items()
    }
    T0, original_shape = _prepare_cheb_input(x, L, dtype=dtype, backend="gpu")
    raw = _cheb_recurrence_shared(T0, L, coeffs, backend="gpu")
    return {
        name: y.T.reshape(original_shape).astype(dtype, copy=False)
        for name, y in raw.items()
    }
 
 
def _apply_chebyshev_filters_shared(
    x: Any,
    L_cheb: Any,
    coeffs_by_filter: Dict[Any, Any],
    *,
    backend: Optional[str] = None,
    dtype: Any = np.float32,
    config: Optional[Any] = None,
) -> Dict[Any, Any]:
    """Apply several Chebyshev filters to one input from a single basis sweep.
 
    `coeffs_by_filter` maps an arbitrary hashable filter name to that filter's
    coefficient vector, e.g.
 
        {0: c_j0, 1: c_j1, ..., 5: c_j5, "lowpass": c_phi}
 
    and the return value is keyed the same way. Names are opaque to the kernel,
    which is why the same helper serves both the first-order bank (keyed by j)
    and the S4 cascade stage (keyed by j_out).
    """
    if backend is None:
        backend = _cfg(config, "backend", None)
    if backend is None:
        on_gpu = _is_gpu_array(x) or (_cusparse is not None and _cusparse.issparse(L_cheb))
        backend = "gpu" if on_gpu else "cpu"
    backend = _normalize_backend(backend)
 
    if backend == "gpu":
        return _apply_chebyshev_filters_shared_gpu(x, L_cheb, coeffs_by_filter, dtype=dtype)
    return _apply_chebyshev_filters_shared_cpu(x, L_cheb, coeffs_by_filter, dtype=dtype)
 
 
def apply_graph_wavelet_bank(
    x: Any,
    bank: Any,
    *,
    include_lowpass: Optional[bool] = None,
    dtype: Optional[Any] = None,
    backend: Optional[str] = None,
    shared_recurrence: Optional[bool] = None,
) -> Dict[str, Any]:
    """
    Apply all fixed graph wavelets in a `FixedGraphScatBank`.
 
    Every filter here acts on the SAME input map, so with
    `config.shared_recurrence=True` all of them (wavelets + lowpass) are
    evaluated from one Chebyshev basis sweep of degree
    `K_max = max_j K_j`. With `cheb_order=[6,10,16,25,38,55,45]` that is
    195 -> 55 sparse matvecs per input field. `shared_recurrence=False`
    restores the per-filter calls and is the exact regression path.
 
    Returns
    -------
    result
        Dictionary with keys:
            "wavelet_maps" : dict j -> psi_j(L) x
            "lowpass_map"  : phi(L) x, or None
            "scale_keys"   : sorted list of wavelet scale keys
        Arrays follow the active backend (NumPy on CPU, CuPy on GPU); no
        conversion happens here.
    """
    b = _as_bank_dict(bank)
    config = b.get("config", None)
    dtype = _resolve(config, "dtype", dtype, np.float32)
    if include_lowpass is None:
        include_lowpass = bool(_cfg(config, "include_lowpass", True))
    backend = _get_backend(config=config, bank=b, backend=backend)
    if shared_recurrence is None:
        shared_recurrence = bool(_cfg(config, "shared_recurrence", True))
 
    L_cheb, wavelet_coeffs, lowpass_coeffs = _bank_backend_arrays(bank, b, backend)
    scale_keys = sorted(wavelet_coeffs.keys())
    use_lowpass = bool(include_lowpass and lowpass_coeffs is not None)
 
    if shared_recurrence:
        coeffs_by_filter: Dict[Any, Any] = {j: wavelet_coeffs[j] for j in scale_keys}
        if use_lowpass:
            coeffs_by_filter["lowpass"] = lowpass_coeffs
 
        filtered = _apply_chebyshev_filters_shared(
            x,
            L_cheb,
            coeffs_by_filter,
            backend=backend,
            dtype=dtype,
        )
        wavelet_maps = {j: filtered[j] for j in scale_keys}
        lowpass_map = filtered["lowpass"] if use_lowpass else None
    else:
        wavelet_maps = {}
        for j in scale_keys:
            wavelet_maps[j] = apply_chebyshev_filter(
                x,
                L_cheb,
                wavelet_coeffs[j],
                dtype=dtype,
                backend=backend,
            )
 
        lowpass_map = None
        if use_lowpass:
            lowpass_map = apply_chebyshev_filter(
                x,
                L_cheb,
                lowpass_coeffs,
                dtype=dtype,
                backend=backend,
            )
 
    return {
        "wavelet_maps": wavelet_maps,
        "lowpass_map": lowpass_map,
        "scale_keys": scale_keys,
    }
 
 
# =============================================================================
# 7. Graph scattering summaries
# =============================================================================
 
def _validate_stat_mask(
    mask: Optional[Any],
    n_pix: int,
    *,
    backend: Optional[str] = None,
    config: Optional[Any] = None,
) -> Optional[Any]:
    """Validate a statistics mask in the same ordering as the signal.
 
    A device mask is validated by SHAPE only and left on the device: the
    emptiness check would force a synchronization on every statistic call. The
    driver validates the host `mask_nest` once and transfers it once, so by the
    time it gets here it has already been checked (see
    `calculate_crossbin_graph_scat_one_map`).
 
    RING vs NESTED is NOT checkable here and never was: a mask handed over in
    RING ordering while the maps are NESTED silently selects ~f_sky worth of
    effectively random pixels instead of the footprint.
    """
    if mask is None:
        return None
 
    if _is_gpu_array(mask):
        out = mask if mask.dtype == bool else mask.astype(bool)
        if out.shape != (n_pix,):
            raise ValueError(f"mask must have shape ({n_pix},), got {out.shape}.")
        return out
 
    name = _get_backend(config=config, backend=backend)
    arr = np.asarray(mask).astype(bool)
    if arr.shape != (n_pix,):
        raise ValueError(f"mask must have shape ({n_pix},), got {arr.shape}.")
    if not np.any(arr):
        raise ValueError("mask contains no valid pixels.")
    if name == "gpu":
        return _to_backend(arr, "gpu")
    return arr
 
 
def _mean_last_axis(x: Any, mask: Optional[Any] = None) -> Any:
    """Mean over the last axis, optionally restricted by a boolean mask."""
    arr = _asarray_backend(x)
    xp = _xp_of(arr)
    if mask is None:
        return xp.mean(arr, axis=-1)
    return xp.mean(arr[..., mask], axis=-1)
 
 
def compute_graph_energy(
    x: Any,
    *,
    mask: Optional[Any] = None,
    use_abs: bool = True,
) -> Any:
    """
    Compute mean map energy over graph vertices.
 
    For real maps this is mean(x**2). For complex maps or when `use_abs=True`,
    this is mean(abs(x)**2). The mean is taken over the last axis. The result
    stays on the active backend.
    """
    arr = _asarray_backend(x)
    xp = _xp_of(arr)
    n_pix = arr.shape[-1]
    mask = _validate_stat_mask(mask, n_pix, backend="gpu" if _is_gpu_array(arr) else "cpu")
    values = xp.abs(arr) ** 2 if use_abs else arr ** 2
    return _mean_last_axis(values, mask=mask)
 
 
def compute_graph_first_order(
    x: Any,
    bank: Any,
    *,
    mask: Optional[Any] = None,
    keep_maps: bool = True,
    dtype: Optional[Any] = None,
    backend: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Compute first-order fixed graph scattering summaries.
 
    Definitions
    -----------
    For each wavelet scale j:
 
        W_j f = psi_j(L) f
        U_j f = |W_j f|
        S1_j  = mean(U_j f)
        S2_j  = mean(|W_j f|^2)
 
    Here `S2` follows the convention used earlier in this project for wavelet
    energy, not second-order cascade coefficients.
    """
    b = _as_bank_dict(bank)
    config = b.get("config", None)
    dtype = _resolve(config, "dtype", dtype, np.float32)
    backend = _get_backend(config=config, bank=b, backend=backend)
    xp = _get_xp(backend)
 
    arr = _asarray_backend(x, dtype, backend=backend)
    validate_healpix_map_shape(arr, nside=_cfg(config, "nside", None), check_finite=True)
    mask = _validate_stat_mask(mask, arr.shape[-1], backend=backend)
 
    filtered = apply_graph_wavelet_bank(arr, bank, dtype=dtype, backend=backend)
    scale_keys = filtered["scale_keys"]
 
    S1 = []
    S2 = []
    modulus_maps: Dict[int, Any] = {}
 
    for j in scale_keys:
        wav = filtered["wavelet_maps"][j]
        mod = xp.abs(wav).astype(dtype, copy=False)
        modulus_maps[j] = mod
        S1.append(_mean_last_axis(mod, mask=mask))
        S2.append(compute_graph_energy(wav, mask=mask))
 
    S1_arr = xp.stack(S1, axis=-1).astype(dtype, copy=False)
    S2_arr = xp.stack(S2, axis=-1).astype(dtype, copy=False)
 
    lowpass_map = filtered["lowpass_map"]
    if lowpass_map is not None:
        S0 = xp.stack(
            [
                _mean_last_axis(lowpass_map, mask=mask),
                compute_graph_energy(lowpass_map, mask=mask),
            ],
            axis=-1,
        ).astype(dtype, copy=False)
    else:
        S0 = xp.stack(
            [
                _mean_last_axis(arr, mask=mask),
                compute_graph_energy(arr, mask=mask),
            ],
            axis=-1,
        ).astype(dtype, copy=False)
 
    out: Dict[str, Any] = {
        "scale_keys": scale_keys,
        "S0": S0,
        "S1": S1_arr,
        "S2": S2_arr,
    }
 
    if keep_maps:
        out["wavelet_maps"] = filtered["wavelet_maps"]
        out["modulus_maps"] = modulus_maps
        out["lowpass_map"] = lowpass_map
 
    return out
 
 
def valid_second_order_pairs(
    scale_keys: Optional[Sequence[int]] = None,
    config: Optional[GraphScatConfig] = None,
    *,
    rule: Optional[str] = None,
) -> List[Tuple[int, int]]:
    """
    Return valid second-order cascade pairs `(j1, j2)`.
 
    Supported rules
    ---------------
    "j2>j1"  : only strictly increasing diffusion-time scales
    "j2>=j1" : increasing-or-equal scales; default
    "all"    : all ordered pairs
    "j2<j1"  : decreasing scales, included for diagnostics
    "j2<=j1" : decreasing-or-equal scales, included for diagnostics
    "none"   : no second-order pairs
    "adjacent" : only (j, j+1) among available scale keys
    "same"   : only (j, j)
    "upper"  : alias for "j2>j1"
    "lower"  : alias for "j2<j1"
    "diag"   : alias for "same"
    "all_unique" : alias for "j2>=j1"
    "unordered"  : alias for "j2>=j1"
    "offdiag"    : all pairs with j2 != j1
    "offdiag_upper" : alias for "j2>j1"
    "offdiag_lower" : alias for "j2<j1"
    """
    if scale_keys is None:
        J_min = int(_cfg(config, "J_min", 0))
        J_max = int(_cfg(config, "J_max", 5))
        scale_keys = list(range(J_min, J_max + 1))
    scale_keys = sorted(int(j) for j in scale_keys)
 
    rule = _resolve(config, "second_order_rule", rule, "j2>=j1")
    rule = str(rule).lower().replace(" ", "")
 
    aliases = {
        "upper": "j2>j1",
        "offdiag_upper": "j2>j1",
        "lower": "j2<j1",
        "offdiag_lower": "j2<j1",
        "diag": "same",
        "all_unique": "j2>=j1",
        "unordered": "j2>=j1",
    }
    rule = aliases.get(rule, rule)
 
    if rule == "none":
        return []
    if rule == "adjacent":
        available = set(scale_keys)
        return [(j, j + 1) for j in scale_keys if (j + 1) in available]
    if rule == "same":
        return [(j, j) for j in scale_keys]
 
    pairs: List[Tuple[int, int]] = []
    for j1 in scale_keys:
        for j2 in scale_keys:
            if rule == "j2>j1" and j2 > j1:
                pairs.append((j1, j2))
            elif rule == "j2>=j1" and j2 >= j1:
                pairs.append((j1, j2))
            elif rule == "j2<j1" and j2 < j1:
                pairs.append((j1, j2))
            elif rule == "j2<=j1" and j2 <= j1:
                pairs.append((j1, j2))
            elif rule == "all":
                pairs.append((j1, j2))
            elif rule == "offdiag" and j2 != j1:
                pairs.append((j1, j2))
 
    if not pairs and rule not in {"j2>j1", "j2>=j1", "j2<j1", "j2<=j1", "all", "offdiag"}:
        raise ValueError(f"Unknown second_order_rule={rule!r}.")
 
    return pairs
 
 
def _apply_delta_j(
    index_tuples: Sequence[Tuple[int, ...]],
    delta_j: Optional[int],
) -> List[Tuple[int, ...]]:
    """
    Drop index tuples spanning more than `delta_j` octaves.
 
    Implements the delta_j restriction of Mousset et al. (2407.07007), which
    keeps only scale combinations whose indices satisfy
    `max(idx) - min(idx) <= delta_j`. `delta_j=None` is a no-op.
    """
    if delta_j is None:
        return [tuple(int(v) for v in t) for t in index_tuples]
    delta_j = int(delta_j)
    if delta_j < 0:
        raise ValueError(f"delta_j must be non-negative or None, got {delta_j}.")
    return [
        tuple(int(v) for v in t)
        for t in index_tuples
        if (max(t) - min(t)) <= delta_j
    ]
 
 
def valid_s3_pairs(
    scale_keys: Optional[Sequence[int]] = None,
    config: Optional[GraphScatConfig] = None,
    *,
    rule: Optional[str] = None,
    delta_j: Optional[int] = None,
) -> List[Tuple[int, int]]:
    """
    Return the ordered list of S3 scale pairs `(j_mod, j_raw)`.
 
    `j_mod` is the scale whose wavelet response gets the modulus, `j_raw` is
    the scale kept signed. Cheng et al. eq. (18) requires the modulus'd channel
    to sit at the HIGHER frequency, |lambda| >= |lambda'|. In this bank the band
    centre is xi_j = gauss_xi0 * bank_lmax / gauss_base**j, so larger j means
    LOWER frequency; the requirement therefore becomes `j_mod <= j_raw`.
    The default "j2>=j1" rule retains the equality allowed by Cheng et al.
    Rule selection reuses `valid_second_order_pairs`.
 
    Rule resolution order: explicit `rule` -> config.s3_rule ->
    config.second_order_rule -> "j2>=j1".
    """
    if rule is None:
        rule = _cfg(config, "s3_rule", None)
    if rule is None:
        rule = _cfg(config, "second_order_rule", "j2>=j1")
    if delta_j is None:
        delta_j = _cfg(config, "delta_j", None)
 
    pairs = valid_second_order_pairs(scale_keys, config=config, rule=rule)
    return [(int(a), int(b)) for a, b in _apply_delta_j(pairs, delta_j)]
 
 
def valid_s4_cascade_pairs(
    scale_keys: Optional[Sequence[int]] = None,
    config: Optional[GraphScatConfig] = None,
    *,
    rule: Optional[str] = None,
    delta_j: Optional[int] = None,
) -> List[Tuple[int, int]]:
    """
    Return the ordered list of S4 cascade pairs `(j_in, j_out)`.
 
    Each pair names one second-order cascade map
 
        Y[j_in, j_out] = psi_{j_out}(L) |psi_{j_in}(L) f|
 
    i.e. Cheng's W|Wx|[u, lambda, gamma] with lambda -> j_in and gamma ->
    j_out. These are the maps that S4 cross-correlates; enumerating them is
    separate from enumerating the S4 triplets because the SAME cascade map is
    reused by every triplet sharing its `j_out` (see `valid_s4_triplets`).
 
    Rule resolution order: explicit `rule` -> config.s4_pair_rule ->
    config.second_order_rule -> "j2>=j1".
    """
    if rule is None:
        rule = _cfg(config, "s4_pair_rule", None)
    if rule is None:
        rule = _cfg(config, "second_order_rule", "j2>=j1")
    if delta_j is None:
        delta_j = _cfg(config, "delta_j", None)
 
    pairs = valid_second_order_pairs(scale_keys, config=config, rule=rule)
    # Cheng eq. (19) needs the second (outer) wavelet at the lowest frequency
    # of the three, i.e. j_out >= j_in in this bank's ordering. Enforce it here
    # so a diagnostic rule like "j2<j1" cannot silently produce invalid
    # cascades.
    pairs = [(int(a), int(b)) for a, b in pairs if int(b) >= int(a)]
    return [(int(a), int(b)) for a, b in _apply_delta_j(pairs, delta_j)]
 
 
def valid_s4_triplets(
    cascade_pairs: Sequence[Tuple[int, int]],
    *,
    delta_j: Optional[int] = None,
    config: Optional[GraphScatConfig] = None,
) -> List[Tuple[int, int, int]]:
    """
    Return the ordered list of S4 triplets `(j_a, j_b, j_out)` built from
    `cascade_pairs`.
 
    Cheng et al. eq. (19) is
 
        S4[lambda, lambda', gamma]
            = Ave_u( W|Wx|[u, lambda, gamma] W|Wx|[u, lambda', gamma]* )
 
    for |lambda| >= |lambda'| >= |gamma|. Mapping lambda -> j_a,
    lambda' -> j_b, gamma -> j_out and using this bank's ordering (larger j ==
    lower frequency), the constraint becomes `j_a <= j_b <= j_out`.
 
    Triplets are grouped by `j_out` (ascending), and within a group by
    (j_a, j_b) ascending with j_a <= j_b. That ordering is fixed and is the
    same one `compute_graph_s4` emits coefficients in, so the flattened
    feature vector is reproducible across runs.
 
    Note the diagonal j_a == j_b is retained: Cheng's constraint uses >=, not
    >, and those terms are the cascade-map energies.
    """
    if delta_j is None:
        delta_j = _cfg(config, "delta_j", None)
 
    by_out: Dict[int, List[int]] = {}
    for j_in, j_out in cascade_pairs:
        by_out.setdefault(int(j_out), []).append(int(j_in))
 
    triplets: List[Tuple[int, int, int]] = []
    for j_out in sorted(by_out):
        inner = sorted(set(by_out[j_out]))
        for a_pos, j_a in enumerate(inner):
            for j_b in inner[a_pos:]:
                triplets.append((j_a, j_b, j_out))
 
    return [(int(a), int(b), int(c)) for a, b, c in _apply_delta_j(triplets, delta_j)]
 
 
def _pair_average(
    a: Any,
    b: Any,
    *,
    mask: Optional[Any] = None,
    subtract_mean: bool = False,
) -> Any:
    """
    Vertex average of a product of two real graph signals.
 
    Returns `Ave_u(a[u] b[u])`, or the covariance
    `Ave_u(a b) - Ave_u(a) Ave_u(b)` when `subtract_mean=True`. Inputs have
    shape `(..., n_pix)`; the result has shape `(...)`.
 
    Reductions accumulate in float64 even for float32 inputs: these are scalar
    outputs of a ~1e7-term sum, where float32 accumulation would eat well into
    the ~1e-3 relative-error budget the rest of the filter chain is built to.
    That holds on GPU too -- filtering stays float32, only the reduction is
    promoted -- so `cp.mean(..., dtype=cp.float64)` mirrors the CPU call. Full
    maps are never moved to host here.
    """
    arr_a = _asarray_backend(a)
    arr_b = _asarray_backend(b)
    xp = _xp_of(arr_a)
    if arr_a.shape[-1] != arr_b.shape[-1]:
        raise ValueError(
            f"Signals must share the graph axis, got {arr_a.shape} and {arr_b.shape}."
        )
    if mask is not None:
        arr_a = arr_a[..., mask]
        arr_b = arr_b[..., mask]
 
    out = xp.mean(arr_a * arr_b, axis=-1, dtype=xp.float64)
    if subtract_mean:
        out = out - (
            xp.mean(arr_a, axis=-1, dtype=xp.float64)
            * xp.mean(arr_b, axis=-1, dtype=xp.float64)
        )
    return out
def _pair_average_matrix(
    a_maps,
    b_maps=None,
    *,
    mask=None,
    subtract_mean=False,
):
    """
    Compute all <a_i b_j> at once.

    a_maps, b_maps are lists of arrays with shape (..., n_pix).
    Returns shape (..., n_a, n_b).

    Reduction is float64, matching _pair_average().
    """
    if len(a_maps) == 0:
        raise ValueError("a_maps must not be empty.")

    xp = _xp_of(a_maps[0])

    A = xp.stack(a_maps, axis=-2)   # (..., n_a, n_pix)

    same = b_maps is None
    if same:
        B = A
    else:
        B = xp.stack(b_maps, axis=-2)

    if mask is not None:
        A = A[..., mask]
        if same:
            B = A
        else:
            B = B[..., mask]

    # Promote only for the reduction.
    A64 = A.astype(xp.float64, copy=False)

    if same:
        B64 = A64
    else:
        B64 = B.astype(xp.float64, copy=False)

    n = A64.shape[-1]

    # Batched Gram/cross-Gram matrix.
    out = xp.matmul(
        A64,
        xp.swapaxes(B64, -1, -2),
    ) / float(n)

    if subtract_mean:
        mean_a = xp.mean(A64, axis=-1)
        mean_b = mean_a if same else xp.mean(B64, axis=-1)

        out -= mean_a[..., :, None] * mean_b[..., None, :]

    return out 
 
def compute_graph_s3(
    x: Any,
    bank: Any,
    *,
    first_order: Optional[Dict[str, Any]] = None,
    pairs: Optional[Sequence[Tuple[int, int]]] = None,
    mask: Optional[Any] = None,
    keep_maps: bool = False,
    dtype: Optional[Any] = None,
    backend: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Compute the graph analogue of Cheng et al. (2306.17210) S3, their eq. (18).
 
    Definition
    ----------
    For each pair (j_mod, j_raw) with j_mod <= j_raw (i.e. |lambda| >=
    |lambda'|; see `valid_s3_pairs` for why the inequality flips in j):
 
        W_j f            = psi_j(L) f
        U_{j_mod} f      = |W_{j_mod} f|
        S3[j_mod, j_raw] = Ave_u( U_{j_mod} f[u] * W_{j_raw} f[u] )
 
    with the covariance form Ave_u(XY) - Ave_u(X)Ave_u(Y) used instead when
    `config.cov_subtract_mean` is True (Mousset et al. eq. 14).
 
    Because the graph Laplacian is real symmetric and the Chebyshev
    coefficients are real, every W_j f is REAL -- there is no complex
    conjugate to take and no orientation index, so this is the isotropic
    reduction of Cheng's coefficient.
 
    Cost
    ----
    ZERO additional Chebyshev passes. Both factors are first-order maps that
    `compute_graph_first_order` has already produced, so S3 costs only one
    O(n_pix) product-and-reduce per pair. On a ~12.6M-node graph that is
    negligible against a single sparse matvec, i.e. S3 is essentially free
    relative to the existing filter chain.
 
    What it measures
    ----------------
    The correlation between the fine-scale ENVELOPE (unsigned local
    amplitude) and the coarse-scale SIGNED field. It is identically zero for a
    Gaussian field, and non-zero when structures of a given sign preferentially
    sit in large-scale regions of a particular sign -- e.g. convergence peaks
    inside overdensities. This is the sign/phase information that a
    modulus-of-modulus cascade discards.
 
    Returns
    -------
    dict with keys "s3_pairs", "S3", and (if keep_maps) "s3_product_maps".
    """
    b = _as_bank_dict(bank)
    config = b.get("config", None)
    dtype = _resolve(config, "dtype", dtype, np.float32)
    backend = _get_backend(config=config, bank=b, backend=backend)
    xp = _get_xp(backend)
 
    arr = _asarray_backend(x, dtype, backend=backend)
    validate_healpix_map_shape(arr, nside=_cfg(config, "nside", None), check_finite=True)
    mask = _validate_stat_mask(mask, arr.shape[-1], backend=backend)
 
    needed = ("wavelet_maps", "modulus_maps")
    if first_order is None or any(k not in first_order for k in needed):
        first_order = compute_graph_first_order(
            arr,
            bank,
            mask=mask,
            keep_maps=True,
            dtype=dtype,
            backend=backend,
        )
 
    scale_keys = first_order["scale_keys"]
    if pairs is None:
        pairs = valid_s3_pairs(scale_keys, config=config)
    pairs = [(int(j_mod), int(j_raw)) for j_mod, j_raw in pairs]
 
    subtract_mean = bool(_cfg(config, "cov_subtract_mean", False))
 
    wavelet_maps = first_order["wavelet_maps"]
    modulus_maps = first_order["modulus_maps"]
    ''' 
    S3 = []
    product_maps: Dict[Tuple[int, int], Any] = {}
 
    for j_mod, j_raw in pairs:
        if j_mod not in modulus_maps:
            raise KeyError(f"Missing first-order modulus map for j_mod={j_mod}.")
        if j_raw not in wavelet_maps:
            raise KeyError(f"Missing first-order wavelet map for j_raw={j_raw}.")
 
        u_mod = modulus_maps[j_mod]
        w_raw = wavelet_maps[j_raw]
        S3.append(_pair_average(u_mod, w_raw, mask=mask, subtract_mean=subtract_mean))
 
        if keep_maps:
            product_maps[(j_mod, j_raw)] = (u_mod * w_raw).astype(dtype, copy=False)
 
    if len(pairs) == 0:
        S3_arr = xp.zeros(arr.shape[:-1] + (0,), dtype=dtype)
    else:
        S3_arr = xp.stack(S3, axis=-1).astype(dtype, copy=False)
    '''
    product_maps = {}
    if len(pairs) == 0:
        S3_arr = xp.zeros(arr.shape[:-1] + (0,), dtype=dtype)
    else:
        pos = {j: i for i, j in enumerate(scale_keys)}
    
        cross = _pair_average_matrix(
            [modulus_maps[j] for j in scale_keys],
            [wavelet_maps[j] for j in scale_keys],
            mask=mask,
            subtract_mean=subtract_mean,
        )
    
        S3_arr = xp.stack(
            [
                cross[..., pos[j_mod], pos[j_raw]]
                for j_mod, j_raw in pairs
            ],
            axis=-1,
        ).astype(dtype, copy=False)
    
        if keep_maps:
            for j_mod, j_raw in pairs:
                product_maps[(j_mod, j_raw)] = (
                    modulus_maps[j_mod] * wavelet_maps[j_raw]
                ).astype(dtype, copy=False)
    out: Dict[str, Any] = {"s3_pairs": pairs, "S3": S3_arr}
    if keep_maps:
        out["s3_product_maps"] = product_maps
    return out
 
 
def compute_graph_s4(
    x: Any,
    bank: Any,
    *,
    first_order: Optional[Dict[str, Any]] = None,
    pairs: Optional[Sequence[Tuple[int, int]]] = None,
    mask: Optional[Any] = None,
    keep_maps: bool = False,
    dtype: Optional[Any] = None,
    backend: Optional[str] = None,
    shared_recurrence: Optional[bool] = None,
) -> Dict[str, Any]:
    """
    Compute the graph analogue of Cheng et al. (2306.17210) S4, their eq. (19).
 
    Definition
    ----------
    Build the SIGNED second-order cascade maps (Cheng's W|Wx|, note there is
    NO second modulus here -- that is the whole point):
 
        Y[j_in, j_out] = psi_{j_out}(L) |psi_{j_in}(L) f|
 
    then cross-correlate two of them sharing the same outer scale:
 
        S4[j_a, j_b, j_out] = Ave_u( Y[j_a, j_out][u] * Y[j_b, j_out][u] )
 
    for j_a <= j_b <= j_out (Cheng's |lambda| >= |lambda'| >= |gamma|; see
    `valid_s4_triplets`). The covariance form is used instead when
    `config.cov_subtract_mean` is True (Mousset et al. eq. 15). Maps are real,
    so the conjugate is a no-op.
 
    `pairs` is the list of CASCADE pairs (j_in, j_out) -- same meaning and
    same ordering convention as the `pairs` argument of the function this
    replaces. Triplets are derived from it via `valid_s4_triplets`, so the
    off-diagonal cross terms come along automatically.
 
    Cost
    ----
    The extra off-diagonal S4 terms are pure O(n_pix) products, so the dominant
    sparse matvec count does NOT grow with them -- the cross-scale information
    is recovered for essentially free on top of the cascade maps already being
    computed.
 
    With `config.shared_recurrence=True` the FILTERING stage is grouped by
    `j_in` rather than `j_out`, so all outer filters acting on one modulus map
    come out of a single Chebyshev basis sweep. With the default inclusive
    rule j_out >= j_in and K = [6,10,16,25,38,55], that is
    694 -> 330 sparse matvecs per field. The covariance stage still
    groups by `j_out`, and `valid_s4_triplets` / the flattened ordering are
    unchanged. `shared_recurrence=False` reproduces the legacy per-pair
    filtering exactly.
 
    Memory: the shared path holds all cascade maps for the current `j_in`
    group, and the reduction needs both members of every (j_a, j_b) pair, so up
    to 21 maps (~1.0 GiB of float32 at nside=1024) are resident with the
    default six scales -- fine for one mock on an A100. Reverting to
    independent per-pair filtering to save memory would restore the redundant
    matvec cost; chunk over `j_in` instead if that ever becomes necessary. With
    `keep_maps=True` (diagnostics) every map is retained regardless.
 
    What it measures
    ----------------
    How the local-power maps at two DIFFERENT scales j_a, j_b co-vary when both
    are viewed through a common coarser scale j_out. This is the compressed
    trispectrum-like piece: it responds to long-range coupling between
    separated scales, e.g. filamentary structure that organises small-scale
    power coherently across large distances. The j_a == j_b diagonal is the
    cascade energy.
 
    Continuity with the old block
    -----------------------------
    With `cov_subtract_mean=False`, S4's diagonal terms (j_a == j_b) equal the
    old `E_second[j_in, j_out]` exactly, since mean(|Y|**2) == mean(Y**2).
    That makes them a clean regression test of this implementation against
    previously saved outputs, provided the same rule is used.
 
    Returns
    -------
    dict with keys "s4_cascade_pairs", "s4_triplets", "S4", and (if keep_maps)
    "s4_cascade_maps".
    """
    b = _as_bank_dict(bank)
    config = b.get("config", None)
    dtype = _resolve(config, "dtype", dtype, np.float32)
    backend = _get_backend(config=config, bank=b, backend=backend)
    xp = _get_xp(backend)
    if shared_recurrence is None:
        shared_recurrence = bool(_cfg(config, "shared_recurrence", True))
 
    arr = _asarray_backend(x, dtype, backend=backend)
    validate_healpix_map_shape(arr, nside=_cfg(config, "nside", None), check_finite=True)
    mask = _validate_stat_mask(mask, arr.shape[-1], backend=backend)
 
    if first_order is None or "modulus_maps" not in first_order:
        first_order = compute_graph_first_order(
            arr,
            bank,
            mask=mask,
            keep_maps=True,
            dtype=dtype,
            backend=backend,
        )
 
    scale_keys = first_order["scale_keys"]
    if pairs is None:
        pairs = valid_s4_cascade_pairs(scale_keys, config=config)
    cascade_pairs = [(int(j_in), int(j_out)) for j_in, j_out in pairs]
 
    triplets = valid_s4_triplets(cascade_pairs, config=config)
    subtract_mean = bool(_cfg(config, "cov_subtract_mean", False))
 
    L_cheb, wavelet_coeffs, _ = _bank_backend_arrays(bank, b, backend)
    modulus_maps = first_order["modulus_maps"]
 
    for j_in, j_out in cascade_pairs:
        if j_out not in wavelet_coeffs:
            raise KeyError(f"Missing wavelet coefficients for j_out={j_out}.")
        if j_in not in modulus_maps:
            raise KeyError(f"Missing first-order modulus map for j_in={j_in}.")
 
    cascade_maps: Dict[Tuple[int, int], Any] = {}
 
    if shared_recurrence:
        # Group the FILTERING stage by INPUT modulus scale j_in, because every
        # outer filter psi_{j_out} acting on the same |psi_{j_in} f| shares one
        # Chebyshev basis {T_k(L) U_{j_in}}. This is purely a change in the
        # order the polynomial evaluations are executed:
        #
        #     Y[j_in, j_out] = psi_{j_out}(L) |psi_{j_in}(L) f|
        #
        # is unchanged, and so is the triplet ordering emitted below.
        #
        # With K = [6,10,16,25,38,55] and the default inclusive
        # j_out >= j_in rule, the legacy per-pair filtering costs
        # 1*6 + 2*10 + 3*16 + 4*25 + 5*38 + 6*55 = 694 matvecs per field.
        # Grouping by j_in costs one max-K sweep for each of the six input
        # modulus scales: 6*55 = 330. Combined with first order this is
        # 889 -> 385 per field, or ~8890 -> ~3850 over ten auto/cross fields.
        by_in: Dict[int, List[int]] = {}
        for j_in, j_out in cascade_pairs:
            by_in.setdefault(int(j_in), []).append(int(j_out))
 
        for j_in in sorted(by_in):
            required_out = sorted(set(by_in[j_in]))
            coeffs_needed = {j_out: wavelet_coeffs[j_out] for j_out in required_out}
            filtered = _apply_chebyshev_filters_shared(
                modulus_maps[j_in],
                L_cheb,
                coeffs_needed,
                backend=backend,
                dtype=dtype,
            )
            for j_out, y in filtered.items():
                cascade_maps[(int(j_in), int(j_out))] = y
    else:
        # Exact legacy path: one independent recurrence per cascade pair,
        # grouped by j_out. Kept as the regression reference.
        by_out_legacy: Dict[int, List[int]] = {}
        for j_in, j_out in cascade_pairs:
            by_out_legacy.setdefault(int(j_out), []).append(int(j_in))
        for j_out in sorted(by_out_legacy):
            for j_in in sorted(set(by_out_legacy[j_out])):
                cascade_maps[(j_in, j_out)] = apply_chebyshev_filter(
                    modulus_maps[j_in],
                    L_cheb,
                    wavelet_coeffs[j_out],
                    dtype=dtype,
                    backend=backend,
                )
 
    # The COVARIANCE stage still groups by j_out, and the (j_a, j_b) order
    # inside each group is untouched, so `valid_s4_triplets` and the flattened
    # feature ordering are identical to the legacy implementation.
    by_out: Dict[int, List[int]] = {}
    for j_in, j_out in cascade_pairs:
        by_out.setdefault(int(j_out), []).append(int(j_in))
 
    coeff_by_triplet: Dict[Tuple[int, int, int], Any] = {}
    kept_maps: Dict[Tuple[int, int], Any] = {}
    '''
    for j_out in sorted(by_out):
        inner = sorted(set(by_out[j_out]))
        for a_pos, j_a in enumerate(inner):
            for j_b in inner[a_pos:]:
                key = (j_a, j_b, j_out)
                coeff_by_triplet[key] = _pair_average(
                    cascade_maps[(j_a, j_out)],
                    cascade_maps[(j_b, j_out)],
                    mask=mask,
                    subtract_mean=subtract_mean,
                )
    '''
    for j_out in sorted(by_out):
        inner = sorted(set(by_out[j_out]))
    
        gram = _pair_average_matrix(
            [cascade_maps[(j, j_out)] for j in inner],
            mask=mask,
            subtract_mean=subtract_mean,
        )
    
        pos = {j: i for i, j in enumerate(inner)}
    
        for a_pos, j_a in enumerate(inner):
            for j_b in inner[a_pos:]:
                coeff_by_triplet[(j_a, j_b, j_out)] = (
                    gram[..., pos[j_a], pos[j_b]]
                )
    if keep_maps:
        kept_maps = dict(cascade_maps)
    else:
        # Release the cascade maps (21 by default, ~48 MiB each at nside=1024,
        # ~1.0 GiB total) once every triplet that needs them is reduced. On GPU
        # this returns the blocks to CuPy's pool rather than to the driver.
        cascade_maps.clear()
        if backend == "gpu" and not bool(_cfg(config, "gpu_keep_intermediates", True)):
            _cp.get_default_memory_pool().free_all_blocks()
 
    # Emit in the canonical `triplets` order (which may be a delta_j-filtered
    # subset of what was computed above).
    if len(triplets) == 0:
        S4_arr = xp.zeros(arr.shape[:-1] + (0,), dtype=dtype)
    else:
        S4_arr = xp.stack(
            [coeff_by_triplet[t] for t in triplets], axis=-1
        ).astype(dtype, copy=False)
 
    out: Dict[str, Any] = {
        "s4_cascade_pairs": cascade_pairs,
        "s4_triplets": triplets,
        "S4": S4_arr,
    }
    if keep_maps:
        out["s4_cascade_maps"] = kept_maps
    return out
 
 
def renormalize_s3_s4(
    covs: Dict[str, Any],
    sigma2_ref: np.ndarray,
    *,
    scale_keys: Optional[Sequence[int]] = None,
) -> Dict[str, np.ndarray]:
    """
    Apply the Cheng et al. eq. (22) renormalization to an S3/S4 block.
 
        S3bar[j_mod, j_raw]    = S3[j_mod, j_raw]    / (sigma[j_mod] sigma[j_raw])
        S4bar[j_a, j_b, j_out] = S4[j_a, j_b, j_out] / (sigma[j_a]   sigma[j_b])
 
    Note S4 divides by the two INNER scales, not the outer one, matching the
    paper.
 
    IMPORTANT -- why this is not done inside `compute_graph_s3/s4`:
    `sigma2_ref` must be a FIXED reference variance per scale, estimated once
    across the mock suite (the paper's sigma^2[lambda] = Ave_i S2(x_i)[lambda]).
    Normalizing each map by its OWN S2 would divide out precisely the
    amplitude information that constrains sigma_8 / S_8, so it must not be done
    per map. Keeping the raw coefficients on disk alongside S2 means this can
    always be applied afterwards without loss.
 
    Parameters
    ----------
    covs
        Output of `compute_one_graph_scattering_cov` (needs "S3"/"S4" plus the
        matching "s3_pairs"/"s4_triplets" metadata).
    sigma2_ref
        Reference variance per wavelet scale, shape `(n_scales,)`, ordered to
        match `scale_keys`.
    scale_keys
        Scale keys corresponding to `sigma2_ref`. Defaults to
        `covs["scale_keys"]`.
    """
    if scale_keys is None:
        scale_keys = covs["scale_keys"]
    scale_keys = [int(j) for j in scale_keys]
 
    sigma2 = np.asarray(sigma2_ref, dtype=np.float64)
    if sigma2.shape != (len(scale_keys),):
        raise ValueError(
            f"sigma2_ref must have shape ({len(scale_keys)},) to match scale_keys, "
            f"got {sigma2.shape}."
        )
    if np.any(sigma2 <= 0):
        raise ValueError("sigma2_ref must be strictly positive.")
    sigma = {j: float(np.sqrt(s)) for j, s in zip(scale_keys, sigma2)}
 
    out: Dict[str, np.ndarray] = {}
 
    if "S3" in covs and covs.get("s3_pairs"):
        denom = np.array(
            [sigma[j_mod] * sigma[j_raw] for j_mod, j_raw in covs["s3_pairs"]],
            dtype=np.float64,
        )
        out["S3bar"] = np.asarray(_to_cpu(covs["S3"]), dtype=np.float64) / denom
 
    if "S4" in covs and covs.get("s4_triplets"):
        denom = np.array(
            [sigma[j_a] * sigma[j_b] for j_a, j_b, _ in covs["s4_triplets"]],
            dtype=np.float64,
        )
        out["S4bar"] = np.asarray(_to_cpu(covs["S4"]), dtype=np.float64) / denom
 
    return out
 
 
def compute_one_graph_scattering_cov(
    kappa_hp: Any,
    bank: Any,
    config: Optional[GraphScatConfig] = None,
    *,
    mask: Optional[Any] = None,
    keep_maps: bool = False,
    dtype: Optional[Any] = None,
    backend: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Compute all graph-scattering summary blocks for one map or a stack of maps.
 
    Input shape can be `(n_pix,)` or `(..., n_pix)`. The returned arrays keep
    all leading dimensions and place coefficient dimensions on the last axis.
    """
    b = _as_bank_dict(bank)
    if config is None:
        config = b.get("config", None)
 
    dtype = _resolve(config, "dtype", dtype, np.float32)
    backend = _get_backend(config=config, bank=b, backend=backend)
    xp = _get_xp(backend)
    arr = _asarray_backend(kappa_hp, dtype, backend=backend)
    validate_healpix_map_shape(arr, nside=_cfg(config, "nside", None), check_finite=True)
 
    first = compute_graph_first_order(
        arr,
        bank,
        mask=mask,
        keep_maps=True,
        dtype=dtype,
        backend=backend,
    )
 
    base_shape = arr.shape[:-1]
    compute_second = bool(_cfg(config, "compute_second_order", True))
 
    if compute_second and bool(_cfg(config, "compute_s3", True)):
        s3 = compute_graph_s3(
            arr,
            bank,
            first_order=first,
            mask=mask,
            keep_maps=keep_maps,
            dtype=dtype,
            backend=backend,
        )
    else:
        s3 = {"s3_pairs": [], "S3": xp.zeros(base_shape + (0,), dtype=dtype)}
 
    if compute_second and bool(_cfg(config, "compute_s4", True)):
        s4 = compute_graph_s4(
            arr,
            bank,
            first_order=first,
            mask=mask,
            keep_maps=keep_maps,
            dtype=dtype,
            backend=backend,
        )
    else:
        s4 = {
            "s4_cascade_pairs": [],
            "s4_triplets": [],
            "S4": xp.zeros(base_shape + (0,), dtype=dtype),
        }
 
    covs: Dict[str, Any] = {
        "scale_keys": first["scale_keys"],
        "s3_pairs": s3["s3_pairs"],
        "s4_cascade_pairs": s4["s4_cascade_pairs"],
        "s4_triplets": s4["s4_triplets"],
        "S0": first["S0"],
        "S1": first["S1"],
        "S2": first["S2"],
        "S3": s3["S3"],
        "S4": s4["S4"],
    }
 
    if keep_maps:
        covs["wavelet_maps"] = first.get("wavelet_maps")
        covs["modulus_maps"] = first.get("modulus_maps")
        covs["lowpass_map"] = first.get("lowpass_map")
        if "s3_product_maps" in s3:
            covs["s3_product_maps"] = s3["s3_product_maps"]
        if "s4_cascade_maps" in s4:
            covs["s4_cascade_maps"] = s4["s4_cascade_maps"]
 
    return covs
 
 
def flatten_graph_scattering_covariances(
    covs: Dict[str, Any],
    *,
    include_s0: bool = True,
    include_s1: bool = True,
    include_s2: bool = True,
    include_s3: bool = True,
    include_s4: bool = True,
    dtype: Any = np.float32,
) -> np.ndarray:
    """
    Flatten graph-scattering covariance/statistic blocks into a data vector.
 
    Flattening order is deterministic:
 
        [S0, S1, S2, S3, S4]
 
    Within S3 the coefficient order is `covs["s3_pairs"]`; within S4 it is
    `covs["s4_triplets"]`. Both are emitted by `compute_graph_s3` /
    `compute_graph_s4` in a fixed, config-determined order, so the feature
    vector is reproducible across runs -- but note it changes if `J_min`,
    `J_max`, `delta_j`, or the rule settings change, so those must be held
    constant across a mock suite and the real data.
 
    Metadata entries such as `scale_keys`, `s3_pairs`, `s4_triplets`, and
    optional maps are not included. Leading dimensions are preserved. For input
    shape `(n_tomo,n_pix)`, the output has shape `(n_tomo,n_features)`.
    """
    pieces = []
    xp = np
 
    def add_piece(name: str):
        nonlocal xp
        arr = _asarray_backend(covs[name], dtype)
        xp = _xp_of(arr)
        if arr.ndim == 0:
            arr = arr.reshape(1)
        pieces.append(arr.reshape(arr.shape[:-1] + (-1,)))
 
    if include_s0 and "S0" in covs:
        add_piece("S0")
    if include_s1 and "S1" in covs:
        add_piece("S1")
    if include_s2 and "S2" in covs:
        add_piece("S2")
    if include_s3 and "S3" in covs:
        add_piece("S3")
    if include_s4 and "S4" in covs:
        add_piece("S4")
 
    if len(pieces) == 0:
        raise ValueError("No covariance/statistic blocks selected for flattening.")
 
    # Ensure compatible leading dimensions.
    lead_shape = pieces[0].shape[:-1]
    for p in pieces[1:]:
        if p.shape[:-1] != lead_shape:
            raise ValueError(
                f"Incompatible leading shapes while flattening: {lead_shape} and {p.shape[:-1]}."
            )
 
    # Stays on the active backend: no cp.asnumpy here. The driver owns the
    # single device -> host transfer of the finished summary vector.
    return xp.concatenate(pieces, axis=-1).astype(dtype, copy=False)
 
 
def compute_summaries_graph_scat(
    kappa_hp: Any,
    bank: Any,
    config: Optional[GraphScatConfig] = None,
    *,
    mask: Optional[Any] = None,
    keep_covs: bool = False,
    dtype: Optional[Any] = None,
    backend: Optional[str] = None,
) -> Any:
    """
    Compute the flattened fixed graph-scattering summary vector.
 
    The main public graph-ST API, and identical for both backends: the caller
    does not need to know whether this executed on NumPy + SciPy CSR or
    CuPy + cuSPARSE CSR. That is controlled by `config.backend`.
 
    Parameters
    ----------
    kappa_hp
        Preprocessed HEALPix map(s) in the same ordering as the graph, usually
        NESTED. Shape `(n_pix,)` or `(..., n_pix)`. May already be a device
        array, in which case it is used in place.
    bank
        FixedGraphScatBank from `make_fixed_graph_filter_bank`, passed through
        `prepare_graph_bank_backend` when `backend="gpu"`.
    keep_covs
        If True, return `(summary, covs)` for diagnostics.
 
    Returns
    -------
    summary
        Array on the ACTIVE BACKEND -- NumPy for "cpu", CuPy for "gpu". The
        device -> host transfer is deliberately left to the driver
        (`calculate_crossbin_graph_scat_one_map`) so it happens exactly once
        per mock on the finished vector; use `_to_cpu` if calling directly.
    """
    b = _as_bank_dict(bank)
    if config is None:
        config = b.get("config", None)
    dtype = _resolve(config, "dtype", dtype, np.float32)
    backend = _get_backend(config=config, bank=b, backend=backend)
 
    covs = compute_one_graph_scattering_cov(
        kappa_hp,
        bank,
        config=config,
        mask=mask,
        keep_maps=keep_covs,   # diagnostic runs (keep_covs=True) also retain filtered maps
        dtype=dtype,
        backend=backend,
    )
 
    compute_second = bool(_cfg(config, "compute_second_order", True))
    summary = flatten_graph_scattering_covariances(
        covs,
        include_s0=True,
        include_s1=bool(_cfg(config, "compute_s1", True)),
        include_s2=bool(_cfg(config, "compute_s2", True)),
        include_s3=compute_second and bool(_cfg(config, "compute_s3", True)),
        include_s4=compute_second and bool(_cfg(config, "compute_s4", True)),
        dtype=dtype,
    )
 
    if keep_covs:
        return summary, covs
    return summary