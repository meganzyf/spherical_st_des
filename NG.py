#!/usr/bin/env python
"""
Noisy weak-lensing survey mocks + WL summary statistics for one Gower1 sky.

The code intentionally follows the analysis in a simple order:

  1. load and rotate the simulated kappa maps
  2. add WL shape noise
  3. merge WL tomographic bins if requested
  4. apply the survey mask and ell cut
  5. smooth the maps
  6. measure moments, peaks and Minkowski functionals
  7. save each tomographic kappa map, its survey mask, and the data vector

Important: this is a scalar-kappa observation model. It does not simulate
observed shear and perform a masked shear -> kappa inversion.

Minkowski functionals deliberately use the same finite-difference / eStats-like
estimator as the existing production code, rather than harmonic derivatives.
"""

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
from types import SimpleNamespace

import healpy as hp
import numpy as np
from scipy.special import eval_legendre


ROOT = Path("/global/cfs/cdirs/m5099/misc/mgatti/gower_street_1p0_sbi_nside1024")

# =============================================================================
# Configuration -- edit these values directly
# =============================================================================

CONFIG = SimpleNamespace(
    # Serial mode (plain ``python script.py``) runs ONLY this simulation.
    # When launched with MPI, the same script automatically distributes ALL
    # completed simulations across ranks.
    sim="runsI_run007",

    # Input/output locations
    root=ROOT,
    survey_config=ROOT / "statistics_inputs_v1/surveys.json",
    scratch=Path("/pscratch/sd/m/mzhao2/spherical_st_des/_ng_temp"),
    # Default output root; override at runtime with ``--out_dir PATH``.
    output="/pscratch/sd/m/mzhao2/spherical_st_des/ng_wl_mocks",

    # Sky/noise realization
    rotation=0,
    noise_id=0,
    seed=920260909,
    noiseless=False,

    # Surveys
    wl=["des_decade"],
    # cmb=["act", "so"],  # CMB lensing disabled for WL graph-ST mocks.
    wl_bins=4,             # matches tomo_bins=[0,1,2,3] in the graph-ST config

    # Filtering / statistics
    # The current SBI vector keeps only scales >= 10 arcmin. For production,
    # [12, 24, 48, 96, 200] therefore gives the same SBI vector at lower cost;
    # retain 3 and 6 only when their diagnostic outputs are wanted.
    scales=[3, 6, 12, 24, 48, 96, 200],
    kernel="tophat",
    sum_order=3,          # singles + pairs + triples by default; 99 also adds all-field sum
    threshold_bins=14,
    edge_tolerance=0.01,

    # HEALPix / multipoles
    lmin=50,
    lmax=2048,
    nside=1024,
)

# Production realization grid: the DES footprint samples four different,
# overlapping regions of each full-sky map through longitude offsets.
ROTATION_LONGITUDE_DEG = (0.0, 45.0, 90.0, 135.0)
ROTATION_SCHEME = "des_footprint_galactic_longitude_0_45_90_135_v1"
N_ROTATIONS = len(ROTATION_LONGITUDE_DEG)
N_NOISE_REALIZATIONS = 2
REALIZATION_GRID = tuple(
    (rotation, noise_id)
    for rotation in range(N_ROTATIONS)
    for noise_id in range(N_NOISE_REALIZATIONS)
)
INVALID_SIMULATIONS = frozenset({"runsI_run094"})


# =============================================================================
# Basic helpers
# =============================================================================


def seed_for(*parts):
    """Deterministic seed: same simulation/noise labels -> same noise map."""
    text = "|".join(map(str, parts)).encode()
    return int.from_bytes(hashlib.sha256(text).digest()[:8], "little")



def gaussian_alm(cl, seed):
    """Draw a real Gaussian field with power spectrum C_ell."""
    lmax = len(cl) - 1
    ell, emm = hp.Alm.getlm(lmax)
    rng = np.random.default_rng(seed)

    alm = (rng.normal(size=len(ell)) + 1j * rng.normal(size=len(ell))) \
        * np.sqrt(cl[ell] / 2.0)

    # m=0 coefficients must be real for a real sky.
    m0 = emm == 0
    alm[m0] = alm[m0].real * np.sqrt(2.0)
    return alm



def rotation_indices(nside, rotation):
    """Sample the full sky through a DES footprint shifted in longitude.

    The returned index array is used as ``rotated_map = full_sky[index]``.
    Therefore, at a canonical footprint pixel ``(theta, phi)``, rotation ``r``
    samples ``(theta, phi + ROTATION_LONGITUDE_DEG[r])``. The footprint shape
    and output pixel coordinates stay fixed; only its location on the
    full-sky simulation changes. No latitude reflection/parity flip is used.
    """
    angle = np.deg2rad(ROTATION_LONGITUDE_DEG[rotation])
    out = np.empty(hp.nside2npix(nside), dtype=np.int64)

    for start in range(0, len(out), 131072):
        pix = np.arange(start, min(start + 131072, len(out)))
        theta, phi = hp.pix2ang(nside, pix)

        out[pix] = hp.ang2pix(nside, theta, np.mod(phi + angle, 2 * np.pi))

    return out



def smoothing_window(lmax, scale_arcmin, kernel):
    """Harmonic window for a spherical top-hat radius or Gaussian FWHM."""
    angle = np.deg2rad(scale_arcmin / 60.0)

    if kernel == "gaussian":
        return hp.gauss_beam(angle, lmax=lmax)

    ell = np.arange(lmax + 1)
    window = np.ones(lmax + 1)
    l = ell[1:]
    x = np.cos(angle)

    window[1:] = (
        eval_legendre(l - 1, x) - eval_legendre(l + 1, x)
    ) / ((2 * l + 1) * (1 - x))

    return window



def read_mask(path, nside):
    mask = np.load(path, allow_pickle=False)
    if hp.npix2nside(mask.size) != nside:
        mask = hp.ud_grade(mask.astype(float), nside)
    return mask >= 0.5



def wl_bin_groups(spec, n_output_bins):
    """Return input bins, n_eff weights, and merged shape-noise variance."""
    groups = [[0], [1], [2], [3]] if n_output_bins == 4 else [[0, 1], [2, 3]]

    neff = np.asarray(spec["neff"], dtype=float)
    sigma_e = np.asarray(spec["sigma_e_component"], dtype=float)

    output = []
    for group in groups:
        weights = neff[group] / neff[group].sum()
        variance = np.sum(neff[group] * sigma_e[group] ** 2) / neff[group].sum() ** 2
        output.append((group, weights, variance))

    return output


# =============================================================================
# Build the observed survey fields
# =============================================================================


def build_fields(args, config, rotation):
    """
    Build all noisy WL kappa fields.

    Each output field is simply

        fields[name] = {"map": ..., "mask": ..., "noise_cl": ...}

    so the rest of the script can stay very explicit.
    """
    fields = {}
    ell = np.arange(args.lmax + 1)
    pixwin = hp.pixwin(args.nside, lmax=args.lmax)
    bandpass = (ell >= args.lmin).astype(float)
    map_dir = args.root / "maps_z2" / args.sim

    def load_signal(name):
        path = map_dir / f"{name}_nside1024_lmax2048.fits"
        m = hp.read_map(path, dtype=np.float64)

        # Diagnostic lower-NSIDE runs only.
        if args.nside != 1024:
            alm = hp.map2alm(m, lmax=args.lmax, iter=3)
            alm *= 1.0
            alm = hp.almxfl(
                alm,
                pixwin / hp.pixwin(1024, lmax=args.lmax),
            )
            m = hp.alm2map(alm, args.nside, lmax=args.lmax)

        return m[rotation]

    def finish_field(m, mask):
        """Apply ell cut, subtract observed mean, and zero outside the mask."""
        alm = hp.map2alm(m, lmax=args.lmax, iter=3)
        alm = hp.almxfl(alm, bandpass)
        m = hp.alm2map(alm, args.nside, lmax=args.lmax)

        m -= np.mean(m[mask])
        m[~mask] = 0.0
        return m

    # -------------------------------------------------------------------------
    # Weak lensing
    # -------------------------------------------------------------------------
    for survey in args.wl:
        spec = config["wl"][survey]
        mask = read_mask(spec["mask"], args.nside)

        # Draw the four original bins first. This makes the 2-bin and 4-bin
        # versions exactly paired, because the same fine-bin noise is reused.
        fine_maps = []

        for j in range(4):
            noise_cl = (
                spec["sigma_e_component"][j] ** 2
                / (spec["neff"][j] * (180 * 60 / np.pi) ** 2)
                * pixwin**2
            )
            noise_cl[:2] = 0.0

            m = load_signal(f'{spec["prefix"]}_bin{j + 1}_kappa_born')

            if not args.noiseless:
                noise = gaussian_alm(
                    noise_cl,
                    seed_for(
                        args.seed,
                        args.sim,
                        args.rotation,
                        args.noise_id,
                        survey,
                        j,
                    ),
                )
                m += hp.alm2map(noise, args.nside, lmax=args.lmax)

            fine_maps.append(m)

        # Merge 4 -> 2 bins if requested.
        for j, (group, weights, variance) in enumerate(wl_bin_groups(spec, args.wl_bins)):
            m = np.zeros(hp.nside2npix(args.nside))
            for i, weight in zip(group, weights):
                m += weight * fine_maps[i]

            noise_cl = (
                variance / (180 * 60 / np.pi) ** 2 * pixwin**2 * bandpass
            )

            name = f"{survey}_{j + 1}"
            fields[name] = {
                "map": finish_field(m, mask),
                "mask": mask,
                "noise_cl": noise_cl,
            }

    # CMB lensing is commented out for WL-only graph-ST mocks:
    # cmb_signal = load_signal("cmbkappa_born")
    # for survey in args.cmb:
    #     spec = config["cmb"][survey]
    #     table = np.loadtxt(spec["nlkk"])
    #     noise_cl = np.interp(ell, table[:, 0], table[:, 1]) * pixwin**2
    #     noise_cl[: args.lmin] = 0.0
    #     m = cmb_signal.copy()
    #     if not args.noiseless:
    #         noise = gaussian_alm(
    #             noise_cl,
    #             seed_for(args.seed, args.sim, args.rotation, args.noise_id, survey),
    #         )
    #         m += hp.alm2map(noise, args.nside, lmax=args.lmax)
    #     mask = read_mask(spec["mask"], args.nside)
    #     fields[survey] = {
    #         "map": finish_field(m, mask), "mask": mask, "noise_cl": noise_cl,
    #     }

    return fields


def save_wl_maps(args, fields, output_dir):
    """Save unsmoothed, masked RING kappa maps for load_healpix_one_map()."""
    map_dir = output_dir / "maps"
    map_dir.mkdir(parents=True, exist_ok=True)
    for survey in args.wl:
        mask_path = map_dir / f"{survey}_mask.npy"
        _save_npy_atomic(mask_path, fields[f"{survey}_1"]["mask"])
        for i in range(args.wl_bins):
            path = map_dir / f"{survey}_bin{i}_kappa.npy"
            _save_npy_atomic(path, fields[f"{survey}_{i + 1}"]["map"].astype(np.float32))


def _save_npy_atomic(path, array):
    """Do not leave a complete-looking map if a job is interrupted mid-write."""
    temp = path.with_suffix(".npy.tmp")
    with temp.open("wb") as stream:
        np.save(stream, array, allow_pickle=False)
    temp.replace(path)


def load_cosmology(args, sim):
    """Load and validate the cosmology associated with one Gower simulation."""
    complete_file = args.root / "maps_z2" / sim / "complete.json"
    with complete_file.open() as stream:
        complete = json.load(stream)

    cosmology = complete.get("cosmology")
    if not isinstance(cosmology, dict) or not cosmology:
        raise ValueError(
            f"Missing or invalid 'cosmology' dictionary in {complete_file}"
        )
    return cosmology


def save_json_atomic(path, data):
    """Write JSON atomically so interrupted jobs cannot leave truncated output."""
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    temp.replace(path)


def metadata_rotation_is_current(path, rotation, noise_id):
    """Reject completed folders made with an incompatible rotation scheme.

    Legacy rotation 0 is safe because both the old and new conventions use
    the identity mapping. Legacy rotations 1--3 must be recomputed.
    """
    try:
        metadata = json.loads(path.read_text())
        if int(metadata["rotation"]) != rotation \
                or int(metadata["noise_id"]) != noise_id:
            return False
        scheme = metadata.get("rotation_scheme")
        if scheme is None:
            return rotation == 0
        return (
            scheme == ROTATION_SCHEME
            and np.isclose(
                float(metadata["rotation_longitude_deg"]),
                ROTATION_LONGITUDE_DEG[rotation],
            )
        )
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return False


def statistics_file_is_current(path, surveys, realization_tag):
    """Recognize the nested survey -> realization statistics schema."""
    if not path.exists():
        return False
    try:
        with np.load(path, allow_pickle=True) as archive:
            if set(archive.files) != set(surveys):
                return False
            for survey in surveys:
                survey_data = archive[survey].item()
                realization = survey_data[realization_tag]
                if "scales_arcmin" not in realization \
                        or "sbi_vector" not in realization:
                    return False
    except (OSError, ValueError, KeyError, TypeError, AttributeError, EOFError):
        return False
    return True


# =============================================================================
# Mask handling
# =============================================================================


def smooth_mask(mask, window, nside, lmax, tolerance):
    """
    Keep pixels sufficiently far from the mask boundary for this smoothing scale.

    A pixel is accepted when smoothing the binary mask gives approximately one.
    """
    alm = hp.map2alm(mask.astype(float), lmax=lmax, iter=3)
    coverage = hp.alm2map(hp.almxfl(alm, window), nside, lmax=lmax)
    return mask & (np.abs(coverage - 1.0) <= tolerance)



def require_neighbours_in_mask(mask, nside):
    """For peak/MF measurements, require the direct neighbours to be unmasked."""
    pix = np.arange(len(mask))
    neighbours = hp.get_all_neighbours(nside, pix)
    good_neighbours = np.all((neighbours < 0) | mask[np.maximum(neighbours, 0)], axis=0)
    return mask & good_neighbours


def mask_digest(mask):
    """Short content hash used to invalidate stale survey-mask caches."""
    packed = np.packbits(np.asarray(mask, dtype=bool), bitorder="little")
    return hashlib.sha256(packed.tobytes()).hexdigest()[:16]


def load_or_build_scale_masks(args, survey, mask, digest, window, scale):
    """Cache scale-dependent valid masks across bins, mocks, and array tasks."""
    cache_dir = args.output / "_mask_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    scale_tag = f"{float(scale):g}".replace(".", "p")
    tolerance_tag = f"{args.edge_tolerance:.8g}".replace(".", "p")
    cache_file = cache_dir / (
        f"v1_{survey}_n{args.nside}_l{args.lmax}_{args.kernel}_"
        f"s{scale_tag}_tol{tolerance_tag}_{digest}.npz"
    )

    def load_cache():
        with np.load(cache_file, allow_pickle=False) as cached:
            npix = int(cached["npix"])
            if npix != mask.size:
                raise ValueError("cached mask has the wrong pixel count")
            valid = np.unpackbits(
                cached["valid"], count=npix, bitorder="little"
            ).astype(bool, copy=False)
            neighbour_safe = np.unpackbits(
                cached["neighbour_safe"], count=npix, bitorder="little"
            ).astype(bool, copy=False)
        return valid, neighbour_safe

    if cache_file.exists():
        try:
            return load_cache()
        except (OSError, ValueError, KeyError, EOFError):
            pass

    valid = smooth_mask(
        mask, window, args.nside, args.lmax, args.edge_tolerance,
    )
    neighbour_safe = require_neighbours_in_mask(valid, args.nside)

    # Unique temporary names plus atomic replacement make simultaneous Slurm
    # array writers safe. At worst, the first wave computes the same cache more
    # than once; later mocks load it directly.
    task = os.environ.get("SLURM_ARRAY_TASK_ID", "local")
    temp = cache_file.with_name(
        f".{cache_file.name}.{task}.{os.getpid()}.tmp"
    )
    try:
        with temp.open("wb") as stream:
            np.savez(
                stream,
                npix=np.int64(mask.size),
                valid=np.packbits(valid, bitorder="little"),
                neighbour_safe=np.packbits(neighbour_safe, bitorder="little"),
            )
        temp.replace(cache_file)
    finally:
        if temp.exists():
            temp.unlink()

    return valid, neighbour_safe


# =============================================================================
# Moments
# =============================================================================


def measure_moments(names, maps, masks, nside):
    """All second- and third-order zero-lag moments of the selected fields."""
    stats = {}

    for order in [2, 3]:
        for combo in itertools.combinations_with_replacement(names, order):
            mask = np.logical_and.reduce([masks[name] for name in set(combo)])

            values = {}
            for name in set(combo):
                values[name] = maps[name][mask].astype(float)
                values[name] -= values[name].mean()

            moment = np.mean(np.prod([values[name] for name in combo], axis=0))
            key = f"moment{order}/" + "+".join(combo)
            stats[key] = np.array([moment, mask.sum() * hp.nside2pixarea(nside)])

    return stats


# =============================================================================
# Peaks
# =============================================================================


def peak_histogram(field, mask, nside, threshold_edges):
    """Histogram local maxima of a standardized field."""
    mean = np.mean(field[mask])
    rms = np.std(field[mask])
    nu = (field - mean) / rms

    peak_edges = np.r_[-np.inf, threshold_edges, np.inf]
    hist = np.zeros(len(peak_edges) - 1, dtype=np.int64)

    # Chunking only avoids constructing the full NSIDE=1024 neighbour table.
    for start in range(0, len(field), 131072):
        pix = np.arange(start, min(start + 131072, len(field)))
        pix = pix[mask[pix]]

        neighbours = hp.get_all_neighbours(nside, pix)
        is_peak = np.all(
            (neighbours < 0)
            | (field[pix][None, :] > field[np.maximum(neighbours, 0)]),
            axis=0,
        )

        hist += np.histogram(nu[pix[is_peak]], peak_edges)[0]

    area = mask.sum() * hp.nside2pixarea(nside)
    return {
        "mean": mean,
        "rms": rms,
        "peaks": hist,
        "peaks_per_sr": hist / area,
    }


# =============================================================================
# Minkowski functionals -- SAME finite-difference estimator as old pipeline
# =============================================================================


def minkowski_finite_difference(
    field,
    mask,
    nside,
    n_bins=14,
    nu_min=-3.5,
    nu_max=3.5,
    eps=1e-30,
):
    """
    Compute V0, V1, V2 using the existing eStats-like pixel estimator.

    This deliberately follows the old production `fast=True` implementation:

      * normalize the map by its rms inside the mask;
      * use the four direct HEALPix neighbours to form finite differences;
      * apply finite differences again for second derivatives;
      * approximate the delta function around each threshold by a finite bin.

    We intentionally DO NOT replace these derivatives with spherical-harmonic
    derivatives.  This keeps the definition of the statistic consistent with
    the existing SBI pipeline.

    The raw finite differences are also left in the same eStats convention as
    the old code (i.e. no division by an angular pixel separation).
    """
    field = np.asarray(field, dtype=np.float32)
    mask = mask.astype(bool) & np.isfinite(field)

    mean = np.mean(field[mask])
    rms = np.std(field[mask])
    f_all = ((field - mean) / rms).astype(np.float32)

    npix = len(field)
    pix = np.arange(npix, dtype=np.int64)

    # Four direct neighbours. This is exactly the convention used in the old
    # minkowski_healpy_estats_fast routine.
    nb4 = hp.get_all_neighbours(nside, pix)[[1, 3, 5, 7]]

    valid = np.all(nb4 >= 0, axis=0)
    valid &= mask
    valid &= np.all(mask[nb4.clip(min=0)], axis=0)

    pix = pix[valid]
    nb4 = nb4[:, valid]

    # First finite differences.
    dphi = np.zeros(npix, dtype=np.float32)
    dtheta = np.zeros(npix, dtype=np.float32)

    dphi[pix] = -f_all[nb4[0]] + f_all[nb4[2]]
    dtheta[pix] = -f_all[nb4[3]] + f_all[nb4[1]]

    # Second finite differences.
    nb4_second = hp.get_all_neighbours(nside, pix)[[1, 3, 5, 7]]

    dphi_dtheta = -dphi[nb4_second[3]] + dphi[nb4_second[1]]
    dtheta_dtheta = -dtheta[nb4_second[3]] + dtheta[nb4_second[1]]
    dphi_dphi = -dphi[nb4_second[0]] + dphi[nb4_second[2]]

    dt = dtheta[pix]
    dp = dphi[pix]

    grad2 = dt**2 + dp**2
    grad = np.sqrt(grad2)

    curvature = (
        2.0 * dp * dphi_dtheta * dt
        - dp**2 * dtheta_dtheta
        - dt**2 * dphi_dphi
    ) / (grad2 + eps)

    f = f_all[pix]
    thresholds = np.linspace(nu_min, nu_max, n_bins)
    delta_nu = thresholds[1] - thresholds[0]

    V0 = np.zeros(n_bins, dtype=np.float32)
    V1 = np.zeros(n_bins, dtype=np.float32)
    V2 = np.zeros(n_bins, dtype=np.float32)

    for i, threshold in enumerate(thresholds):
        V0[i] = np.sum(f >= threshold)

        delta = (
            (f > threshold - 0.5 * delta_nu)
            & (f <= threshold + 0.5 * delta_nu)
        )

        V1[i] = np.sum(grad[delta])
        V2[i] = np.sum(curvature[delta])

    return {
        "mean": mean,
        "rms": rms,
        "nu": thresholds,
        "V0": V0,
        "V1": V1,
        "V2": V2,
    }


# =============================================================================
# Main measurement loop
# =============================================================================


def measure_statistics(args, fields, scratch_dir):
    """Return statistics grouped as survey -> scale -> statistic."""
    results = {
        wl: {"scales_arcmin": {}}
        for wl in args.wl
    }
    vectors = {wl: [] for wl in args.wl}
    labels = {wl: [] for wl in args.wl}
    threshold_edges = np.linspace(-3.5, 3.5, args.threshold_bins + 1)

    # Every tomographic bin of a given survey must share one footprint. Check
    # this once, then use one scale-dependent mask for all bins/combinations.
    survey_masks = {}
    survey_mask_digests = {}
    for wl in args.wl:
        names = [f"{wl}_{i + 1}" for i in range(args.wl_bins)]
        mask = np.asarray(fields[names[0]]["mask"], dtype=bool)
        for name in names[1:]:
            other = np.asarray(fields[name]["mask"], dtype=bool)
            if other is not mask and not np.array_equal(other, mask):
                raise RuntimeError(
                    f"Tomographic masks differ within survey {wl!r}"
                )
        survey_masks[wl] = mask
        survey_mask_digests[wl] = mask_digest(mask)

    def short_name(field_name, survey):
        return f"bin{field_name.removeprefix(survey + '_')}"

    def append_vector(survey, scale, statistic, combo, values):
        for i, value in enumerate(np.atleast_1d(values)):
            suffix = "" if np.ndim(values) == 0 else f"/{i}"
            labels[survey].append(
                f"scale_{scale:g}arcmin/{statistic}/{combo}{suffix}"
            )
            vectors[survey].append(float(value))

    for scale in args.scales:
        print(f"smoothing scale = {scale:g} arcmin", flush=True)
        window = smoothing_window(args.lmax, scale, args.kernel)
        scale_key = int(scale) if float(scale).is_integer() else float(scale)

        # Smooth every field once, save it to scratch, and reopen it as a
        # memory-mapped array. This keeps the large smoothed maps off RAM.
        scale_dir = scratch_dir / f"smooth_{scale:g}arcmin"
        scale_dir.mkdir(parents=True, exist_ok=True)
        smoothed, valid_masks, analysis_masks, smooth_files = {}, {}, {}, []

        for name, info in fields.items():
            alm = hp.map2alm(info["map"], lmax=args.lmax, iter=3)
            smooth_map = hp.alm2map(
                hp.almxfl(alm, window), args.nside, lmax=args.lmax,
            )
            path = scale_dir / f"{name}.npy"
            np.save(path, smooth_map.astype(np.float32))
            smooth_files.append(path)
            smoothed[name] = np.load(path, mmap_mode="r")
            del smooth_map, alm

        # These masks depend only on survey geometry and scale, not on the
        # cosmology, rotation, noise realization, or tomographic bin.
        for wl in args.wl:
            valid, neighbour_safe = load_or_build_scale_masks(
                args, wl, survey_masks[wl], survey_mask_digests[wl],
                window, scale,
            )
            analysis_masks[wl] = neighbour_safe
            for i in range(args.wl_bins):
                valid_masks[f"{wl}_{i + 1}"] = valid

        for wl in args.wl:
            names = [f"{wl}_{i + 1}" for i in range(args.wl_bins)]
            scale_result = {
                "moments": {"second": {}, "third": {}},
                "peaks": {},
                "minkowski": {},
            }
            results[wl]["scales_arcmin"][scale_key] = scale_result

            moments = measure_moments(names, smoothed, valid_masks, args.nside)
            for key, value in moments.items():
                moment_name, field_names = key.split("/", 1)
                order = "second" if moment_name == "moment2" else "third"
                combo_name = "*".join(
                    short_name(name, wl) for name in field_names.split("+")
                )
                scale_result["moments"][order][combo_name] = {
                    "value": float(value[0]),
                    "area_sr": float(value[1]),
                }
                append_vector(
                    wl, scale, f"moments/{order}", combo_name, value[0]
                )

            # Peaks and MFs of single bins and sums of WL tomographic bins.
            combos = [(name,) for name in names]
            combos += list(itertools.combinations(names, 2))
            if args.sum_order >= 3:
                combos += list(itertools.combinations(names, 3))
            if args.sum_order == 99 and len(names) > 3:
                combos.append(tuple(names))

            for combo in combos:
                mask = analysis_masks[wl]
                summed_field = np.sum([smoothed[name] for name in combo], axis=0)
                combo_name = "+".join(short_name(name, wl) for name in combo)

                peaks = peak_histogram(
                    summed_field, mask, args.nside, threshold_edges,
                )
                mf = minkowski_finite_difference(
                    summed_field, mask, args.nside,
                    n_bins=args.threshold_bins, nu_min=-3.5, nu_max=3.5,
                )

                scale_result["peaks"][combo_name] = {
                    "mean": float(peaks["mean"]),
                    "rms": float(peaks["rms"]),
                    "counts": np.asarray(peaks["peaks"]),
                    "counts_per_sr": np.asarray(peaks["peaks_per_sr"]),
                    "threshold_edges": threshold_edges.copy(),
                }
                scale_result["minkowski"][combo_name] = {
                    "thresholds": np.asarray(mf["nu"]),
                    "V0": np.asarray(mf["V0"]),
                    "V1": np.asarray(mf["V1"]),
                    "V2": np.asarray(mf["V2"]),
                }

                vector_outputs = {
                    "peaks/mean": peaks["mean"],
                    "peaks/rms": peaks["rms"],
                    "peaks/counts_per_sr": peaks["peaks_per_sr"],
                    "minkowski/V0": mf["V0"],
                    "minkowski/V1": mf["V1"],
                    "minkowski/V2": mf["V2"],
                }
                for statistic, values in vector_outputs.items():
                    append_vector(wl, scale, statistic, combo_name, values)

        # Drop the mmap handles, then remove this scale from scratch.
        smoothed.clear()
        for path in smooth_files:
            path.unlink()
        scale_dir.rmdir()

    for wl in args.wl:
        all_values = np.asarray(vectors[wl])
        all_labels = np.asarray(labels[wl], dtype=str)
        keep = np.asarray([
            float(label.split("arcmin/", 1)[0].removeprefix("scale_")) >= 10
            for label in all_labels
        ])
        results[wl]["data_vector"] = {
            "values": all_values,
            "labels": all_labels,
        }
        results[wl]["sbi_vector"] = {
            "values": all_values[keep],
            "labels": all_labels[keep],
            "minimum_scale_arcmin": 10,
            "included_scales_arcmin": np.asarray([
                scale for scale in args.scales if scale >= 10
            ]),
        }

    return results


# =============================================================================
# Choose simulations
# =============================================================================


def completed_simulations(args):
    """Return valid completed simulations under ROOT/maps_z2 in stable order."""
    map_root = args.root / "maps_z2"
    sims = sorted(
        p.name for p in map_root.iterdir()
        if p.is_dir()
        and p.name not in INVALID_SIMULATIONS
        and (p / "complete.json").exists()
    )
    if not sims:
        raise RuntimeError(f"No completed simulations found in {map_root}")
    return sims


def select_array_task(args, task_id, expected_sims=None):
    """Map one array index to (simulation, rotation, noise_id)."""
    sims = completed_simulations(args)
    n_sims = len(sims)
    if expected_sims is not None and n_sims != expected_sims:
        raise RuntimeError(
            f"Expected {expected_sims} completed simulations, found {n_sims}. "
            "Update the Slurm array bounds before submitting."
        )

    total_tasks = len(REALIZATION_GRID) * n_sims
    if task_id < 0 or task_id >= total_tasks:
        raise ValueError(
            f"array task {task_id} is outside [0, {total_tasks - 1}]"
        )

    realization, sim_index = divmod(task_id, n_sims)
    rotation, noise_id = REALIZATION_GRID[realization]
    return sims[sim_index], sim_index, rotation, noise_id, total_tasks


def simulation_list(args, mpi_size):
    """Choose simulations with simple serial/MPI behaviour.

    Plain Python (mpi_size == 1): run only CONFIG.sim.
    MPI (mpi_size > 1): discover every completed simulation under maps_z2.
    """
    if mpi_size == 1:
        return [args.sim]

    return completed_simulations(args)


# =============================================================================
# Run simulations
# =============================================================================


def parse_cli_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Generate noisy WL maps and summary statistics."
    )
    parser.add_argument(
        "--out_dir", "--out-dir",
        type=Path,
        default=CONFIG.output,
        help=(
            "Output root. Each simulation/rotation/noise realization is saved "
            "in a subdirectory below this path."
        ),
    )
    parser.add_argument(
        "--scratch_dir", "--scratch-dir",
        type=Path,
        default=CONFIG.scratch,
        help="Temporary directory used for memory-mapped smoothed maps.",
    )
    parser.add_argument(
        "--array-task-id",
        type=int,
        default=None,
        help=(
            "Map this task ID across all completed simulations and the eight "
            "rotation/noise realizations. Intended for Slurm arrays."
        ),
    )
    parser.add_argument(
        "--expected-sims",
        type=int,
        default=None,
        help="Fail if the discovered simulation count differs from this value.",
    )
    parser.add_argument("--sim-index", type=int, default=None)
    parser.add_argument(
        "--rotation", type=int, choices=range(N_ROTATIONS), default=None,
    )
    parser.add_argument(
        "--noise-id", type=int,
        choices=range(N_NOISE_REALIZATIONS), default=None,
    )
    return parser.parse_args(argv)


def get_comm():
    """Use MPI when available; allow a single-process run without libmpi."""
    try:
        from mpi4py import MPI
    except (ImportError, OSError, RuntimeError) as exc:
        # Without libmpi, an MPI launch would give every rank the entire serial
        # job and make them overwrite the same files. Fail explicitly instead.
        size_vars = ("PMI_SIZE", "PMIX_SIZE", "OMPI_COMM_WORLD_SIZE", "SLURM_STEP_NUM_TASKS")
        multi_rank = any(int(os.environ.get(key, "1")) > 1 for key in size_vars)
        multi_rank |= "SLURM_PROCID" in os.environ and int(os.environ.get("SLURM_NTASKS", "1")) > 1
        if multi_rank:
            raise RuntimeError("MPI launch requires a working mpi4py and libmpi installation") from exc

        class SerialComm:
            def Get_rank(self): return 0
            def Get_size(self): return 1
            def Barrier(self): pass

        print(f"MPI unavailable ({exc.__class__.__name__}); running serially", flush=True)
        return SerialComm()
    return MPI.COMM_WORLD


def main(argv=None):
    cli = parse_cli_args(argv)
    args = SimpleNamespace(**vars(CONFIG))
    args.output = cli.out_dir.expanduser()
    args.scratch = cli.scratch_dir.expanduser()
    if cli.rotation is not None:
        args.rotation = cli.rotation
    if cli.noise_id is not None:
        args.noise_id = cli.noise_id
    if args.wl_bins not in (2, 4):
        raise ValueError("wl_bins must be 2 or 4")
    config = json.loads(args.survey_config.read_text())

    comm = get_comm()
    rank = comm.Get_rank()
    size = comm.Get_size()

    if cli.array_task_id is not None:
        if size != 1:
            raise ValueError("--array-task-id must be run with one process")
        if cli.sim_index is not None or cli.rotation is not None \
                or cli.noise_id is not None:
            raise ValueError(
                "--array-task-id cannot be combined with --sim-index, "
                "--rotation, or --noise-id"
            )
        sim, sim_index, rotation_id, noise_id, total_tasks = select_array_task(
            args, cli.array_task_id, cli.expected_sims,
        )
        args.rotation = rotation_id
        args.noise_id = noise_id
        sims = [sim]
    elif cli.sim_index is not None:
        if size != 1:
            raise ValueError("--sim-index must be run with one process")
        all_sims = completed_simulations(args)
        if cli.expected_sims is not None and len(all_sims) != cli.expected_sims:
            raise RuntimeError(
                f"Expected {cli.expected_sims} completed simulations, "
                f"found {len(all_sims)}"
            )
        if cli.sim_index < 0 or cli.sim_index >= len(all_sims):
            raise ValueError(
                f"sim-index must be in [0, {len(all_sims) - 1}]"
            )
        sims = [all_sims[cli.sim_index]]
    else:
        # Plain Python runs CONFIG.sim; MPI distributes all completed sims.
        sims = simulation_list(args, size)

    if rank == 0:
        print(f"output root: {args.output}", flush=True)
        print(f"scratch root: {args.scratch}", flush=True)
        if cli.array_task_id is not None:
            print(
                f"array task {cli.array_task_id}/{total_tasks - 1}: "
                f"sim_index={sim_index} sim={sims[0]} "
                f"rotation={args.rotation} "
                f"longitude={ROTATION_LONGITUDE_DEG[args.rotation]:g}deg "
                f"noise_id={args.noise_id}",
                flush=True,
            )
        elif size == 1:
            print(f"serial mode: {sims[0]}", flush=True)
        else:
            print(f"MPI mode: {len(sims)} simulations on {size} ranks", flush=True)

    # Rotation is identical for every simulation handled by this rank.
    rotation = rotation_indices(args.nside, args.rotation)

    # Rank r handles r, r+size, r+2*size, ...
    for isim in range(rank, len(sims), size):
        sim = sims[isim]
        args.sim = sim

        print(
            f"[rank {rank}] [{isim + 1}/{len(sims)}] {sim}",
            flush=True,
        )

        tag = f"{sim}_r{args.rotation}_n{args.noise_id}"
        scratch_dir = args.scratch / tag
        output_dir = args.output / tag
        output_file = output_dir / "statistics.npz"
        cosmology_file = output_dir / "cosmology.json"
        completion_file = output_dir / "complete.json"
        metadata_file = output_dir / "metadata.json"
        map_dir = output_dir / "maps"
        map_files = [map_dir / f"{wl}_mask.npy" for wl in args.wl]
        map_files += [
            map_dir / f"{wl}_bin{i}_kappa.npy"
            for wl in args.wl for i in range(args.wl_bins)
        ]

        # Save the simulation parameters even when maps/statistics from an
        # earlier run already exist, so old outputs can be upgraded cheaply.
        output_dir.mkdir(parents=True, exist_ok=True)
        cosmology = load_cosmology(args, sim)
        save_json_atomic(cosmology_file, cosmology)

        output_is_complete = (
            statistics_file_is_current(output_file, args.wl, tag)
            and all(p.exists() for p in map_files)
            and metadata_rotation_is_current(
                metadata_file, args.rotation, args.noise_id,
            )
            and cosmology_file.exists()
        )
        if output_is_complete:
            # Backfill a completion marker for outputs made by older versions.
            # It is written last for new outputs, but never trusted without
            # validating the actual maps, metadata, cosmology, and statistics.
            if not completion_file.exists():
                save_json_atomic(completion_file, {
                    "status": "complete",
                    "sim": sim,
                    "rotation": args.rotation,
                    "rotation_longitude_deg": ROTATION_LONGITUDE_DEG[args.rotation],
                    "rotation_scheme": ROTATION_SCHEME,
                    "noise_id": args.noise_id,
                    "realization": tag,
                })
            print(f"[rank {rank}] already done: {output_dir}", flush=True)
            continue

        scratch_dir.mkdir(parents=True, exist_ok=True)

        print(f"[rank {rank}] building observed fields", flush=True)
        fields = build_fields(args, config, rotation)
        print(f"[rank {rank}] saving WL kappa maps", flush=True)
        save_wl_maps(args, fields, output_dir)

        print(f"[rank {rank}] measuring statistics", flush=True)
        result = measure_statistics(args, fields, scratch_dir)
        archive = {
            wl: np.asarray({tag: result[wl]}, dtype=object)
            for wl in args.wl
        }

        temp_file = output_file.with_suffix(".npz.tmp")
        with temp_file.open("wb") as stream:
            np.savez(stream, **archive)
        temp_file.replace(output_file)

        metadata = {
            "sim": sim,
            "rotation": args.rotation,
            "rotation_longitude_deg": ROTATION_LONGITUDE_DEG[args.rotation],
            "rotation_scheme": ROTATION_SCHEME,
            "noise_id": args.noise_id,
            "array_task_id": cli.array_task_id,
            "cosmology_file": cosmology_file.name,
            "cosmology": cosmology,
            "wl": args.wl,
            "wl_bins": args.wl_bins,
            "map_ordering": "RING",
            "map_dtype": "float32",
            "map_format": "maps/{survey}_bin{bin_index}_kappa.npy (bin_index is zero-based)",
            "mask_format": "maps/{survey}_mask.npy (bool; same RING ordering)",
            "map_contents": "masked noisy kappa after ell cut and observed-footprint mean subtraction",
            "scales": args.scales,
            "kernel": args.kernel,
            "sum_order": args.sum_order,
            "lmin": args.lmin,
            "lmax": args.lmax,
            "nside": args.nside,
            "noiseless": args.noiseless,
            "statistics_schema": "survey/realization/scale_arcmin/statistic/v1",
            "statistics_requires_allow_pickle": True,
            "mask_cache": str(args.output / "_mask_cache"),
            "data_vector_size": {
                wl: int(result[wl]["data_vector"]["values"].size)
                for wl in args.wl
            },
            "sbi_vector_size": {
                wl: int(result[wl]["sbi_vector"]["values"].size)
                for wl in args.wl
            },
            "mf_estimator": "finite_difference_estats",
            "mpi_size": size,
            "mpi_rank": rank,
        }
        save_json_atomic(metadata_file, metadata)
        # Completion marker must be the final output written. A folder left
        # without a valid marker/output set is treated as partial on restart.
        save_json_atomic(completion_file, {
            "status": "complete",
            "sim": sim,
            "rotation": args.rotation,
            "rotation_longitude_deg": ROTATION_LONGITUDE_DEG[args.rotation],
            "rotation_scheme": ROTATION_SCHEME,
            "noise_id": args.noise_id,
            "realization": tag,
        })

        # Per-scale scratch maps are already removed by measure_statistics().
        try:
            scratch_dir.rmdir()
        except OSError:
            pass

        print(f"[rank {rank}] done: {output_file}", flush=True)

    comm.Barrier()


if __name__ == "__main__":
    main()
