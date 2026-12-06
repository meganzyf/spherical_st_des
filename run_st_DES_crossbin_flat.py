"""Matched flat-sky analogue of run_st_DES_crossbin_ducc.py.

Place beside the original runner and run:
    python run_st_DES_crossbin_flat.py --config config/config_flat.yml

The original runner supplies DES-HDF5 loading/preprocessing and queue, sharding,
path and atomic-save helpers. NG realization directories are loaded directly
from their saved RING kappa maps, mask and cosmology.json. Cl is not calculated
or saved; reuse the graph runner's output. The flat backend ports somapy.harmonic._stats:
five orientations, the same multiresolution bandlimits, scale/angle indexing,
unsubtracted covariances and 4*pi normalization. Only wavelet synthesis/analysis
and spatial quadrature change. The matched mode uses WPH patch selection,
direct harmonic projection and native HEALPix pooling. Requires numpy, scipy, healpy, pyyaml and the
original runner's dependencies; JAX is optional and needs no custom ducc build.

Kernel (angles in radians):
    kappa_j(|L|-radial_shift)/sqrt(2*pi) * (1/sqrt(2)-cos(2*(phi_L-gamma)))
where gamma = 2*pi*g/5. The supplied derivation specifies N=3 only.

Projection and finite boundaries remain estimator differences: matching the
scattering algebra alone does not establish a pure curvature comparison.
Saved statistic keys are S1, P00, C01, C11 and flat_st; redundant S2-S4 and st
aliases are omitted from files.
"""
import os

_WORKERS = max(1, int(os.environ.get("TOMO_WORKERS", "4")))
_CPUS = int(os.environ.get("SLURM_CPUS_PER_TASK", os.environ.get(
    "SLURM_CPUS_ON_NODE", os.environ.get("OMP_NUM_THREADS", "16"))))
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, str(max(1, _CPUS // _WORKERS)))

import argparse
import gc
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import timeit
import traceback
import warnings

import healpy as hp
import numpy as np
from scipy import fft
import yaml

MATCHED_HARMONIC_SHA256 = "16beef43f7e52d776235036b7260e03954b6369fdbce5ab18cefc4dbce10bb84"
_UNSAVED_STAT_KEYS = frozenset(("st", "S2", "S3", "S4", "cl", "Cl"))


def _k_lam(L, lam=2.0, quad_iters=300):
    """Same integer-ell radial table and endpoint quadrature as somapy.harmonic."""
    def part(a, b):
        if a == b:
            return 0.0
        h = (b - a) / quad_iters
        t = a + h * np.arange(quad_iters + 1)
        keep = ~np.isin(t[:-1], [1 / lam, 1.0]) & ~np.isin(t[1:], [1 / lam, 1.0])
        x = (t - 1 / lam) * (2 * lam / (lam - 1)) - 1
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            f = np.exp(-2 / (1 - x**2)) / t
        return np.sum(((f[:-1] + f[1:]) * h / 2)[keep])
    J = int(np.ceil(np.log(L) / np.log(lam)))
    k, norm = np.zeros((J + 2, L)), part(1 / lam, 1.0)
    for j in range(J + 2):
        for ell in range(L):
            if ell < lam ** (j - 1):
                k[j, ell] = 1
            elif ell <= lam**j:
                k[j, ell] = part(ell / lam**j, 1.0) / norm
    return k


def _geometry(nside, cell_nside, cell, size, pixel_rad):
    """Same nearest-neighbor gnomonic sampling as hp.gnomview, without plotting."""
    lon, lat = hp.pix2ang(cell_nside, cell, lonlat=True)
    proj = hp.projector.GnomonicProj(rot=(lon, lat), xsize=int(size), ysize=int(size),
                                    reso=np.rad2deg(pixel_rad) * 60, flipconv="astro")
    x, y = proj.ij2xy()
    v = proj.xy2vec(x, y)
    pix = hp.vec2pix(nside, *v)
    own = hp.vec2pix(cell_nside, *v) == cell
    omega = pixel_rad**2 / (1 + x*x + y*y)**1.5
    return pix, own, omega, x, y


class FlatScatterTransform:
    """Real N=3 directional scattering covariances on one padded tangent plane.

    FFT arrays use norm='forward'; spectral transfers preserve the physical
    Fourier series, including the phase shift between pixel-centered grids.
    Radial lowpass filtering precedes all downsampling. Intermediate modulus
    maps are NOT remasked: somapy applies its masks only to spatial pooling.
    """
    def __init__(self, size, pixel_rad, harmonic_lmax, N=3, J_min=7,
                 lmax_trunc=True, radial_shift=0.5, backend="numpy", device=None,
                 modulus_refinement=1, j_max=None):
        if N != 3:
            raise ValueError("The uploaded flat-wavelet derivation requires N=3")
        if backend not in {"numpy", "jax"}:
            raise ValueError("backend must be numpy or jax")
        self.L, self.N, self.ndir = int(harmonic_lmax) + 1, N, 2*N - 1
        self.J_min = int(J_min)
        full_j = int(np.ceil(np.log2(self.L)))
        self.J = full_j if j_max is None else int(j_max)
        self.modulus_refinement = modulus_refinement
        if not 1 <= self.J <= full_j:
            raise ValueError("j_max exceeds the available wavelet scales")
        if not 1 <= self.J_min < self.J:
            raise ValueError("Require 1 <= J_min < ceil(log2(harmonic_lmax+1))")
        self.backend, self.device = backend, device
        self.xp = np
        if backend == "jax":
            import jax.numpy as jnp
            self.xp = jnp
        self.size, self.period = int(size), int(size) * float(pixel_rad)
        if np.pi / pixel_rad <= harmonic_lmax + radial_shift:
            raise ValueError("Patch pixels undersample harmonic_lmax; reduce patch_pixel_arcmin")
        self.lmax_trunc, self.radial_shift = bool(lmax_trunc), float(radial_shift)
        self.Lj = {j: min(2**(j+1), self.L) for j in range(self.J_min, self.J + 1)}
        self.sizes = {Lj: min(self.size, max(4, 2*int(np.ceil(self.size*Lj/self.L/2))))
                      for Lj in set(self.Lj.values())}
        self.geoms = {Lj: ((n, n), None) for Lj, n in self.sizes.items()}
        self._radius = {}
        for n in set(self.sizes.values()):
            k = 2*np.pi*np.fft.fftfreq(n, d=self.period/n)
            self._radius[n] = np.hypot(k[:, None], k[None, :]) - self.radial_shift
        k = _k_lam(self.L)
        self.kappa = np.sqrt(np.clip(k[1:] - k[:-1], 0, None))
        gam = 2*np.pi*np.arange(self.ndir)/self.ndir
        self.filters = {}
        for j, Lj in self.Lj.items():
            n, ell = self.sizes[Lj], self._radius[self.sizes[Lj]]
            freq = np.fft.fftfreq(n, d=self.period/n)
            # Match somapy.wavelet/_steering_matrix, whose sampled gamma
            # runs from local north toward west on an astro-flipped patch.
            # hp.gnomview(flip='astro') has +x west and +y north. Matching
            # this basis is essential: treating +x as gamma=0 rotates the
            # quadrupole by 90 degrees and changes the sampled coefficients.
            # Direct spherical plane-wave tests also fix the angle's sign.
            phi = np.arctan2(freq[None, :], freq[:, None])
            radial = np.interp(ell, np.arange(self.L), self.kappa[j], left=0, right=0)
            radial *= (ell >= 2) & (ell <= Lj - 1)
            bank = radial[None] / np.sqrt(2*np.pi) * (
                1/np.sqrt(2) - np.cos(2*(phi[None] - gam[:, None, None])))
            self.filters[j] = self.put(bank)
        self.analysis_masks = {
            j: self.put(self._radius[self.sizes[self.Lj[j]]] <= (
                self.Lj[j-1] if self.lmax_trunc else self.Lj[j]) - 1)
            for j in range(self.J_min + 1, self.J + 1)}
        self._fn = self._stats
        if backend == "jax":
            import jax
            self._fn = jax.jit(self._stats)

    def put(self, x):
        if self.backend == "jax":
            import jax
            return jax.device_put(np.asarray(x), self.device)
        return np.asarray(x)

    def _fft(self, m):
        return (fft.fft2(m, norm="forward", workers=max(1, _CPUS // _WORKERS))
                if self.backend == "numpy" else self.xp.fft.fft2(m, norm="forward"))

    def _ifft(self, a):
        return (fft.ifft2(a, norm="forward", workers=max(1, _CPUS // _WORKERS))
                if self.backend == "numpy" else self.xp.fft.ifft2(a, norm="forward"))

    def _resize(self, a, n):
        """Transfer centered physical Fourier modes; even-grid Nyquist is excluded.

        All analysis/synthesis bands lie inside the per-axis Nyquist limit.
        Excluding unmatched Nyquist modes avoids ambiguous real-grid splitting.
        """
        xp, old = self.xp, a.shape[-1]
        if old == n:
            return a
        h = min((old - 1)//2, (n - 1)//2)
        c = xp.fft.fftshift(a, axes=(-2, -1))[..., old//2-h:old//2+h+1, old//2-h:old//2+h+1]
        kval = np.arange(-h, h + 1)
        phase = self.put(np.exp(1j*np.pi*(kval[:, None] + kval[None, :])*(1/n - 1/old)))
        c = c * phase
        out = xp.zeros(a.shape[:-2] + (n, n), dtype=a.dtype)
        idx = (..., slice(n//2-h, n//2+h+1), slice(n//2-h, n//2+h+1))
        if self.backend == "jax":
            out = out.at[idx].set(c)
        else:
            out[idx] = c
        return xp.fft.ifftshift(out, axes=(-2, -1))

    def wavelet(self, a, j):
        return self._ifft(self._resize(a, self.sizes[self.Lj[j]]) * self.filters[j]).real

    def analysis(self, m, j2):
        return self._fft(m) * self.analysis_masks[j2]

    def modulus_modes(self, wave, j):
        """Refine signed wavelet sampling before modulus at a fixed cutoff."""
        factor = getattr(self, "modulus_refinement", 1)
        if factor == 1:
            return self.analysis(self.xp.abs(wave), j)
        n = wave.shape[-1]
        fine_n = n * factor
        fine = self._ifft(self._resize(self._fft(wave), fine_n)).real
        modes = self._resize(self._fft(self.xp.abs(fine)), n)
        return modes * self.analysis_masks[j]

    def from_fft_on_pixels(self, a, coordinates, *, area_per_pixel, total_area, threads):
        """Pool signed fields sampled at native HEALPix centres in this patch."""
        import ducc0

        def sample(field):
            modes = np.ascontiguousarray(np.asarray(self._fft(field)))
            origin = (field.shape[-1]-1) * np.pi / field.shape[-1]
            coords = np.ascontiguousarray((coordinates + origin + np.pi) % (2*np.pi) - np.pi)
            values = ducc0.nufft.u2nu(grid=modes, coord=coords, forward=False,
                                     epsilon=1e-10, nthreads=threads, fft_order=True)
            if np.max(np.abs(values.imag)) > max(1e-14, 1e-9 * np.max(np.abs(values.real))):
                raise ValueError("Unexpected imaginary residual in flat wavelet synthesis")
            return values.real

        a = self.put(a)
        waves = {j: self.wavelet(a, j) for j in self.Lj}
        modulus = {j: [self.modulus_modes(w, j) for w in waves[j]]
                   for j in range(self.J_min + 1, self.J + 1)}
        return pool_st_fields(
            self, lambda j: sample(waves[j]),
            lambda j, inner, g: sample(self.wavelet(modulus[inner][g], j)),
            lambda j: (area_per_pixel, total_area),
        )

    def _stats(self, a, weights, norms):
        """somapy.harmonic.ScatterTransform._stats auto-field contractions.

        Kept in the source's loop/reshape order. S1/P00 are weighted means;
        C01/C11 are raw products (not centered), multiplied by 4*pi.
        Input Fourier monopole diagnostics are handled before patching instead.
        """
        xp, J, J_min, ndir = self.xp, self.J, self.J_min, self.ndir
        w = dict(zip(sorted(self.geoms), weights))
        norm = dict(zip(sorted(self.geoms), norms))
        W = {j: self.wavelet(a, j) for j in self.Lj}
        S1, P00 = [], []
        N2 = {j1: xp.zeros((ndir, J-j1, ndir) + self.geoms[self.Lj[j1]][0])
              for j1 in range(J_min, J)}
        for j2 in self.Lj:
            Lj2 = self.Lj[j2]
            ww, nn = w[Lj2], norm[Lj2]
            P00.append(xp.einsum("gtp,gtp,tp->g", W[j2], W[j2], ww) / nn)
            absW = xp.abs(W[j2])
            S1.append(xp.einsum("gtp,tp->g", absW, ww) / nn)
            if j2 == J_min:
                continue
            for g2 in range(ndir):
                M = FlatScatterTransform.modulus_modes(self, W[j2][g2], j2)
                for j1 in range(J_min, j2):
                    idx = (slice(None), j2-j1-1, g2)
                    value = self.wavelet(M, j1)
                    if self.backend == "jax":
                        N2[j1] = N2[j1].at[idx].set(value)
                    else:
                        N2[j1][idx] = value
        C01, C11 = [], []
        for j1 in range(J_min, J):
            ww, nn = w[self.Lj[j1]], norm[self.Lj[j1]]
            A, W1 = N2[j1], W[j1]
            nj2, c01, c11 = A.shape[1], [], []
            for g1 in range(ndir):
                Ag = A[g1].reshape(nj2*ndir, -1)
                Bg = xp.multiply(A[g1], ww).reshape(nj2*ndir, -1)
                c01.append(Bg @ W1[g1].ravel())
                c11.append(Ag @ Bg.T)
            c01 = xp.stack(c01, axis=-1).reshape(nj2, ndir, ndir)
            c11 = xp.stack(c11).reshape(ndir, nj2, ndir, nj2, ndir).transpose(1, 3, 2, 4, 0)
            C01.append(c01.ravel() * (4*xp.pi / nn))
            C11.append(c11.ravel() * (4*xp.pi / nn))
        return tuple(xp.concatenate(x) for x in (S1, P00, C01, C11))

    def from_fft(self, a, weights, global_norms):
        # Using GLOBAL per-scale norms makes summing patches identical to pooling
        # all retained patch pixels. Fine-scale WPH weights would misweight coarse scales.
        keys = sorted(self.geoms)
        result = self._fn(self.put(a), tuple(self.put(weights[k]) for k in keys),
                          tuple(self.put(global_norms[k]) for k in keys))
        if self.backend == "jax":
            import jax
            result = jax.device_get(result)
        return tuple(np.asarray(x) for x in result)


def pool_st_fields(st, first_layer, second_layer, weights):
    """Apply the common raw ST contractions to fields on the pooling nodes."""
    s1, p00, c01, c11 = [], [], [], []
    for j in st.Lj:
        wave = np.asarray(first_layer(j))
        weight, area = weights(j)
        s1.append(np.sum(np.abs(wave) * weight, axis=1) / area)
        p00.append(np.sum(wave**2 * weight, axis=1) / area)
        n_inner = st.J - j
        if not n_inner:
            continue
        cascade = np.empty((st.ndir, n_inner, st.ndir, wave.shape[-1]))
        for inner in range(j + 1, st.J + 1):
            for g in range(st.ndir):
                cascade[:, inner-j-1, g] = second_layer(j, inner, g)
        a = cascade.reshape(st.ndir, n_inner * st.ndir, -1)
        # Work one output orientation at a time to bound the weighted buffer.
        b01, b11 = [], []
        for g in range(st.ndir):
            weighted = a[g] * weight
            b01.append(weighted @ wave[g])
            b11.append(a[g] @ weighted.T)
        norm = 4 * np.pi / area
        c01.append(np.stack(b01, axis=-1).ravel() * norm)
        c11.append(np.stack(b11).reshape(st.ndir, n_inner, st.ndir, n_inner, st.ndir)
                   .transpose(1, 3, 2, 4, 0).ravel() * norm)
        del cascade, a, weighted
    return tuple(np.concatenate(block) for block in (s1, p00, c01, c11))


def _mask_id(mask):
    return hashlib.blake2b(np.packbits(mask, bitorder="little"), digest_size=16).hexdigest()


def accepted_pooling_mask(mask, cfg):
    """Select WPH cells at native resolution and keep their observed RING pixels."""
    nside, small = cfg["nside"], cfg["patch_nside"]
    valid = np.flatnonzero(mask)
    parent = hp.vec2pix(small, *hp.pix2vec(nside, valid))
    counts = np.bincount(parent, minlength=hp.nside2npix(small))
    cells, rejected, fractions = [], [], []
    for cell in np.flatnonzero(counts):
        pix, _, _, _, _ = _geometry(nside, small, int(cell),
                                    cfg["_native_patch_size"], cfg["_native_pixel_rad"])
        # The WPH threshold is measured after projecting the native cell-masked map.
        owner = hp.vec2pix(small, *hp.pix2vec(nside, pix))
        fraction = float(np.count_nonzero(mask[pix] & (owner == cell)) / (nside // small)**2)
        if fraction > cfg["patch_threshold"]:
            cells.append(int(cell))
            fractions.append(fraction)
        else:
            rejected.append(int(cell))
    if not cells:
        raise ValueError("No observed cells passed the WPH threshold")
    on = np.isin(parent, cells)
    pool = np.zeros_like(mask, dtype=bool)
    pool[valid[on]] = True
    pixel_area = hp.nside2pixarea(nside)
    n_retained = int(np.count_nonzero(on))
    plan = dict(cells=cells, rejected_cells=rejected, projection_fractions=fractions,
                observed_npix=len(valid), retained_npix=n_retained,
                retained_fraction=n_retained/len(valid),
                cell_centers_lonlat_deg=np.asarray(hp.pix2ang(small, cells, lonlat=True)).T,
                retained_area_sr=n_retained*pixel_area, discarded_area_sr=(len(valid)-n_retained)*pixel_area,
                input_mask_fingerprint=_mask_id(mask), pooling_mask_fingerprint=_mask_id(pool))
    return pool, plan


def project_patch(cfg, cell, *, alm=None, field=None, threads=1):
    """Project the common input and apply the regular WPH owning-cell gate."""
    pix, own, _, x, y = _geometry(cfg["nside"], cfg["patch_nside"], cell,
                                  cfg["_patch_size"], cfg["_pixel_rad"])
    if cfg["projection"] == "alm":
        from pixell import curvedsky
        projector = hp.projector.GnomonicProj(rot=hp.pix2ang(cfg["patch_nside"], cell, lonlat=True),
                                               flipconv="astro")
        theta, phi = hp.vec2ang(np.stack(projector.xy2vec(x, y), axis=-1))
        position = np.stack([np.pi/2-theta.reshape(x.shape), phi.reshape(x.shape)])
        info = curvedsky.alm_info(lmax=cfg["harmonic_lmax"])
        patch = curvedsky.alm2map_pos(alm[None], position, ainfo=info, spin=[0], nthread=threads)[0]
    else:
        patch = field[pix]
    if cfg["patch_input_mode"] == "cell":
        patch = np.where(own, patch, 0.0)
    pad = (cfg["_fft_size"] - cfg["_patch_size"]) // 2
    return fft.fft2(np.pad(patch, pad), norm="forward", workers=threads)


def pixel_coordinates(st, cfg, cell, pixels):
    """Map the accepted native sky nodes to pixel-centred Fourier coordinates."""
    center = hp.pix2ang(cfg["patch_nside"], cell, lonlat=True)
    proj = hp.projector.GnomonicProj(rot=center, flipconv="astro")
    x, y = proj.vec2xy(*hp.pix2vec(cfg["nside"], pixels))
    if np.any(np.maximum(np.abs(x), np.abs(y)) >= cfg["_patch_size"]*cfg["_pixel_rad"]/2):
        raise ValueError(f"Accepted HEALPix nodes outside the WPH input rectangle for cell {cell}")
    # Index zero samples -(n-1)*period/(2*n), with a common centre at each scale.
    # Evaluate on the current field's grid to account for this half-pixel origin.
    return np.ascontiguousarray(np.stack([y, x], axis=-1) * (2*np.pi/st.period))


def _weights(mask, cell, st, cfg):
    weights = {}
    for Lj, size in st.sizes.items():
        pix, own, omega, x, y = _geometry(cfg["nside"], cfg["patch_nside"], cell,
                                         size, st.period/size)
        half = cfg["_patch_size"] * cfg["_pixel_rad"] / 2
        support = own & mask[pix] & (np.abs(x) < half) & (np.abs(y) < half)
        weights[Lj] = omega * support
    return weights


def build_patch_plan(mask, st, cfg):
    """WPH's HEALPix centers and threshold, with mask-derived area diagnostics."""
    if cfg["pooling"] == "healpix":
        pool, plan = accepted_pooling_mask(mask, cfg)
        plan["quadrature"] = "equal-area native HEALPix RING pixel centers"
        return plan
    nside, small = cfg["nside"], cfg["patch_nside"]
    valid = np.flatnonzero(mask)
    theta, phi = hp.pix2ang(nside, valid)
    parent = hp.ang2pix(small, theta, phi)
    counts = np.bincount(parent, minlength=hp.nside2npix(small))
    cells, rejected, fractions = [], [], []
    norms = {Lj: 0.0 for Lj in st.sizes}
    for cell in np.flatnonzero(counts):
        pix, own, _, _, _ = _geometry(nside, small, cell, cfg["_patch_size"], cfg["_pixel_rad"])
        frac = float(np.sum(mask[pix] & own) / (nside/small)**2)
        if frac <= cfg["patch_threshold"]:
            rejected.append(int(cell))
            continue
        ww = _weights(mask, int(cell), st, cfg)
        # A globally empty coarse scale is fatal below; an individually empty
        # patch scale contributes zero, rather than causing a zero/zero average.
        cells.append(int(cell)); fractions.append(frac)
        for Lj in norms:
            norms[Lj] += float(ww[Lj].sum())
    if not cells or min(norms.values()) <= 0:
        raise ValueError("No retained area at one or more scales; lower threshold, enlarge patches or raise J_min")
    retained = int(counts[cells].sum())
    if rejected:
        warnings.warn(f"Patch threshold discarded {len(valid)-retained}/{len(valid)} observed HEALPix pixels. "
                      "Use patch_threshold=0 and compare retained footprints before interpreting FoM.")
    return dict(cells=cells, rejected_cells=rejected, projection_fractions=fractions,
                global_norms=norms, observed_npix=len(valid), retained_npix=retained,
                retained_fraction=retained/len(valid),
                cell_centers_lonlat_deg=np.asarray(hp.pix2ang(small, cells, lonlat=True)).T,
                quadrature="gnomonic solid angle, disjoint HEALPix cores, per-scale global pooling")


def coefficient_layout(st):
    """Index metadata; C11 retains the source's full ordered square, including duplicates."""
    offsets = {"C01": {}, "C11": {}}
    for key, power in (("C01", 1), ("C11", 2)):
        start = 0
        for j1 in range(st.J_min, st.J):
            n = st.J - j1
            shape = (n, st.ndir, st.ndir) if power == 1 else (n, n, st.ndir, st.ndir, st.ndir)
            stop = start + int(np.prod(shape))
            offsets[key][j1] = dict(start=start, stop=stop, shape=shape)
            start = stop
    return dict(scales=list(st.Lj), orientations_rad=2*np.pi*np.arange(st.ndir)/st.ndir,
                orientation_basis="native steering: local north toward west; gnomonic +x west, +y north",
                S1_P00_axes=["j", "gamma"], C01_axes=["j2", "gamma2", "gamma1"],
                C11_axes=["j2", "j3", "gamma2", "gamma3", "gamma1"], offsets=offsets)


def calculate_full_tomo_st_timed(maps_dict, mask, st, plan, cfg, ref):
    """Same load/clean/auto-pair/mean-pair logic as the DUCC runner."""
    bins = cfg["tomo_bins"]
    pairs = [(bins[i], bins[j]) for i in range(len(bins)) for j in range(i, len(bins))]
    maps, alms = {}, {}
    t0 = timeit.default_timer()
    for tomo in bins:
        field = ref._load_map(maps_dict[tomo]["E"])
        if cfg["input_ordering"] in {"NEST", "NESTED"}:
            field = hp.reorder(field, n2r=True)
        if field.shape != mask.shape:
            raise ValueError(f"Map/mask shape mismatch for tomo {tomo}")
        if cfg["zero_outside_mask"]:
            field = np.where(mask & np.isfinite(field), field, 0.0)
        elif not np.isfinite(field).all():
            raise ValueError(f"Non-finite pixels in tomo {tomo}")
        maps[tomo] = field
    t_load = timeit.default_timer() - t0
    t0 = timeit.default_timer()
    # Same bandlimited input as the spherical wavelet transform; synthesize it
    # before projection. Do NOT remask the reconstruction's exterior ringing.
    for tomo in bins:
        alms[tomo] = hp.map2alm(maps[tomo], lmax=cfg["harmonic_lmax"], iter=cfg["niter"])
        if cfg["projection"] == "nearest" and cfg["match_input_bandlimit"]:
            maps[tomo] = hp.alm2map(alms[tomo], cfg["nside"], lmax=cfg["harmonic_lmax"])
    means, variances, L = [], [], cfg["harmonic_lmax"] + 1
    for a, b in pairs:
        pair = alms[a] if a == b else (alms[a] + alms[b]) * (0.5 if cfg["crossbin_mode"] == "mean" else 1)
        means.append(float(abs(pair[0]) / (2*np.sqrt(np.pi))))
        prod = np.real(pair*np.conj(pair))
        variances.append(float((np.sum(prod[1:L]) + 2*np.sum(prod[L:]))/(4*np.pi)))
    del pair, prod
    t_harmonic = timeit.default_timer() - t0
    t0, accum = timeit.default_timer(), None
    threads = max(1, _CPUS // _WORKERS)
    if cfg["pooling"] == "healpix":
        observed = np.flatnonzero(mask)
        owner = hp.vec2pix(cfg["patch_nside"], *hp.pix2vec(cfg["nside"], observed))
        order = np.argsort(owner, kind="stable")
        pixels_by_cell = np.split(observed[order], np.cumsum(np.bincount(
            owner, minlength=hp.nside2npix(cfg["patch_nside"])))[:-1])
        pixel_area = hp.nside2pixarea(cfg["nside"])
    for cell in plan["cells"]:
        fourier = {tomo: project_patch(cfg, cell, alm=alms[tomo], field=maps[tomo], threads=threads)
                   for tomo in bins}
        if cfg["pooling"] == "healpix":
            coordinates = pixel_coordinates(st, cfg, cell, pixels_by_cell[cell])
        else:
            ww = _weights(mask, cell, st, cfg)
        rows = [[] for _ in range(4)]
        for a, b in pairs:
            pair_fft = fourier[a] if a == b else (fourier[a] + fourier[b]) * (
                0.5 if cfg["crossbin_mode"] == "mean" else 1)
            if cfg["pooling"] == "healpix":
                values = st.from_fft_on_pixels(pair_fft, coordinates, area_per_pixel=pixel_area,
                                               total_area=plan["retained_area_sr"], threads=threads)
            else:
                values = st.from_fft(pair_fft, ww, plan["global_norms"])
            for dest, value in zip(rows, values):
                dest.append(value)
        rows = [np.stack(x) for x in rows]
        if accum is None:
            accum = rows
        else:
            for dest, value in zip(accum, rows):
                dest += value
    elapsed = timeit.default_timer() - t0
    S1, P00, C01, C11 = accum
    timing = dict(load_four_maps_s=t_load, map2alm_and_bandlimit_s=t_harmonic,
                  flat_all_patches_pairs_s=elapsed, compute_total_s=t_harmonic+elapsed,
                  with_disk_load_s=t_load+t_harmonic+elapsed)
    # Keep the function's return API; main omits these aliases when saving.
    return dict(st=np.concatenate(accum, axis=1), S1=S1, S2=P00, S3=C01, S4=C11,
                P00=P00, C01=C01, C11=C11, mean=np.asarray(means), var=np.asarray(variances),
                pair_index=pairs, timing=timing)


def load_ng_kappa_maps(realization_dir, survey, tomo_bins, nside):
    """Load NG.py's already processed, zero-based tomographic maps in RING order.

    Rotation, noise, ell cuts and footprint mean subtraction were already done
    by NG.py. Never send this directory through the DES shear/HDF5 preprocessor.
    """
    root = Path(realization_dir)
    mask_path, cosmology_path = root / "maps" / f"{survey}_mask.npy", root / "cosmology.json"
    if not mask_path.is_file() or not cosmology_path.is_file():
        raise FileNotFoundError(f"NG realization requires {mask_path} and {cosmology_path}")
    expected = (hp.nside2npix(int(nside)),)
    mask = np.asarray(np.load(mask_path, allow_pickle=False), dtype=bool)
    if mask.shape != expected or not mask.any():
        raise ValueError(f"NG mask {mask_path} has shape {mask.shape}; expected nonempty {expected} for nside={nside}")
    metadata_path = root / "metadata.json"
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text())
        if str(metadata.get("map_ordering", "RING")).upper() not in {"RING", "R"}:
            raise ValueError(f"NG metadata reports non-RING maps: {metadata_path}")
        if metadata.get("nside") is not None and int(metadata["nside"]) != int(nside):
            raise ValueError(f"NG metadata nside={metadata['nside']} differs from configured nside={nside}")
    maps = {}
    for tomo in tomo_bins:
        path = root / "maps" / f"{survey}_bin{int(tomo)}_kappa.npy"
        if not path.is_file():
            raise FileNotFoundError(f"NG kappa map not found: {path}")
        field = np.asarray(np.load(path, allow_pickle=False), dtype=np.float64)
        if field.shape != expected:
            raise ValueError(f"NG map {path} has shape {field.shape}; expected {expected} for nside={nside}")
        if not np.isfinite(field[mask]).all():
            raise ValueError(f"NG map has non-finite observed pixels: {path}")
        maps[tomo] = {"E": field}
    cosmology = json.loads(cosmology_path.read_text())
    if not isinstance(cosmology, dict) or not cosmology:
        raise ValueError(f"Invalid cosmology dictionary in {cosmology_path}")
    return maps, mask, cosmology


def load_mock_inputs(path_maps, rot, delta_rot, temp, cfg, ref):
    """Load/preprocess maps without Cl; retain a None Cl slot for caller compatibility."""
    path, use_des_y6 = Path(path_maps), cfg["use_des_y6_mocks"]
    if not path.exists():
        raise FileNotFoundError(f"Mock input not found: {path}")
    is_ng = path.is_dir() if use_des_y6 is None else not use_des_y6
    if is_ng:
        if not path.is_dir():
            raise ValueError(f"use_des_y6_mocks=false requires an NG realization directory: {path}")
        maps, mask, sims_pars = load_ng_kappa_maps(path, cfg["ng_survey"], cfg["tomo_bins"], cfg["nside"])
        return maps, mask, None, sims_pars, "ng_kappa_directory", "RING"
    if not path.is_file():
        raise ValueError(f"use_des_y6_mocks=true requires an HDF5 file, got directory: {path}; set false or null for NG")
    raw = ref.load_maps_h5(str(path))
    maps, _, mask, *_unused = ref.pre_process_maps_parallel(
        raw, int(cfg["nside"]), int(cfg["cl_lmin"]), int(cfg["cl_lmax"]), cfg["tomo_bins"], [],
        int(rot), int(delta_rot), temp, n_workers=int(cfg["tomo_workers"]),
        return_cl=False, ell_min=int(cfg["ell_min"]), n_ell_bins=int(cfg["n_ell_bins"]))
    return maps, mask, None, raw["sims_parameters"], "des_hdf5", cfg["input_ordering"]


DEFAULTS = dict(
    reference_runner="run_st_DES_crossbin_ducc.py", out_dir=None, master_queue_csv=None,
    use_des_y6_mocks=None, ng_survey="des_decade",
    shard_id=None, n_shards=None, total_max_runs=None, max_runs=None, start_index=0,
    temp_folder="/pscratch/sd/m/mzhao2/_flat_st_temp", cleanup_temp=True, tomo_workers=4,
    nside=1024, tomo_bins=[0, 1, 2, 3], cl_lmin=50, cl_lmax=2000, ell_min=30, n_ell_bins=25,
    harmonic_lmax=None, N=3, J_min=7, cut=True, lmax_trunc=True, niter=3,
    backend="numpy", jax_platform="auto", jax_device_index=0, jax_enable_x64=True,
    jax_batch_size=2, crossbin_mode="mean", input_ordering="RING", zero_outside_mask=True,
    verify_mask_consistency=True, validate_existing_outputs=True, use_queue_output_paths=False,
    queue_output_token="cl+graphst", output_token="cl+flatst", verbose_st=False,
    patch_nside=8, patch_threshold=0.0, patch_size=None, patch_pixel_arcmin=None,
    patch_pad_fraction=0.5, patch_input_mode="halo", radial_shift=0.5, match_input_bandlimit=True,
    patch_refinement=1, modulus_refinement=1, projection="nearest", pooling="gnomonic",
)


def load_run_config(path):
    user = yaml.safe_load(Path(path).read_text()) or {}
    if not isinstance(user, dict) or set(user) - set(DEFAULTS):
        raise ValueError(f"Invalid config/unknown keys: {set(user)-set(DEFAULTS) if isinstance(user, dict) else user}")
    cfg = {**DEFAULTS, **user}
    if not cfg["out_dir"] or not cfg["master_queue_csv"]:
        raise ValueError("Set out_dir and master_queue_csv")
    if cfg["use_des_y6_mocks"] is not None and not isinstance(cfg["use_des_y6_mocks"], bool):
        raise ValueError("use_des_y6_mocks must be true, false or null (automatic)")
    if not isinstance(cfg["ng_survey"], str) or not cfg["ng_survey"].strip():
        raise ValueError("ng_survey must be a nonempty survey name")
    cfg["input_ordering"] = str(cfg["input_ordering"]).upper()
    if cfg["input_ordering"] not in {"RING", "R", "NEST", "NESTED"}:
        raise ValueError("input_ordering must be RING or NESTED")
    for key in ("nside", "patch_nside"):
        if not hp.isnsideok(cfg[key], nest=True):
            raise ValueError(f"{key} must be a positive power of two")
    if cfg["patch_nside"] > cfg["nside"]:
        raise ValueError("patch_nside must not exceed nside")
    if cfg["crossbin_mode"] not in {"mean", "sum"} or cfg["patch_input_mode"] not in {"halo", "cell"}:
        raise ValueError("Invalid crossbin_mode or patch_input_mode")
    if not cfg["tomo_bins"] or len(set(cfg["tomo_bins"])) != len(cfg["tomo_bins"]):
        raise ValueError("tomo_bins must be nonempty and unique")
    if cfg["patch_threshold"] < 0 or cfg["patch_pad_fraction"] < 0:
        raise ValueError("patch_threshold and patch_pad_fraction must be nonnegative")
    if cfg["radial_shift"] not in {0, 0.5}:
        raise ValueError("radial_shift must be 0 (leading-order) or 0.5 (derived kernel)")
    if cfg["harmonic_lmax"] is None:
        cfg["harmonic_lmax"] = 3*cfg["nside"] - 1
    if not 2 <= cfg["harmonic_lmax"] <= 3*cfg["nside"] - 1:
        raise ValueError("harmonic_lmax must be in [2, 3*nside-1]")
    cfg["_pixel_rad"] = float(hp.nside2resol(cfg["nside"]) if cfg["patch_pixel_arcmin"] is None
                              else np.deg2rad(cfg["patch_pixel_arcmin"]/60))
    if cfg["_pixel_rad"] <= 0:
        raise ValueError("patch_pixel_arcmin must be positive")
    if any(type(cfg[key]) is not int or cfg[key] < 1 for key in ("patch_refinement", "modulus_refinement")):
        raise ValueError("Refinements must be positive integers")
    if cfg["projection"] not in ("nearest", "alm") or cfg["pooling"] not in ("gnomonic", "healpix"):
        raise ValueError("Invalid flat projection or pooling")
    if cfg["projection"] == "alm" and not cfg["match_input_bandlimit"]:
        raise ValueError("Direct harmonic projection requires match_input_bandlimit")
    cfg["_native_pixel_rad"] = cfg["_pixel_rad"]
    delta = 4*np.sqrt(hp.nside2pixarea(cfg["patch_nside"], degrees=True))
    res_arcmin = (hp.nside2resol(cfg["nside"], arcmin=True) if cfg["patch_pixel_arcmin"] is None
                  else cfg["patch_pixel_arcmin"])
    ratio = delta / (res_arcmin / 60)
    cfg["_native_patch_size"] = (2**int(np.log2(int(ratio) if cfg["pooling"] == "healpix" else ratio))
                                  if cfg["patch_size"] is None else int(cfg["patch_size"]))
    cfg["_patch_size"] = cfg["_native_patch_size"] * cfg["patch_refinement"]
    cfg["_pixel_rad"] /= cfg["patch_refinement"]
    if cfg["_patch_size"] < 4 or cfg["_patch_size"] % 2:
        raise ValueError("patch_size must be an even integer >=4")
    cfg["_fft_size"] = cfg["_patch_size"] + 2*int(np.ceil(cfg["_patch_size"]*cfg["patch_pad_fraction"]))
    return cfg


def _load_reference(path):
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Original DUCC runner not found: {path}; set reference_runner")
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("_flat_st_ducc_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, hashlib.sha256(path.read_bytes()).hexdigest()


def _analysis_id(cfg, reference_sha):
    ignored = {"out_dir", "master_queue_csv", "shard_id", "n_shards", "max_runs", "total_max_runs",
               "start_index", "temp_folder", "cleanup_temp", "validate_existing_outputs",
               "verbose_st", "reference_runner", "tomo_workers"}
    settings = {k: v for k, v in cfg.items() if k not in ignored}
    return hashlib.sha256((yaml.safe_dump(settings, sort_keys=True) + reference_sha
                           + Path(__file__).read_text()).encode()).hexdigest()


def output_is_complete(path, expected_pairs, analysis_id):
    try:
        p = np.load(path, allow_pickle=True).item()
        if p.get("analysis_id") != analysis_id or p.get("pair_index") != expected_pairs:
            return False, "configuration/code/pair ordering changed"
        for key in ("flat_st", "S1", "P00", "C01", "C11", "sims_pars", "flat_config"):
            if key not in p:
                return False, f"missing {key}"
        excluded = _UNSAVED_STAT_KEYS.intersection(p)
        if excluded:
            return False, f"excluded statistic keys still present: {sorted(excluded)}"
        a = np.asarray(p["flat_st"])
        if a.ndim != 2 or a.shape[0] != len(expected_pairs) or not np.isfinite(a).all() or not np.any(a):
            return False, "invalid flat_st"
        if not np.array_equal(
                a, np.concatenate([p[k] for k in ("S1", "P00", "C01", "C11")], axis=1)):
            return False, "coefficient blocks inconsistent"
        return True, "ok"
    except Exception as e:
        return False, str(e)


def main(**cfg):
    ref, reference_sha = _load_reference(cfg["reference_runner"])
    analysis_id = _analysis_id(cfg, reference_sha)
    default_id, default_n = ref.infer_slurm_shard()
    sid = default_id if cfg["shard_id"] is None else int(cfg["shard_id"])
    nsh = default_n if cfg["n_shards"] is None else int(cfg["n_shards"])
    if nsh < 1 or not 0 <= sid < nsh or cfg["start_index"] < 0:
        raise ValueError("Invalid shard_id/n_shards/start_index")
    out = Path(cfg["out_dir"]); out.mkdir(parents=True, exist_ok=True)
    Path(cfg["temp_folder"]).mkdir(parents=True, exist_ok=True)
    logfile = str(out / f"log_job{os.environ.get('SLURM_JOB_ID', 'nojid')}_task{sid}.txt")
    Path(logfile).write_text(f"=== run_st_DES_crossbin_flat.py analysis_id={analysis_id} ===\n")
    log = lambda message: ref.log_progress(logfile, message)
    runs, experiments, letters = ref.load_master_run_queue(cfg["master_queue_csv"])
    if cfg["total_max_runs"] is not None:
        runs = runs[:int(cfg["total_max_runs"])]
    runs = runs[sid::nsh][int(cfg["start_index"]):]
    if cfg["max_runs"] is not None:
        runs = runs[:int(cfg["max_runs"])]
    resolver = lambda p: ref.resolve_measurement_path(p, str(out),
        use_queue_output_paths=cfg["use_queue_output_paths"],
        queue_output_token=cfg["queue_output_token"], output_token=cfg["output_token"])
    ref.save_runs_csv(runs, str(out), shard_id=sid, n_shards=nsh, start_index=cfg["start_index"],
                      max_runs=cfg["max_runs"], path_resolver=resolver)
    log(f"SETUP runs={len(runs)} experiments={experiments} letters={letters}")
    device = None
    if cfg["backend"] == "jax":
        import jax
        if not cfg["jax_enable_x64"]:
            raise ValueError("Matched JAX contraction precision requires jax_enable_x64: true")
        jax.config.update("jax_enable_x64", True)
        devices = jax.devices(None if cfg["jax_platform"] == "auto" else cfg["jax_platform"])
        device = devices[int(cfg["jax_device_index"])]
    st = FlatScatterTransform(cfg["_fft_size"], cfg["_pixel_rad"], cfg["harmonic_lmax"],
        N=cfg["N"], J_min=cfg["J_min"], lmax_trunc=cfg["lmax_trunc"],
        radial_shift=cfg["radial_shift"], backend=cfg["backend"], device=device,
        modulus_refinement=cfg["modulus_refinement"])
    plans, completed, skipped, failed = {}, 0, 0, 0
    bins = cfg["tomo_bins"]
    pairs = [(bins[i], bins[j]) for i in range(len(bins)) for j in range(i, len(bins))]
    for index, (path_maps, rot, delta_rot, noise_rel, queue_output) in enumerate(runs):
        run = sid + (cfg["start_index"] + index)*nsh
        dest, temp = resolver(queue_output), None
        maps_dict = mask = result = None
        try:
            if Path(dest).exists():
                ok, reason = output_is_complete(dest, pairs, analysis_id) if cfg["validate_existing_outputs"] else (True, "disabled")
                if ok:
                    skipped += 1; log(f"RUN {run}: complete output exists, skipping path={dest}"); continue
                if cfg["pooling"] == "healpix":
                    raise FileExistsError(f"Existing output is incompatible ({reason}); use a fresh destination: {dest}")
                log(f"RUN {run}: recomputing ({reason})")
            Path(dest).parent.mkdir(parents=True, exist_ok=True)
            temp = str(Path(cfg["temp_folder"]) / Path(dest).parent.name / Path(dest).stem)
            Path(temp).mkdir(parents=True, exist_ok=True)
            log(f"RUN {run}: starting file={path_maps} rot={rot} delta={delta_rot} noise_rel={noise_rel}")
            maps_dict, mask, _, sims_pars, input_format, ordering = load_mock_inputs(
                path_maps, rot, delta_rot, temp, cfg, ref)
            # NG.py always saves RING maps, independently of a generic config's
            # input_ordering setting; never reorder these a second time.
            run_cfg = {**cfg, "input_ordering": ordering}
            log(f"RUN {run}: loaded input_format={input_format} map_ordering={ordering}")
            mask = np.asarray(mask, dtype=bool)  # reference preprocessing returns RING mask
            if mask.shape != (hp.nside2npix(cfg["nside"]),) or not mask.any():
                raise ValueError("Preprocessed mask has wrong size or is empty")
            fingerprint = ref._mask_fingerprint(mask)
            if fingerprint not in plans:
                plans[fingerprint] = build_patch_plan(mask, st, cfg)
                log(f"SETUP mask={fingerprint} patches={len(plans[fingerprint]['cells'])} "
                    f"retained_fraction={plans[fingerprint]['retained_fraction']:.6f}")
            plan = plans[fingerprint]
            result = calculate_full_tomo_st_timed(maps_dict, mask, st, plan, run_cfg, ref)
            if not np.isfinite(result["st"]).all() or not np.any(result["st"]):
                raise RuntimeError("Flat ST is non-finite or identically zero")
            payload = {**{k: v for k, v in result.items() if k not in _UNSAVED_STAT_KEYS},
                "flat_st": result["st"], "sims_pars": sims_pars,
                "stat_type": "matched_flat_directional_scattering", "analysis_id": analysis_id,
                "flat_config": {**{k: v for k, v in cfg.items() if not k.startswith('_')},
                    "input_format": input_format, "input_ordering": ordering,
                    "requested_input_ordering": cfg["input_ordering"],
                    "patch_size_resolved": cfg["_patch_size"], "fft_size": st.size,
                    "native_patch_size": cfg["_native_patch_size"],
                    "native_pixel_arcmin": np.rad2deg(cfg["_native_pixel_rad"])*60,
                    "pixel_arcmin": np.rad2deg(cfg["_pixel_rad"])*60, "mask_fingerprint": fingerprint,
                    "reference_runner_sha256": reference_sha, "dtype": "float64",
                    "matched_harmonic_source_sha256": MATCHED_HARMONIC_SHA256,
                    "cut_semantics": "patch geometry only; no intermediate remasking",
                    "jax_batch_size_semantics": "compatibility only; pairs processed serially",
                    "Lj": st.Lj, "grid_sizes": st.sizes},
                "patch_plan": plan, "coefficient_layout": coefficient_layout(st),
                "source_path_maps": path_maps, "source_queue_output": queue_output,
                "rot": int(rot), "delta_rot": int(delta_rot), "noise_rel": int(noise_rel)}
            ref.atomic_save_npy(dest, payload)
            completed += 1
            log(f"RUN {run}: saved path={dest} shape={result['st'].shape} timing={result['timing']}")
        except Exception as e:
            failed += 1; log(f"RUN {run}: FAILED file={path_maps} error={e}"); traceback.print_exc()
        finally:
            maps_dict = mask = result = None
            gc.collect()
            if cfg["cleanup_temp"] and temp is not None:
                try:
                    ref.remove_mock_temp_dir(temp, cfg["temp_folder"])
                except FileNotFoundError:
                    pass
                except Exception as e:
                    log(f"RUN {run}: WARNING temp cleanup failed: {e}")
    log(f"ALL DONE completed={completed} skipped={skipped} failed={failed} unique_masks={len(plans)}")
    if failed:
        raise RuntimeError(f"{failed} run(s) failed; inspect {logfile}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(Path(__file__).resolve().parent / "config" / "config_flat.yml"))
    args = parser.parse_args()
    main(**load_run_config(args.config))
