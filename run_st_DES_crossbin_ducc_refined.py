"""Run the original spherical-ST pipeline with refined intermediate modulus SHTs.

Place beside run_st_DES_crossbin_ducc.py and use the SAME config/config_ducc.yml:
    python run_st_DES_crossbin_ducc_refined.py --config config/config_ducc.yml

The default refinement is 4 per linear dimension. All original configuration
settings pass through unchanged, including J_min=7 (j=7..12 at lmax=3071), cut,
pooling, JAX/device/precision policy, pair batching, NG loading and output paths.
Only signed-wavelet synthesis before modulus and the subsequent modulus analysis
use finer grids. Harmonic cutoffs, filters, steering and contractions stay fixed.
For cut=True the work grids cover EXACTLY the original cropped latitude rows;
cut=False reproduces the full-sky refinement in spherical_modulus_modes() from
flat_st_testing/run_st_flat_sph_null.py. There is no intermediate survey remasking.

Use --modulus-refinement 1 for the original numerical path, or 8 for a reference.
No installed somapy files or the original runner are edited. The original
runner must already support the supplied config (including NG loading options).
With the original validate_existing_outputs=True, legacy/refinement-mismatched
outputs are recomputed in stock mode. config/config_ducc_refined.yml uses
the shared flat HEALPix footprint with isolated output routing.
The original JAX-enabled pixell/ducc build is still required for the JAX backend.
"""
import argparse
import hashlib
import importlib.util
from pathlib import Path
import sys

import numpy as np
import yaml


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config" / "config_ducc.yml"


def _positive_integer(value):
    if isinstance(value, bool) or int(value) != float(value) or int(value) < 1:
        raise ValueError("modulus refinement must be a positive integer")
    return int(value)


class _RefinedModulus:
    """Mixin for the existing somapy transform; native geometries stay untouched."""

    def _prepare_modulus_grids(self, factor, harmonic):
        from pixell import curvedsky, enmap
        self.modulus_refinement = factor
        self._refinement_tick = harmonic._tick
        self.modulus_geoms, self._modulus_rgeom = {}, {}
        for j2 in range(self.J_min + 1, self.J + 1):
            band = self.Lj[j2]
            if band in self.modulus_geoms:
                continue
            shape, wcs = self.geoms[band]
            full_shape, full_wcs = enmap.fullsky_geometry(shape=(band, 2*band), variant="fejer1")
            # Native cut=True removes whole latitude rows, keeping all longitudes.
            origin = enmap.sky2pix(full_shape, full_wcs, enmap.pix2sky(shape, wcs, [0, 0]))
            row = int(np.rint(origin[0]))
            if (abs(origin[0]-row) > 1e-7 or shape[-1] != 2*band
                    or row < 0 or row+shape[-2] > band):
                raise ValueError("Expected native Fejer-1 full-longitude row geometries")
            fine_shape, fine_wcs = enmap.fullsky_geometry(
                shape=(factor*band, 2*factor*band), variant="fejer1")
            if row != 0 or shape[-2] != band:
                fine_shape, fine_wcs = enmap.subgeo(fine_shape, fine_wcs,
                    pixbox=np.array([[factor*row, 0], [factor*(row+shape[-2]), 2*factor*band]]))
            self.modulus_geoms[band] = (tuple(fine_shape), fine_wcs)
            if self.backend == "jax":
                self._modulus_rgeom[band] = curvedsky.RingGeometry(fine_shape, fine_wcs)

    def _modulus_modes(self, alm, j2):
        """Yield original-layout modulus alms, one orientation at a time."""
        from pixell import curvedsky, enmap
        xp, band = self.xp, self.Lj[j2]
        shape, wcs = self.modulus_geoms[band]
        a = self._transfer(alm, self.L-1, band)
        if self.backend == "jax":
            components = []
            for order in self.orders:
                filtered = a*self.fl[j2, order]
                source = filtered[None] if order == 0 else xp.stack([-filtered, xp.zeros_like(filtered)])
                maps = curvedsky.alm2map(source, self._modulus_rgeom[band], spin=[order],
                    ainfo=self.ainfos[band], nthread=self.nthreads).arr
                components.extend([maps[0]] if order == 0 else [maps[0], -maps[1]])
            components = xp.stack(components)
        else:
            # Reuse ONE work stack; do not retain fine maps for every scale/mask.
            components = self._buf(("refined_modulus_components",), (self.ncomp,)+shape)
            k = 0
            for order in self.orders:
                filtered = a*self.fl[j2, order]
                width = 1 if order == 0 else 2
                source = filtered[None] if order == 0 else np.stack([-filtered, np.zeros_like(filtered)])
                target = enmap.ndmap(components[k:k+width], wcs)
                curvedsky.alm2map(source, target, spin=[order],
                    ainfo=self.ainfos[band], nthread=self.nthreads)
                if order != 0:
                    components[k+1] *= -1
                k += width
        for gamma in range(self.ndir):
            field = xp.tensordot(self.G[gamma], components, axes=(0, 0))
            if self.backend == "jax":
                modulus = enmap.devmap(xp.abs(field), wcs)
            else:
                np.abs(field, out=field)
                modulus = enmap.ndmap(field, wcs)
            yield gamma, curvedsky.map2alm(modulus, ainfo=self.binfos[j2],
                spin=[0], method="cyl", nthread=self.nthreads)

    def _stats(self, alm, alm2=None, timer=None):
        # Same contractions/order as somapy.harmonic.ScatterTransform._stats.
        # Only M's construction is replaced by _modulus_modes below.
        xp, L, J, J_min, ndir = self.xp, self.L, self.J, self.J_min, self.ndir
        alms = [alm] if alm2 is None else [alm, alm2]
        nf = len(alms)
        means = xp.stack([xp.abs(a[0])/(2*xp.sqrt(xp.pi)) for a in alms])
        prod = xp.real(alms[0]*xp.conj(alms[-1]))
        var = (xp.sum(prod[1:L])+2*xp.sum(prod[L:]))/(4*xp.pi)
        W = [{j: self.wavelet(a, L-1, j) for j in self.Lj} for a in alms]
        self._refinement_tick(timer, f"first wavelet layer, {len(self.Lj)} scales")
        S1, P00 = [[] for _ in alms], []
        N2 = [{j1: self._buf((k, "N2", j1),
            (ndir, J-j1, ndir)+self.geoms[self.Lj[j1]][0]) for j1 in range(J_min, J)}
            for k in range(nf)]
        for j2 in self.Lj:
            w, norm = self.w[self.Lj[j2]], self.norm[self.Lj[j2]]
            P00.append(xp.einsum("gtp,gtp,tp->g", W[0][j2], W[-1][j2], w)/norm)
            for k in range(nf):
                S1[k].append(xp.einsum("gtp,tp->g", xp.abs(W[k][j2]), w)/norm)
                if j2 == J_min:
                    continue
                for g2, M in self._modulus_modes(alms[k], j2):
                    for j1 in range(J_min, j2):
                        N2[k][j1] = self._set(N2[k][j1], (slice(None), j2-j1-1, g2),
                            self.wavelet(M, self.binfos[j2].lmax, j1))
        self._refinement_tick(timer, "S1, P00 and the refined second wavelet layer")
        C01, C11 = [], []
        for j1 in range(J_min, J):
            w, norm = self.w[self.Lj[j1]], self.norm[self.Lj[j1]]
            A1, A2, W1 = N2[0][j1], N2[-1][j1], W[0][j1]
            nj2, c01, c11 = A1.shape[1], [], []
            for g1 in range(ndir):
                Ag = A1[g1].reshape(nj2*ndir, -1)
                Bg = xp.multiply(A2[g1], w).reshape(nj2*ndir, -1)
                c01.append(Bg @ W1[g1].ravel())
                c11.append(Ag @ Bg.T)
            c01 = xp.stack(c01, axis=-1).reshape(nj2, ndir, ndir)
            c11 = xp.stack(c11).reshape(ndir, nj2, ndir, nj2, ndir).transpose(1, 3, 2, 4, 0)
            C01.append(c01.ravel()*(4*xp.pi/norm))
            C11.append(c11.ravel()*(4*xp.pi/norm))
        self._refinement_tick(timer, "covariances")
        S1 = xp.stack([xp.concatenate(s) for s in S1])
        return (means[0] if alm2 is None else means, var,
                S1[0] if alm2 is None else S1, xp.concatenate(P00),
                xp.concatenate(C01), xp.concatenate(C11))


def attach_refinement(transform, factor, harmonic):
    """Keep the original constructor/device policy; replace only its stats hook."""
    factor = _positive_integer(factor)
    if factor == 1:
        return transform
    required = ("geoms", "Lj", "G", "fl", "ainfos", "binfos", "orders", "ncomp", "_buf", "_set")
    if any(not hasattr(transform, key) for key in required):
        raise TypeError("This wrapper requires the project's somapy.harmonic transform API")
    transform.__class__ = type("ModulusRefined"+type(transform).__name__,
                              (_RefinedModulus, type(transform)), {})
    transform._prepare_modulus_grids(factor, harmonic)
    if transform.backend == "jax":
        import jax
        transform._fn = jax.jit(transform._stats)
    else:
        transform._fn = transform._stats
    return transform


def _import_reference(path):
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Original spherical runner not found: {path}; use --reference-runner")
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("_spherical_modulus_reference", path)
    ref = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = ref
    spec.loader.exec_module(ref)
    return ref


def run(config_path=DEFAULT_CONFIG_PATH, reference_runner=None, modulus_refinement=4):
    """Use the reference runner's parser, queue, loaders, caching and main loop."""
    factor = _positive_integer(modulus_refinement)
    if reference_runner is None:
        choices = [Path(__file__).with_name(name) for name in
                   ("run_st_DES_crossbin_ducc.py", "run_st_crossbin_ducc.py")]
        reference_runner = next((p for p in choices if p.is_file()), choices[0])
    ref = _import_reference(reference_runner)
    cfg = ref.load_run_config(config_path)
    sid, nsh = ref.infer_slurm_shard()
    cfg["shard_id"] = sid if cfg["shard_id"] is None else int(cfg["shard_id"])
    cfg["n_shards"] = nsh if cfg["n_shards"] is None else int(cfg["n_shards"])
    from somapy import harmonic
    operational = {"out_dir", "master_queue_csv", "shard_id", "n_shards", "total_max_runs",
        "max_runs", "start_index", "temp_folder", "cleanup_temp", "validate_existing_outputs", "verbose_st"}
    identity = dict(factor=factor, settings={k: v for k, v in cfg.items() if k not in operational},
        sources=[hashlib.sha256(Path(p).read_bytes()).hexdigest()
                 for p in (__file__, ref.__file__, harmonic.__file__)])
    signature = hashlib.sha256(yaml.safe_dump(identity, sort_keys=True).encode()).hexdigest()
    original_build, original_complete = ref.build_scatter_transform, ref.output_is_complete

    def build(*args, **kwargs):
        st, batched, device, metadata = original_build(*args, **kwargs)
        if factor != 1:
            if st.backend == "jax":
                import jax
                with jax.default_device(device):
                    attach_refinement(st, factor, harmonic)
                    batched = jax.jit(jax.vmap(st.from_alm))
            else:
                attach_refinement(st, factor, harmonic)
        shapes = {j: list(st.modulus_geoms[st.Lj[j]][0]) for j in range(st.J_min+1, st.J+1)} if factor != 1 else {}
        print(f"SETUP spherical modulus refinement={factor}, scales={list(st.Lj)}, "
              f"cut={metadata.get('cut')}, backend={st.backend}, work_shapes={shapes}", flush=True)
        return st, batched, device, {**metadata, "spherical_modulus_refinement": factor,
            "modulus_work_shapes": shapes, "modulus_refinement_id": signature,
            "modulus_refinement_scope": "intermediate only; native crop/pooling/cutoffs unchanged"}

    def complete(path, *args, **kwargs):
        ok, reason = original_complete(path, *args, **kwargs)
        if not ok:
            return ok, reason
        try:
            metadata = np.load(path, allow_pickle=True).item().get("spherical_config", {})
            if factor == 1 and metadata.get("spherical_modulus_refinement", 1) == 1:
                return True, reason
            if metadata.get("modulus_refinement_id") != signature:
                return False, "modulus refinement/settings/implementation changed or legacy output"
            return True, reason
        except Exception as error:
            return False, f"cannot verify modulus refinement: {error}"

    ref.build_scatter_transform, ref.output_is_complete = build, complete
    try:
        if cfg.get("matched_flat_config") is not None:
            return ref.main(**cfg, matched_modulus_refinement=factor)
        return ref.main(**cfg)
    finally:
        ref.build_scatter_transform, ref.output_is_complete = original_build, original_complete


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--reference-runner", help="Original runner path; defaults to the neighboring DUCC runner")
    parser.add_argument("--modulus-refinement", type=int, default=4)
    args = parser.parse_args()
    run(args.config, args.reference_runner, args.modulus_refinement)
