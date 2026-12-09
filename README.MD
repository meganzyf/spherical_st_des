# Scattering Transform measurements

## Table of contents

- [The three scattering statistics](#the-three-scattering-statistics)
  - [Spherical ST (Sph-ST)](#spherical-st-sph-st)
  - [Graph ST](#graph-st)
  - [Flat ST](#flat-st)
- [Prepare the maps and make a queue](#1-prepare-the-maps-and-make-a-queue)
- [Make a YAML file per measurement](#2-make-a-yaml-file-per-measurement)
- [Write and submit a Slurm job](#3-write-and-submit-a-slurm-job)
- [Data compression](#data-compression)
- [SBI training](#sbi-training)

Run graph, spherical, and flat-sky scattering transforms (ST) from the repository root. Use a Python environment with the runners' dependencies (sample conda environment yaml file uploaded), including NumPy, SciPy, healpy, PyYAML, h5py, PyGSP, PyTorch, pixell, and DUCC. The examples below use CPU backends.

## The three scattering statistics

For each tomographic pair, the runners scatter one convergence field $f$. Auto pairs use their original map. Cross pairs average the two convergence maps before applying the nonlinear transform.

### Spherical ST (Sph-ST)

Sph-ST transforms the HEALPix map to spherical harmonics and applies the directional wavelets of Mousset et al. The radial window is $\kappa_\ell^j$ and the directionality factor is $\zeta_{\ell m}$. [Mousset et al. (2024)](https://arxiv.org/abs/2407.07007)

$$
\Psi^j_{\ell m}=\sqrt{\frac{2\ell+1}{8\pi^2}}\,\kappa_\ell^j\zeta_{\ell m}.
$$

The reference setup uses $\mathrm{NSIDE}=1024$, $\ell_{\max}=3071$, and six dyadic scales ($\lambda=2$, $j=7,\ldots,12$). The real wavelets have even azimuthal modes and bandlimit $N=3$, with five sampled orientations.

Write $W_\alpha=f\star\Psi_\alpha$ for the signed wavelet field at scale and orientation $\alpha$, and $Y_{\alpha\to\beta}=|W_\alpha|\star\Psi_\beta$ for its modulus filtered at a coarser scale $\beta$. The four saved blocks use weighted spatial averages $\langle\cdot\rangle$.

$$
\begin{aligned}
S_1(\alpha)&=\langle |W_\alpha|\rangle, &
P_{00}(\alpha)&=\langle W_\alpha^2\rangle,\\
C_{01}(\alpha,\beta)&=4\pi\langle Y_{\alpha\to\beta}W_\beta\rangle, &
C_{11}(\alpha,\alpha',\beta)&=4\pi\langle Y_{\alpha\to\beta}Y_{\alpha'\to\beta}\rangle.
\end{aligned}
$$

### Graph ST

Graph ST filters the HEALPix map with the normalized graph Laplacian $L$. Each band has $h_j(L)=\psi_j(L)$ and the low-pass filter is $h_{\mathrm{low}}(L)=\phi(L)$. The band centers and widths are set from the Laplacian spectral bound $\lambda_{\max}$. Defaults are $J_{\min}=0$, $J_{\max}=5$, $b=2$, $\xi_0=0.85$, and $r=0.6$.

$$
\begin{aligned}
\xi_j&=\xi_0\lambda_{\max}/b^{j-J_{\min}}, & \sigma_j&=r\xi_j,\\
d_j&=\exp[-\xi_j^2/(2\sigma_j^2)], &
\psi_j(\lambda)&=\exp[-(\lambda-\xi_j)^2/(2\sigma_j^2)]-d_j\exp[-\lambda^2/(2\sigma_j^2)],\\
\phi(\lambda)&=\exp[-\lambda^2/(2\sigma_{J_{\max}}^2)].
\end{aligned}
$$

The subtraction gives $\psi_j(0)=0$. Rather than diagonalizing $L$, the runner applies $W_j f=\psi_j(L)f\approx\sum_{k=0}^{K_j}c_{jk}T_k(\widetilde L)f$, where $\widetilde L$ is the rescaled Laplacian and the filter bank stores the Chebyshev coefficients $c_{jk}$.

Let $Z=\phi(L)f$, $U_j=W_jf$, and $Y_{j_{\mathrm{in}},j_{\mathrm{out}}}=\psi_{j_{\mathrm{out}}}(L)|U_{j_{\mathrm{in}}}|$. The five blocks average over the observed pixels.

| Block | Definition |
| --- | --- |
| $S_0$ | Low-pass mean and power, $[\langle Z\rangle,\langle Z^2\rangle]$ |
| $S_1(j)$ | Mean wavelet modulus, $\langle \lvert U_j\rvert\rangle$ |
| $S_2(j)$ | Wavelet power, $\langle U_j^2\rangle$ |
| $S_3(j_a,j_b)$ | Amplitude–signed-field correlation, $\Gamma(\lvert U_{j_a}\rvert,U_{j_b})$ |
| $S_4(j_a,j_b,j_{\mathrm{out}})$ | Correlation of cascades with a common output scale, $\Gamma(Y_{j_a,j_{\mathrm{out}}},Y_{j_b,j_{\mathrm{out}}})$ |

The production config uses raw products $\Gamma(X,Y)=\langle XY\rangle$. Set `cov_subtract_mean: true` for centered covariance $\Gamma(X,Y)=\langle XY\rangle-\langle X\rangle\langle Y\rangle$. In the graph convention, larger $j$ is coarser. The production selection includes $j_a\le j_b$ for $S_3$ and $j_a\le j_b\le j_{\mathrm{out}}$ for $S_4$.

### Flat ST

Flat ST uses the small-angle limit of the Sph-ST wavelets on gnomonic FFT patches and saves the same four blocks. The `run_flat_st_null_gpu_full.sh` setup measures $j=9,10,11$ with five orientations. It selects `nside=8` cells with projected coverage above 0.3, synthesizes the band-limited input directly on a 512×512 grid over the native 256×256 WPH patch extent, and gates it to the owning cell. It uses periodic FFTs without padding and 2× refinement before the modulus. Final averages use equal solid-angle weights on observed native HEALPix pixels across the accepted cells.

## 1. Prepare the maps and make a queue

Use one directory per realization. The existing queue builder recognizes names of the form `<simulation>_r<rotation>_n<noise_id>`. For survey `mysurvey` and four tomographic bins, use:

```text
my_mocks/
  sim001_r0_n0/
    cosmology.json
    maps/
      mysurvey_mask.npy
      mysurvey_bin0_kappa.npy
      mysurvey_bin1_kappa.npy
      mysurvey_bin2_kappa.npy
      mysurvey_bin3_kappa.npy
```

Save each map and the mask as a one-dimensional full-sky HEALPix array in RING order, with `12 * nside**2` elements. The mask is true on observed pixels, where the convergence values must be finite. Put a nonempty dictionary of cosmological parameters in `cosmology.json`.

Replace the example paths and use the existing queue builder:

```bash
python - <<'PYQUEUE'
from run_st_DES_crossbin_graph_new import build_run_queue_ng

build_run_queue_ng(
    ng_out_dir="/path/to/my_mocks",
    graph_out_dir="/path/to/my_st/graph",
    run_queue_csv="/path/to/my_st/run_queue.csv",
    survey="mysurvey",
    tomo_bins=(0, 1, 2, 3),
)
PYQUEUE
```

Check the reported count of complete realizations. For a custom directory naming scheme, write the CSV directly with the header `path_maps,rot,delta_rot,noise_rel,path_measurement`. Use absolute paths. `path_maps` identifies the realization directory, and `path_measurement` is a unique graph output such as `/path/to/my_st/graph/sim001_r0_n0/cl+graphst.npy`. Record integer rotation and noise IDs and use `delta_rot=0` for precomputed maps. The three runners share this queue.

## 2. Make a YAML file per measurement

Copy the templates under new names, for example `config/my_graph.yml`, `config/my_spherical.yml`, and `config/my_flat.yml`.

| Measurement | YAML template | Runner | CPU backend |
| --- | --- | --- | --- |
| Graph ST | [config_new.yml](config/config_new.yml) | `run_st_DES_crossbin_graph_new.py` | `cpu` |
| Spherical ST | [config_ducc.yml](config/config_ducc.yml) | `run_st_DES_crossbin_ducc.py` | `numpy` |
| Flat ST | [config_flat.yml](config/config_flat.yml) | `run_st_DES_crossbin_flat.py` | `numpy` |

- In each copy, set `master_queue_csv` to the new CSV, `use_des_y6_mocks: false`, and `ng_survey`, `nside`, and `tomo_bins` to match the maps. Use separate writable `out_dir` and `temp_folder` paths for each method. Write literal absolute paths in YAML.
- For graph ST, set `cache_dir: null` to build the graph bank, or point to an existing bank built for the same graph settings. Graph ST writes to the CSV's `path_measurement`.
- For spherical and flat ST, keep `use_queue_output_paths: false` so they write under their own `out_dir` and replace the queue filename's `cl+graphst` token. Set flat ST's `reference_runner` to this checkout's `run_st_DES_crossbin_ducc.py`. Review patch size and wavelet scales if you change the resolution.


For GPU jobs, request a GPU in Slurm and use `backend: gpu` (graph, CuPy) or `backend: jax`, `jax_platform: gpu`, and `jax_enable_x64: true` (spherical and flat). GPU spherical ST needs compatible JAX, pixell, and DUCC builds.

The native spherical runner also accepts DES-Y6-format HDF5 shear mocks, as do the graph and flat runners. For that input branch, set `use_des_y6_mocks: true` and put the HDF5 file path in `path_maps`.

## 3. Write and submit a Slurm job

For a new dataset, save the following as `job_scripts/run_my_st.sh` and submit from the repository root with your Python environment active. Adjust resources after timing a pilot.

```bash
#!/bin/bash
#SBATCH --constraint=cpu
#SBATCH --qos=shared
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=04:00:00

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
runner=$1
config=$2
shift 2
srun --cpu-bind=cores python -u "$runner" --config "$config" "$@"
```

Set `max_runs: 1` in each YAML for a one-mock pilot. Replace `YOUR_ACCOUNT` with your Slurm allocation and submit one job per method:

```bash
sbatch -A YOUR_ACCOUNT job_scripts/run_my_st.sh run_st_DES_crossbin_graph_new.py config/my_graph.yml
sbatch -A YOUR_ACCOUNT job_scripts/run_my_st.sh run_st_DES_crossbin_ducc.py config/my_spherical.yml
sbatch -A YOUR_ACCOUNT job_scripts/run_my_st.sh run_st_DES_crossbin_flat.py config/my_flat.yml
```

Check the per-task logs and the saved `graph_st`, `spherical_st`, or `flat_st` arrays, including their `pair_index`. Graph and spherical files also contain `cl`. See [data formats](docs/DATA_FORMATS.md) for the layouts. For production, reset `max_runs: null`, leave `shard_id` and `n_shards` null, and add a contiguous array such as `--array=0-15` to each submission so the runners divide the queue across tasks.

## Data compression

First, inventory the graph, spherical, and flat measurement files and verify their data-vector shapes, tomographic pair order, scale choices, and saved pooling footprints. The current NG analysis uses the existing graph and spherical outputs and the j=7–12 flat outputs once that campaign is complete. Freeze the parameter order, prior, and cosmology-group splits before fitting; held-out cosmologies must stay outside both compressor fitting and SBI training.

Fit and select compressors using the historical n0 pool. Fit scaling, feature selection, PCA, and CCA only on compressor training rows, tune on its validation rows, and apply the frozen transformations to all later data. Compress each ST statistic independently; Cl has its own CCA fitted from graph measurement files. Concatenate the compressed blocks for joint summaries, and save the models and data identities with each result. The compression benchmark is currently a placeholder and does not select a method.

## SBI training

Prepare SBI datasets by applying those frozen compressors to the disjoint n1 pool, then check that cosmology, rotation, noise, and parameter order match across statistics. Keep all realizations of each validation or held-out cosmology together, and report the raw and in-prior counts. Train and validate NLE ensembles for Cl, each ST statistic, and their joint summaries.

Review validation results and diagnose MCMC chains for each NDE target separately before sampling held-out observations. Report constraints from matched posterior draws using full 68% widths, two-dimensional marginalized covariance figures of merit, and paired comparisons across cosmologies. Interpret the historical n0/n1 split with its shared simulated signals, the distinct spherical and flat pooling footprints, and the limited j=7–12 numerical validation in view. See the [inference workflow guide](docs/INFERENCE_PIPELINE.md) for the detailed run procedure and scientific caveats.
