# Scattering Transform measurements

Run graph, spherical, and flat-sky scattering transforms (ST) from the repository root. Use a Python environment with the runners' dependencies (sample conda environment yaml file uploaded), including NumPy, SciPy, healpy, PyYAML, h5py, PyGSP, PyTorch, pixell, and DUCC. The examples below use CPU backends.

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

The supplied [job scripts](job_scripts/) show the launch pattern. Several have paths, allocations, or queue-size checks specific to the original NG campaign. For a new dataset, save the following as `job_scripts/run_my_st.sh` and submit from the repository root with your Python environment active. Adjust resources after timing a pilot.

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
