# NG j=7–12 compression and SBI workflow

This is the task-specific context and run guide for the new inference layout. The measurement runners and their queue remain at the repository root. The inference code is under `inference/`; `run_inference.py` runs one stage at a time. Source implementations were ported from the inspected CFS `NN_train_new.py`, `LTU_train_new.py`, `flat_st_cca_helpers.py`, `step1_nle_diagnostics.py`, and `sbi_diagnose_helpers.py` without changing their public functions. `benchmark_compression.py` is intentionally a placeholder.

## Frozen analysis choices

- Graph: the existing `/pscratch/sd/m/mzhao2/graph_st_ng` files, 910 ST features per four-bin realization.
- Spherical: the existing `/pscratch/sd/m/mzhao2/spherical_st_ng` files, j=7–12 and 73,100 ST features.
- Flat: the j=7–12 CPU campaign under `/pscratch/sd/m/mzhao2/spherical_st_des/flat_st_ng_null_j7_12_cpu`, 73,100 ST features. Wait for the active campaign to finish and validate its output inventory before fitting.
- The saved spherical and flat pooling footprints are retained separately. This analysis cannot attribute their constraint differences solely to geometry.
- Compressor fit/selection uses n0; SBI train/validation uses n1. Their simulated signals at the same cosmology and rotation are related, so disjoint noise IDs do not establish independent underlying structure. This is the historical split explicitly requested for this run.
- The 64 listed held-out cosmologies stay out of both fitting stages. Both noise realizations of held-out cosmologies are reserved for tests. Split membership is frozen before the prior cut.
- Spherical and flat inference uses the full j=7–12 vector. Only j=9–11 currently have the recorded local 5% numerical screen; the other scales need validation before scientific geometry claims.
- Cl uses its own graph-file CCA. Each ST block is compressed independently; joint summaries concatenate compressed blocks and Cl.
- The wide prior in `config/inference_ng_j7_12.yml` follows `NG_mocks_sbi_new.ipynb`; the compression ranks are explicit historical/proposed choices. Calibration and optimality are unverified. A changed prior, selection, measurement, or recipe needs a new output root and new models.

## Outputs and safeguards

`catalog` resolves queue paths to the actual output roots and writes `catalog.csv` plus `manifest.json` under `output_root`. It reports the present count for each method. Later stages refuse an incomplete three-method inventory; they validate shapes and tomographic order. Output files are created exclusively, so rerunning a stage into the same output path will fail rather than overwrite existing results. Only trusted locally produced pickle-backed `.npy` files should be loaded.

The run stages are `catalog → fit-compression → prepare-sbi → train-nle → diagnose → sample → report`. The compute stages require an existing Slurm allocation; NLE training as configured requires a GPU allocation. No command here submits or changes a job.

## Commands

From `/global/homes/m/mzhao2/spherical_st_des` with the existing `des-graphscat` environment active:

```bash
python run_inference.py catalog --check-only
```

Once all three methods have 5,784 available outputs, freeze the catalog with `python run_inference.py catalog`. Inspect its `catalog.csv` and manifest. Then run the following on a compute node in an existing Slurm allocation:

```bash
for method in graph sph flat; do python run_inference.py fit-compression --method "$method"; done
for method in graph sph flat; do python run_inference.py prepare-sbi --method "$method"; done
for method in graph sph flat; do python run_inference.py train-nle --method "$method"; done
for method in graph sph flat; do python run_inference.py diagnose --method "$method" --positions 0; done
python run_inference.py sample --positions 0
```

`sample` requires the per-component R-hat/ESS diagnostic gate for every requested statistic and position. Inspect each NDE trace/rank plot and the validation diagnostics before treating that gate as sufficient. For one observation per in-prior held-out cosmology, use `--positions one-per-cosmology` for diagnostics and sampling in a fresh output root. Explicit comma-separated row indices are also accepted. Repeating a completed stage requires a new output root. The inference functions match cosmology, rotation, and noise across methods rather than assuming row alignment.

On the login node, summarize the cached draws:

```bash
python run_inference.py report
```

The `constraints.csv` table reports full q84−q16 widths, 2D marginal covariance FoM in `Omega_m,S8`, and paired ratios relative to Cl. For two or more held-out cosmologies, `paired_summary.csv` gives cosmology-bootstrap 95% intervals for paired FoM ratios. A single held-out observation is a diagnostic result, not a population constraint or calibration result.

## Compression benchmark

```bash
python -c "from benchmark_compression import benchmark_methods; benchmark_methods()"
```

This currently raises `NotImplementedError` by design. Future benchmark work should compare methods using identical frozen cosmology splits, n0 fitting/selection only, n1 SBI validation, and held-out tests, with validation metrics and resource costs. Do not choose a method from test contours.

## Documentation maintenance

After a validated run, update `PROJECT_STATUS.md` (inventory and stage status), `DATA_FORMATS.md` (catalog/bundle identities), `ANALYSIS_DECISIONS.md` (prior, ranks, footprint and n0/n1 limitations), `BENCHMARKS.md` (numerical and inference results), `CHANGELOG.md` (implementation), and `PROJECT_CONTEXT.md` (new source register). Those existing documents were not changed in this implementation.
