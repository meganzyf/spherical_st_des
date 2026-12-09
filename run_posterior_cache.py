#!/usr/bin/env python3
import numpy as np
import pickle
from pathlib import Path
from LTU_train import (
    load_model_from_posterior, sample_comparison_posteriors,
    run_tarp_coverage, _realization_key,
)

OUTDIR = Path('/pscratch/sd/m/mzhao2/ng_nn_sbi/new_prior')
SBI = OUTDIR / 'sbi'
DATA_DIR = SBI / 'prepared_data'

PRIOR_LOW = np.array([0.15, 0.50, -1.0])
PRIOR_HIGH = np.array([0.50, 1.0, -0.5])
SEED = 1234


def load_data(label, required_stats):
    data = np.load(
        DATA_DIR / f'{label}.npy', allow_pickle=True
    ).item()

    for key, prior in [('prior_low', PRIOR_LOW),
                       ('prior_high', PRIOR_HIGH)]:
        if not np.allclose(data[key], prior, rtol=0, atol=1e-7):
            raise ValueError(f'{label}: {key} mismatch')

    if list(data['param_names']) != ['Omega_m', 'S8', 'w0']:
        raise ValueError(f'{label}: unexpected parameter order')

    for stat in required_stats:
        if stat not in data['x'] or 'test' not in data['x'][stat]:
            raise ValueError(f'{label}: missing {stat} test data')

    if not all(k in data and 'test' in data[k]
               for k in ('mock_ids', 'cosmology_ids', 'theta', 'indices')):
        raise ValueError(f'{label}: missing test metadata')
    if any(len(data[k]['test']) != len(data['theta']['test'])
           for k in ('mock_ids', 'cosmology_ids', 'indices')):
        raise ValueError(f'{label}: misaligned test metadata')

    print(label, len(data['theta']['test']), 'test realizations')
    return data


def main():
    # Load exactly the datasets used for MCMC diagnostics.
    #data_graph = load_data('graph', ['cl', 'graph_joint'])
    #data_sph = load_data('sph', ['sph_joint_cl'])
    #data_sph_pca = load_data('sph_pca', ['sph_joint_cl'])
    data_flat = load_data('flat_pca', ['flat_joint'])

    # Restore trained NLEs without retraining.
    # models_graph = {
    #     **load_model_from_posterior(SBI / 'graph', ['graph_joint']),
    #     **load_model_from_posterior(
    #         SBI / 'cl_retrained_seed5678', ['cl']
    #     ),
    # }
    # models_sph = load_model_from_posterior(
    #     SBI / 'sph', ['sph_joint_cl']
    # )
    # models_sph_pca = load_model_from_posterior(
    #     SBI / 'sph_pca', ['sph_joint_cl']
    # )
    models_flat = load_model_from_posterior(SBI/'flat_new', ['flat_joint'])

    # Original selection for the already completed multi-statistic run.
    # cid = np.asarray(data_graph['cosmology_ids']['test'])
    # rng = np.random.default_rng(SEED)
    # positions = np.sort([
    #     rng.choice(np.flatnonzero(cid == c))
    #     for c in np.unique(cid)
    # ])

    # Reuse exactly the original observations, independent of flat row order.
    reference = np.load(SBI / 'posteriors_full.npy', allow_pickle=True).item()
    if reference.get('split') != 'test' or list(reference['param_names']) != list(data_flat['param_names']):
        raise ValueError('Existing cache: split or parameter order mismatch')
    for key in ('prior_low', 'prior_high'):
        if not np.allclose(reference[key], data_flat[key], rtol=0, atol=1e-7):
            raise ValueError(f'Existing cache: {key} mismatch')
    ref_ids, ref_cid = reference['mock_ids'], reference['cosmology_ids']
    if ref_ids is None or ref_cid is None or len(ref_ids) != len(ref_cid):
        raise ValueError('Existing cache: missing or misaligned realization metadata')
    if len(set(ref_cid)) != len(ref_cid):
        raise ValueError('Existing cache must contain one realization per cosmology')
    flat_ids, flat_cid = data_flat['mock_ids']['test'], data_flat['cosmology_ids']['test']
    flat_keys = [_realization_key(m, c) for m, c in zip(flat_ids, flat_cid)]
    ref_keys = [_realization_key(m, c) for m, c in zip(ref_ids, ref_cid)]
    if len(flat_keys) != len(data_flat['theta']['test']) or len(set(flat_keys)) != len(flat_keys):
        raise ValueError('Flat test realization keys must be unique and row-aligned')
    lookup = {key: i for i, key in enumerate(flat_keys)}
    missing = [key for key in ref_keys if key not in lookup]
    if missing:
        raise ValueError(f'Flat data missing existing comparison mocks: {missing[:3]}')
    positions = np.array([lookup[key] for key in ref_keys], dtype=int)
    if not np.allclose(data_flat['theta']['test'][positions], reference['truth'], rtol=1e-6, atol=1e-7):
        raise ValueError('Flat and existing cache truth parameters differ')

    print(f'Selected {len(positions)} test cosmologies')

    sources = {
        # 'cl': (models_graph, data_graph, 'cl'),
        # 'graph_joint': (models_graph, data_graph, 'graph_joint'),
        # 'sph_joint': (models_sph, data_sph, 'sph_joint_cl'),
        # 'sph_pca_joint': (
        #     models_sph_pca, data_sph_pca, 'sph_joint_cl'
        # ),
        'flat_joint': (models_flat, data_flat, 'flat_joint'),
    }

    # save_path = SBI / 'posteriors_full.npy'
    save_path = SBI / 'posteriors_flat_pca.npy'
    coverage_path = SBI / 'flat_new' / 'coverage_flat.pkl'
    # for path in (save_path, coverage_path):
    #     if path.exists():
    #         raise FileExistsError(f'Output already exists: {path}')

    # Validated Step 2 sampling configuration.
    cache = sample_comparison_posteriors(
        sources=sources,
        stats=['flat_joint'],
        positions=positions,
        num_samples=5000,
        seed=SEED,
        sample_method='slice_np_vectorized',
        sample_params=dict(
            num_chains=8, burn_in=1000, thin=1
        ),
        save_path=save_path,
    )

    for stat, samples in cache['samples'].items():
        print(stat, samples.shape)
    print('Saved:', save_path)
    # cov_graph = run_tarp_coverage(
    #     models_graph, data_graph,
    #     stats=['cl','graph_joint'], num_samples=2000, max_points=None,
    #     one_per_cosmology=True, test_is_prior_predictive=False,
    #     seed=1234, sample_method='slice_np_vectorized',
    #     sample_params=dict(num_chains=8, burn_in=1000, thin=5),
    #     num_alpha_bins=15, num_bootstrap=100,
    # )
    # with (SBI/'graph'/'coverage_graph.pkl').open('wb') as f:
    #     pickle.dump(cov_graph, f)
    # cov_sph = run_tarp_coverage(
    #     models_sph, data_sph,
    #     stats=['sph_joint_cl'], num_samples=2000, max_points=None,
    #     one_per_cosmology=True, test_is_prior_predictive=False,
    #     seed=1234, sample_method='slice_np_vectorized',
    #     sample_params=dict(num_chains=8, burn_in=1000, thin=5),
    #     num_alpha_bins=15, num_bootstrap=100,
    # )
    # with (SBI/'sph'/'coverage_graph.pkl').open('wb') as f:
    #     pickle.dump(cov_sph, f)
    # cov_sph_pca = run_tarp_coverage(
    #     models_sph_pca, data_sph_pca,
    #     stats=['sph_joint_cl'], num_samples=2000, max_points=None,
    #     one_per_cosmology=True, test_is_prior_predictive=False,
    #     seed=1234, sample_method='slice_np_vectorized',
    #     sample_params=dict(num_chains=8, burn_in=1000, thin=5),
    #     num_alpha_bins=15, num_bootstrap=100,
    # )
    # with (SBI/'sph_pca'/'coverage_graph.pkl').open('wb') as f:
    #     pickle.dump(cov_sph_pca, f)




    # TARP uses the same selected realizations as the matched posterior cache.
    coverage_data = dict(data_flat)
    for key in ('theta', 'mock_ids', 'cosmology_ids', 'indices'):
        coverage_data[key] = dict(data_flat[key], test=np.asarray(data_flat[key]['test'])[positions])
    coverage_data['x'] = {'flat_joint': dict(data_flat['x']['flat_joint'],
        test=np.asarray(data_flat['x']['flat_joint']['test'])[positions])}
    cov_flat = run_tarp_coverage(
        models_flat, coverage_data,
        stats=['flat_joint'], num_samples=2000, max_points=None,
        one_per_cosmology=True, test_is_prior_predictive=False,
        seed=SEED, sample_method='slice_np_vectorized',
        sample_params=dict(num_chains=8, burn_in=1000, thin=5),
        num_alpha_bins=15, num_bootstrap=100,
    )
    cov_flat['test_positions'] = positions[np.asarray(cov_flat['test_positions'], dtype=int)]
    coverage_path.parent.mkdir(parents=True, exist_ok=True)
    with coverage_path.open('wb') as f:
        pickle.dump(cov_flat, f)
    print('Saved:', coverage_path)


if __name__ == '__main__':
    main()
