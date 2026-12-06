# this file calculates the power spectrum of input kappa map and saves the data vector
# -----------------------------------
# Imports
# -----------------------------------
import numpy as np
import pandas as pd
import random
import pickle
import healpy as hp
import os
from pathlib import Path
import gc

from typing import List, Dict, Tuple

# -----------------------------------
# Cl helper functions
# -----------------------------------
def make_ell_bins(ell_min_log, ell_max_log, n_bins):
    edges = np.linspace(ell_min_log, ell_max_log, n_bins + 1) #log bins
    centers = 0.5 * (edges[1:] + edges[:-1])
    return edges, centers

def compute_cl(kappa_map, lmax):
    cl = hp.anafast(kappa_map, lmax=lmax)
    return cl  # shape (lmax+1,)

def bin_cl(cl, ell_edges, ell_centers, apply_ell2_factor=False, log_cl=False):
    """
    cl: 1D array of C_ell, indices are ell.
    ell_edges: array of bin edges (ints)
    ell_centers: bin centers (floats)
    """
    l = np.arange(len(cl))
    # Optionally weight by ell(ell+1)/2pi for more stable dynamic range
    cl_ = cl.copy()
    if apply_ell2_factor:
        factor = l * (l + 1) / (2 * np.pi)
        factor[0:2] = 0.0
        cl_ = cl_ * factor

    binned = []
    for i in range(len(ell_edges) - 1):
        lmin, lmax = ell_edges[i], ell_edges[i + 1]
        sel = (l >= lmin) & (l < lmax)
        if not np.any(sel):
            binned.append(0.0)
        else:
            # simple average; you could use inverse-variance or (2l+1)-weighting
            binned.append(np.mean(cl_[sel]))
    binned = np.array(binned)

    if log_cl:
        # small floor to avoid log(0)
        eps = 1e-10
        binned = np.log(binned + eps)

    return binned  # 1D summary vector

def calc_cl_one_map(kappa_dict, lmax, ell_min=30, n_ell_bins=25):
    '''
    computes power spectrum with binning for all tomo bins in one map
    kappa_dict:
        kappa_dict[i]=kappa map of tomo bin i
    '''
    tmp1, tmp2 = make_ell_bins(np.log(ell_min), np.log(lmax), n_ell_bins)
    ell_edges = np.exp(tmp1)
    ell_centers = np.exp(tmp2)

    tomo_bins = sorted(kappa_dict.keys())
    cl_out = np.zeros((len(tomo_bins), n_ell_bins))

    for zz, tomo in enumerate(tomo_bins):
        this_kappa = np.load(kappa_dict[tomo]['E'], allow_pickle=True)
        this_cl    = compute_cl(this_kappa, lmax)
        cl_out[zz] = bin_cl(this_cl, ell_edges, ell_centers)
        del this_kappa
        gc.collect()

    return cl_out, ell_centers

def calc_cl_all(train_kappa_chunks_dir,
    # label_train, 
    fid_kappa, 
    # label_fid,
    nside=512,
    ell_min=30,
    n_ell_bins=25,
    chunk_size=100,
    save_dir='/pscratch/sd/m/mzhao2/_tmp_cl',
    prefix='cl'):
    '''
    computes power spectrum with binning for all train and fiducial kappa maps
    '''
    import os
    import glob
    os.makedirs(save_dir, exist_ok=True)
    
    lmax = 3 * nside - 1
    
    if n_ell_bins > 0:
        
        tmp1, tmp2 = make_ell_bins(np.log(ell_min), np.log(lmax), n_ell_bins)
        ell_edges = np.exp(tmp1)
        ell_centers = np.exp(tmp2)
        '''
        # --- Train cl: one npz chunk at a time ---
        train_npz_files = sorted(glob.glob(os.path.join(train_kappa_chunks_dir, 'kappa_train_*.npz')))
        if len(train_npz_files) == 0:
            raise FileNotFoundError(f'No kappa_train_*.npz files found in {train_kappa_chunks_dir}')

        train_chunk_files = []
        for npz_path in train_npz_files:
            chunk_id = os.path.splitext(os.path.basename(npz_path))[0]  # e.g. kappa_train_0000
            cl_chunk_fname = os.path.join(save_dir, f'{prefix}_train_cl_{chunk_id}.npy')

            if os.path.exists(cl_chunk_fname):
                print(f'Skipping {chunk_id}, cl chunk already exists.')
                train_chunk_files.append(cl_chunk_fname)
                continue

            print(f'Loading {npz_path}')
            kappa_chunk = np.load(npz_path)['kappa']  # shape: [n_sims_in_chunk, n_tomo_bins, n_pix]

            cl_chunk = np.zeros((kappa_chunk.shape[0], kappa_chunk.shape[1], n_ell_bins), dtype=np.float64)
            for i in range(kappa_chunk.shape[0]):
                print(f'  Calculating train cl for sim {i}/{kappa_chunk.shape[0]} in {chunk_id}')
                for zz in range(kappa_chunk.shape[1]):
                    this_kappa = kappa_chunk[i, zz, :]
                    this_cl = compute_cl(this_kappa, lmax)
                    cl_chunk[i, zz, :] = bin_cl(this_cl, ell_edges, ell_centers)

            np.save(cl_chunk_fname, cl_chunk)
            print(f'Saved cl chunk to {cl_chunk_fname}')
            train_chunk_files.append(cl_chunk_fname)
        '''
        fid_cl   = np.zeros((fid_kappa.shape[0], fid_kappa.shape[1], n_ell_bins))
        for i in range(fid_kappa.shape[0]):
            print(f'calculating fid cl for {i}/{fid_kappa.shape[0]}')
            for zz in range(fid_kappa.shape[1]):
                this_kappa = fid_kappa[i, zz, :]
                this_cl = compute_cl(this_kappa, lmax)
                fid_cl[i, zz,:] = bin_cl(this_cl, ell_edges, ell_centers)
    # now train_cl and fid_cl have shape [num of sim, n_tomo_bins, n_ell_bins]
    else: #unbinned
        pass
        # cl_temp = compute_cl(train_kappa[0], lmax)
        # n_cl = len(cl_temp)
        # train_cl = np.zeros((len(train_kappa), n_cl), dtype=np.float64)
        # fid_cl = np.zeros((len(fid_kappa), n_cl), dtype=np.float64)
        # for i, kappa in enumerate(train_kappa):
        #     print(f'{i}/{len(train_kappa)}')
        #     cl = compute_cl(kappa, lmax)
        #     train_cl[i] = cl
    
        # for i, kappa in enumerate(fid_kappa):
        #     print(f'{i}/{len(fid_kappa)}')
        #     cl = compute_cl(kappa, lmax)
        #     fid_cl[i] = cl
    train_chunk_files = [f for f in Path(save_dir).iterdir() if f.is_file()]
    train_cl = np.concatenate([np.load(f) for f in train_chunk_files], axis=0)
    
    return train_cl, fid_cl 