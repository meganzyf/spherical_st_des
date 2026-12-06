import os
_DEFAULT_TOMO_WORKERS = int(os.environ.get('TOMO_WORKERS', '4'))
_TOTAL_CPUS = int(os.environ.get('SLURM_CPUS_PER_TASK',
                    os.environ.get('SLURM_CPUS_ON_NODE',
                    os.environ.get('OMP_NUM_THREADS', '16'))))
_THREADS_PER_WORKER = max(1, _TOTAL_CPUS // max(1, _DEFAULT_TOMO_WORKERS))
for _var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_var] = str(_THREADS_PER_WORKER)
import numpy as np
import pywph as pw
import healpy as hp
import glob 
import timeit
#from mpi4py import MPI
import copy
import gc
#import frogress
#from LSS_forward_model.PKDGRAV_and_postprocessing_utilities import *

def convert_to_pix_coord(ra, dec, nside=1024):
    """
    Converts RA,DEC to hpix coordinates
    """
    theta = (90.0 - dec) * np.pi / 180.
    phi = ra * np.pi / 180.
    pix = hp.ang2pix(nside, theta, phi, nest=False)
    return pix


def unrotate_map(rotated_map, nside_maps, rot, delta_=0.0):
    """
    Invert the rotate_and_rebin operation at map level.

    Parameters
    ----------
    rotated_map : array-like, shape (hp.nside2npix(nside_maps),)
        The map AFTER your rotate_and_rebin-style transformation (defined on nside_maps).
    nside_maps : int
        Target NSIDE of the (unrotated) map you want back.
    rot : int
        Same 'rot' used in rotate_and_rebin (0..3).
    delta_ : float, optional
        Same delta_ used in rotate_and_rebin (degrees added to angle_by_rot[rot]).

    Returns
    -------
    unrotated_map : np.ndarray
        Map sampled to undo the rotation/mirroring.
    """
    # Forward settings (same as rotate_and_rebin)
    angle_by_rot = [0, 180, 90, 270]   # degrees
    flip_by_rot  = [False, False, True, True]

    ang  = angle_by_rot[rot] + delta_
    flip = flip_by_rot[rot]

    rotu = hp.rotator.Rotator(rot=[ang, 0, 0], deg=True)

    npix = hp.nside2npix(nside_maps)
    # Pixel centers of the *unrotated* target grid
    pix = np.arange(npix)
    theta, phi = hp.pix2ang(nside_maps, pix)          # (theta, phi)

    # Apply the *forward* transform to find where to sample from in the rotated map
    rot_theta, rot_phi = rotu(theta, phi)
    if flip:
        rot_theta = np.pi - rot_theta                 # same flip as forward op (its own inverse)

    # Pixels in the rotated map corresponding to those directions
    src_pix = hp.ang2pix(nside_maps, rot_theta, rot_phi)

    # Pull sampling (no holes); if you need smoothing, consider bilinear/neighbor averaging
    unrotated_map = np.asarray(rotated_map)[src_pix]
    return unrotated_map



def IndexToDeclRa(index, nside, nest=False):
    """
    Convert HEALPix pixel index to (Dec, RA) in degrees.

    Parameters
    ----------
    index : array-like or int
        HEALPix pixel index/indices.
    nside : int
        HEALPix NSIDE.
    nest : bool, optional
        If True, assume NESTED ordering; else RING.

    Returns
    -------
    dec, ra : ndarray
        Declination and Right Ascension in degrees.
    """
    theta, phi = hp.pixelfunc.pix2ang(nside, index, nest=nest)
    return -np.degrees(theta - np.pi/2.0), np.degrees(phi)


def g2k_sphere(gamma1, gamma2, mask, nside=1024, lmax=2048):
    """
    Convert shear to convergence on a sphere. In put are all healpix maps.
    """

    gamma1_mask = gamma1 * mask
    gamma2_mask = gamma2 * mask

    KQU_masked_maps = [gamma1_mask, gamma1_mask, gamma2_mask]
    alms = hp.map2alm(KQU_masked_maps, lmax=lmax, pol=True)  # Spin transform!


    ell, emm = hp.Alm.getlm(lmax=lmax)


    almsE = alms[1] * 1. * ((ell * (ell + 1.)) / ((ell + 2.) * (ell - 1))) ** 0.5
    almsB = alms[2] * 1. * ((ell * (ell + 1.)) / ((ell + 2.) * (ell - 1))) ** 0.5

    almsE[ell == 0] = 0.0
    almsB[ell == 0] = 0.0
    almsE[ell == 1] = 0.0
    almsB[ell == 1] = 0.0



    almssm = [alms[0], almsE, almsB]


    kappa_map_alm = hp.alm2map(almssm[0], nside=nside, lmax=lmax, pol=False)
    E_map = hp.alm2map(almssm[1], nside=nside, lmax=lmax, pol=False)
    B_map = hp.alm2map(almssm[2], nside=nside, lmax=lmax, pol=False)

    return E_map, B_map, almsE, alms


import numpy as np
import h5py

def save_maps_h5(path, d, compression="gzip", compression_opts=4):
    with h5py.File(path, "w") as f:
        for key, val in d.items():
            if isinstance(key, int):
                grp = f.create_group(str(key))
                for subkey, arr in val.items():
                    grp.create_dataset(
                        subkey,
                        data=arr,
                        compression=compression,
                        compression_opts=compression_opts if compression == "gzip" else None,
                    )
            elif key == "sims_parameters":
                meta = f.create_group("sims_parameters")
                for mk, mv in val.items():
                    if isinstance(mv, np.ndarray):
                        meta.create_dataset(
                            mk,
                            data=mv,
                            compression=compression,
                            compression_opts=compression_opts if compression == "gzip" else None,
                        )
                    elif isinstance(mv, (list, tuple)):
                        meta.create_dataset(mk, data=np.asarray(mv))
                    elif isinstance(mv, (str, bytes)):
                        meta.attrs[mk] = mv
                    else:
                        meta.attrs[mk] = mv
            else:
                raise ValueError(f"Unexpected key: {key}")

def load_maps_h5(path):
    d = {}
    with h5py.File(path, "r") as f:
        for key in f.keys():
            if key.isdigit():
                ikey = int(key)
                d[ikey] = {}
                for subkey in f[key].keys():
                    d[ikey][subkey] = f[key][subkey][()]
            elif key == "sims_parameters":
                d["sims_parameters"] = {}
                for mk in f[key].keys():
                    d["sims_parameters"][mk] = f[key][mk][()]
                for mk, mv in f[key].attrs.items():
                    d["sims_parameters"][mk] = mv
    return d
'''
def cut_patches(maps, mask, nside_small = 8,threshold = 0.3, temp_dir ='./'):
    delta = np.sqrt(hp.nside2pixarea(nside_small, degrees = True))*4
    keys_ = list(maps.keys())
    keys__ = list(maps[keys_[0]].keys())
    
        
    # test maps -----------------------------
    mask_small = hp.ud_grade(mask,nside_out=nside_small)
    map_test_uniform = np.ones(len(mask))
    mask_pix = mask_small!=0.
    
    
    # this is to know which part to mask ---
    map_indexes = np.arange(hp.nside2npix(nside_small))
    map_indexes_large = np.arange(hp.nside2npix(nside))
    dec_large,ra_large = IndexToDeclRa(map_indexes_large, nside,nest= False)
    pix_large_convert = convert_to_pix_coord(ra_large,dec_large, nside=nside_small)
    
    # these are the centers
    dec_,ra_ = IndexToDeclRa(map_indexes, nside_small,nest= False)
    pairs_ = np.vstack([ra_[mask_pix],dec_[mask_pix],map_indexes[mask_pix]])
    
    pairs = []
    
    count_area = 0
    
    #print ('delta: ',delta)
   # print ('number of patches: ',len(map_indexes))
    pixels = int(delta/(hp.nside2resol(nside, arcmin=True)/60))
    res = hp.nside2resol(nside, arcmin=True)
    xsize=2**int(np.log2(pixels))
    
    #print ('resolution [arcmin]: ',res)
    #print ('pixels per side: ',xsize)
    #print ('frame size [deg]: ',xsize*res/60.)
    
    for i in (range(pairs_.shape[1])):
        ra_,dec_,i_ = pairs_[:,i]
    
    
        mask_ = np.in1d(pix_large_convert, i_)
        
        map_test_ = np.array(mask, copy=True, dtype=np.float32)
        map_test_[~mask_] = 0.
        
        m_ref = hp.gnomview(map_test_, rot=(ra_, dec_), xsize=xsize, no_plot=True,
                            reso=res, return_projected_map=True)
        
        frac = np.sum(m_ref.data) / np.sum(mask_)
        if frac > threshold:
            pairs.append([ra_, dec_, i_])
            count_area += (res/60.)**2 * np.sum(m_ref)
        del map_test_
        gc.collect()
    
    fields_patches = dict()
    weights = dict()
    for key in maps.keys():
        fields_patches[key] = dict()
        weights[key] = dict()
        for key2 in maps[key].keys():
    
            patches = []
            ww = []

            mute_field = np.load(maps[key][key2],allow_pickle=True)#.item()
            for i in (range(len(pairs))):
                ra_,dec_,i_ = pairs[i]
                
                fieldc = np.array(mute_field, copy=True, dtype=np.float32)
                mask_ = np.in1d(pix_large_convert,i_)
                fieldc[~mask_] = 0.
                mt1 = hp.gnomview(fieldc, rot=(ra_,dec_), xsize=xsize ,no_plot=True,reso=res,return_projected_map=True)
    
                patches.append(mt1.data)
                ww.append(1.*np.sum(mt1.data!=0)/len(mt1.data.flatten()))
                del fieldc
            del mute_field
            gc.collect()


            np.save(temp_dir+'/patches_{0}_{1}.npy'.format(key,key2),patches)
            np.save(temp_dir+'/ww_{0}_{1}.npy'.format(key,key2),ww)
            fields_patches[key][key2] = temp_dir+'/patches_{0}_{1}.npy'.format(key,key2)
            weights[key][key2] = temp_dir+'/ww_{0}_{1}.npy'.format(key,key2)
            del patches
            del ww
            gc.collect()
    return fields_patches,weights


def compute_wph(label, M, N, J, L, j_min, dn,
                patch1, patch2, weight1, weight2,
                n_chunks=6):
    WPH = []
    wph_op = pw.WPHOp(M, N, J, L=L, j_min=j_min, dn=dn, device='cpu')

    for tomo1 in patch1.keys():
        p1 = np.load(patch1[tomo1][label], allow_pickle=True)
        w1 = np.asarray(np.load(weight1[tomo1][label], allow_pickle=True), dtype=np.float64)
        print (w1)
        if p1.shape[0] != len(w1):
            raise ValueError(
                f"Mismatch for tomo1={tomo1}: {p1.shape[0]} patches but {len(w1)} weights"
            )

        wsum = np.sum(w1)
        if wsum == 0:
            raise ValueError(f"Sum of weights is zero for tomo1={tomo1}")

        # split patch indices into chunks
        idx_chunks = np.array_split(np.arange(p1.shape[0]), n_chunks)

        for tomo2 in patch2.keys():
            p2 = np.load(patch2[tomo2][label], allow_pickle=True)

            if p2.shape[0] != p1.shape[0]:
                raise ValueError(
                    f"Mismatch tomo1={tomo1}, tomo2={tomo2}: "
                    f"{p1.shape[0]} patches in p1 vs {p2.shape[0]} in p2"
                )

            s01_acc = None
            c01_acc = None

            for idx in idx_chunks:
                if len(idx) == 0:
                    continue

                p1_chunk = p1[idx]
                p2_chunk = p2[idx]
                w1_chunk = w1[idx]

                # compute WPH on this mini-batch
                wph = wph_op([p1_chunk, p2_chunk], cross=True, ret_wph_obj=True)
                wph.to_isopar()

                s01, _ = wph.get_coeffs("S01")
                c01, _ = wph.get_coeffs("C01")

                s01 = np.asarray(s01).real
                c01 = np.asarray(c01).real

                # weighted accumulation
                # shape expected: (n_chunk_patches, n_coeffs)
                weighted_s01 = np.sum(s01 * w1_chunk[:, None], axis=0)
                weighted_c01 = np.sum(c01 * w1_chunk[:, None], axis=0)

                if s01_acc is None:
                    s01_acc = weighted_s01
                    c01_acc = weighted_c01
                else:
                    s01_acc += weighted_s01
                    c01_acc += weighted_c01

                del p1_chunk, p2_chunk, w1_chunk, wph, s01, c01, weighted_s01, weighted_c01
                gc.collect()

            s01_avg = s01_acc / wsum
            c01_avg = c01_acc / wsum

            WPH.extend(s01_avg)
            WPH.extend(c01_avg)

            del p2, s01_acc, c01_acc, s01_avg, c01_avg
            gc.collect()

        del p1, w1
        gc.collect()

    del wph_op
    gc.collect()
    return WPH
'''    

import scipy
import scipy.special
import healpy as hp
import numpy as np

class Alm(object):
    """This class provides some static methods for alm index computation.
    * getlm(lmax,i=None)
    * getidx(lmax,l,m)
    * getsize(lmax,mmax=-1)
    * getlmax(s,mmax=-1)
    """
    def __init__(self,lmax):
        pass

    @staticmethod
    def getlm(lmax,i=None):
        """Get the l and m from index and lmax.
        
        Parameters:
        - lmax
        - i: the index. If not given, the function return l and m
             for i=0..Alm.getsize(lmax)
        """
        if i is None:
            i=np.arange(Alm.getsize(lmax))
        m=(np.ceil(((2*lmax+1)-np.sqrt((2*lmax+1)**2-8*(i-lmax)))/2)).astype(int)
        l = i-m*(2*lmax+1-m)/2
        return (l,m)

    @staticmethod
    def getidx(lmax,l,m):
        """Get index from lmax, l and m.
        
        Parameters:
        - lmax
        - l
        - m
        """
        return m*(2*lmax+1-m)/2+l

    @staticmethod
    def getsize(lmax,mmax=-1):
        if mmax<0 or mmax > lmax:
            mmax=lmax
        return mmax*(2*lmax+1-mmax)/2+lmax+1

    @staticmethod
    def getlmax(s,mmax=-1):
        if mmax >= 0:
            x=(2*s+mmax**2-mmax-2)/(2*mmax+2)
        else:
            x=(-3+np.sqrt(1+8*s))/2
        if x != np.floor(x):
            return -1
        else:
            return int(x)

def almxfl(alm,fl,mmax=-1,inplace=False):
    """Multiply alm by a function of l. The function is assumed
    to be zero where not defined.
    If inplace is True, the operation is done in place. Always return
    the alm array (either a new array or the modified input array).
    """
    # this is the expected lmax, given mmax
    lmax = Alm.getlmax(alm.size,mmax)
    if lmax < 0:
        raise TypeError('Wrong alm size for the given mmax.')
    if mmax<0:
        mmax=lmax
    fl = np.array(fl)
    if inplace:
        almout = alm
    else:
        almout = alm.copy()
    for l in range(lmax+1):
        if l < fl.size:
            a=fl[l]
        else:
            a=0
        i=(Alm.getidx(lmax,l,np.arange(min(mmax,l)+1))).astype(int)
        almout[i] *= a
    return almout
    
def transform_and_smooth(e1,e2, smoothing_scales = [3], nside=1024, lmin = 50, lmax=2000,rotx = 0,delta_rot = 0):
    ell, emm = hp.Alm.getlm(lmax=lmax)
    KQU_masked_maps = [e1,e1,e2]
    alms = hp.map2alm(KQU_masked_maps, lmax=lmax, pol=True)  # Spin transform!
            
    # E modes
    almsE = alms[1] * 1. * ((ell * (ell + 1.)) / ((ell + 2.) * (ell - 1))) ** 0.5
    almsE[ell == 0] = 0.0
    almsE[ell == 1] = 0.0
    almsE[ell < lmin] = 0
    del alms

    E_map = hp.alm2map(almsE, nside=nside, lmax=lmax, pol=False)

    if (rotx == 0) and (delta_rot == 0):
        E_map_rot = E_map
    else:
        E_map_rot = unrotate_map(E_map, nside, rotx, delta_=delta_rot)
        almsE = hp.map2alm(E_map_rot, lmax=lmax, pol=False)
        del E_map
        gc.collect()
        
    smoothed_maps = []
    for j, sm in enumerate(smoothing_scales):
        #conversion to radiant
        sm_rad =(sm/60.)*np.pi/180.  

        # smoothing kernel (top-hat)
        A = 1./(2*np.pi*(1.-np.cos(sm_rad)))
        B = (2*np.pi/(2.*ell+1.0))
        fact = -B*(scipy.special.eval_legendre(ell+1,np.cos(sm_rad))-scipy.special.eval_legendre(ell-1,np.cos(sm_rad)))*A;
        fact[0] = 1

        # multiply the field alms with the smoothing kernel
        alms1 = almxfl(almsE,fact,inplace=False)
        # convert bak to map
        smoothed_maps.append(hp.alm2map(alms1, nside= nside, lmax=lmax, pol=False))
    return E_map_rot,smoothed_maps

# MZ: try parallelized version of pre_process; also compute binned Cl directly here #
from multiprocessing import Pool, Manager

def _make_ell_bins(ell_min, ell_max, n_bins):
    tmp1 = np.linspace(np.log(ell_min), np.log(ell_max), n_bins + 1)
    tmp2 = 0.5 * (tmp1[1:] + tmp1[:-1])
    return np.exp(tmp1), np.exp(tmp2)


def _bin_cl(cl, ell_edges):
    ell = np.arange(len(cl))
    out = np.zeros(len(ell_edges) - 1, dtype=np.float64)
    for b in range(len(ell_edges) - 1):
        sel = (ell >= ell_edges[b]) & (ell < ell_edges[b + 1])
        out[b] = np.mean(cl[sel]) if np.any(sel) else 0.0
    return out
def _process_one_tomo(args):
    """Worker function — runs in a separate process (pure CPU)."""

    (i, map_i, nside, lmin, lmax,
     smoothing_scales, rotx, delta_rot, temp_dir,
     return_cl, ell_min, n_ell_bins) = args

    npix = nside**2 * 12

    # ------------------------------------------------------------
    # Build full-sky shear maps
    # ------------------------------------------------------------
    null_map_e1 = np.zeros(npix)
    null_map_e2 = np.zeros(npix)

    idx = map_i["idx_"]

    null_map_e1[idx] = map_i["e1"]
    null_map_e2[idx] = map_i["e2"]

    null_map_e1[~np.isfinite(null_map_e1)] = 0.0
    null_map_e2[~np.isfinite(null_map_e2)] = 0.0

    # ------------------------------------------------------------
    # Survey mask in the ORIGINAL coordinates
    # ------------------------------------------------------------
    valid = (
        np.isfinite(map_i["e1"])
        & np.isfinite(map_i["e2"])
    )

    mask_sims = np.zeros(npix, dtype=bool)
    mask_sims[idx[valid]] = True

    # ------------------------------------------------------------
    # Shear -> E mode.
    #
    # transform_and_smooth() unrotates E whenever
    # rotx != 0 OR delta_rot != 0.
    # ------------------------------------------------------------
    E, E_sm = transform_and_smooth(
        null_map_e1,
        null_map_e2,
        smoothing_scales=smoothing_scales,
        nside=nside,
        lmin=lmin,
        lmax=lmax,
        rotx=rotx,
        delta_rot=delta_rot,
    )

    # ------------------------------------------------------------
    # Put mask into the SAME coordinate system as E
    # ------------------------------------------------------------
    if (rotx != 0) or (delta_rot != 0):
        mask_out = unrotate_map(
            mask_sims,
            nside,
            rotx,
            delta_=delta_rot,
        ).astype(bool)
    else:
        mask_out = mask_sims.copy()

    # ------------------------------------------------------------
    # Apply aligned mask
    # ------------------------------------------------------------
    E_masked = E * mask_out

    e_path = os.path.join(
        temp_dir,
        f"{i}_E.npy"
    )
    np.save(e_path, E_masked)

    # ------------------------------------------------------------
    # Optional smoothed maps
    # ------------------------------------------------------------
    esm_path = None

    if len(smoothing_scales) > 0:
        esm_path = os.path.join(
            temp_dir,
            f"{i}_Esm.npy"
        )
        np.save(
            esm_path,
            np.asarray(E_sm)
        )

    # ------------------------------------------------------------
    # Cl from correctly masked E map
    # ------------------------------------------------------------
    cl_binned = None
    ell_centers = None

    if return_cl:
        ell_edges, ell_centers = _make_ell_bins(
            ell_min,
            lmax,
            n_ell_bins,
        )

        cl_binned = _bin_cl(
            hp.anafast(
                E_masked,
                lmax=lmax
            ),
            ell_edges,
        )

    # ------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------
    del (
        null_map_e1,
        null_map_e2,
        mask_sims,
        E,
        E_sm,
        E_masked,
    )
    gc.collect()

    return (
        i,
        mask_out,
        e_path,
        esm_path,
        cl_binned,
        ell_centers,
    )



def pre_process_maps_parallel(map_, nside, lmin, lmax, tomo_bin,
                               smoothing_scales, rotx, delta_rot, temp_dir,
                               n_workers=4, return_cl=False,
                               ell_min=30, n_ell_bins=25):
    """
    Parallelized version of pre_process_maps.
    - return_cl=True computes the binned Cl inside each tomo worker from the
      already-in-memory masked E map, avoiding a later serial reload + anafast loop.
    - if smoothing_scales == [], no empty Esm files are written.
    """
    os.makedirs(temp_dir, exist_ok=True)
    n_workers = min(int(n_workers), len(tomo_bin))
    args_list = [
        (i, map_[i], nside, lmin, lmax,
         smoothing_scales, rotx, delta_rot, temp_dir,
         return_cl, ell_min, n_ell_bins)
        for i in tomo_bin
    ]

    maps_dict    = {i: {} for i in tomo_bin}
    maps_sm_dict = {i: {} for i in tomo_bin}
    mask         = None

    with Pool(processes=n_workers) as pool:
        results = pool.map(_process_one_tomo, args_list)

    tomo_to_row = {tomo: row for row, tomo in enumerate(sorted(tomo_bin))}
    cl_out = np.zeros((len(tomo_bin), n_ell_bins), dtype=np.float64) if return_cl else None
    ell_centers_out = None

    # collect results — pool.map preserves order
    for i, mask_out, e_path, esm_path, cl_binned, ell_centers in results:
        maps_dict[i]['E'] = e_path
        maps_sm_dict[i]['E'] = esm_path
        if i == tomo_bin[0]:
            mask = mask_out
        if return_cl:
            cl_out[tomo_to_row[i]] = cl_binned
            if ell_centers_out is None:
                ell_centers_out = ell_centers

    if return_cl:
        return maps_dict, maps_sm_dict, mask, (cl_out, ell_centers_out)
    return maps_dict, maps_sm_dict, mask
'''
def pre_process_maps(map_, nside, lmin, lmax, tomo_bin, smoothing_scales, rotx, delta_rot, temp_dir):
    maps_dict = {}
    maps_sm_dict = {}

    npix = nside**2 * 12

    
    for i in tomo_bin:
        maps_dict[i] = {}
        maps_sm_dict[i] = {}

        null_map_e1 = np.zeros(npix)
        null_map_e1[map_[i]['idx_']] = map_[i]['e1']
        
        

        null_map_e2 = np.zeros(npix)
        null_map_e2[map_[i]['idx_']] = map_[i]['e2']

        null_map_e1[null_map_e1 != null_map_e1] = 0.
        null_map_e2[null_map_e2 != null_map_e2] = 0.
        

        mask_sims = null_map_e2 != 0

        E, E_sm = transform_and_smooth(
            null_map_e1,
            null_map_e2,
            smoothing_scales=smoothing_scales,
            nside=nside,
            lmin=lmin,
            lmax=lmax,
            rotx=rotx,
            delta_rot=delta_rot
        )
        #print (E)

        np.save(temp_dir+'/{0}_E.npy'.format(i), E * mask_sims)
        np.save(temp_dir+'/{0}_Esm.npy'.format(i), np.array(E_sm))
        
        maps_dict[i]['E'] = temp_dir+'/{0}_E.npy'.format(i)# E * mask_sims
        maps_sm_dict[i]['E'] = temp_dir+'/{0}_Esm.npy'.format(i)

        if i == tomo_bin[0]:
            mask = copy.copy(mask_sims)
            if rotx!=0:
                mask_sims_rot = unrotate_map(mask_sims, nside, rotx, delta_=delta_rot)
                mask = copy.copy(mask_sims_rot)
                del mask_sims_rot
        # free large temporaries no longer needed
        del null_map_e1, null_map_e2, mask_sims, E, E_sm
        gc.collect()

    return maps_dict, maps_sm_dict, mask 
'''
def compute_moments(maps_sm_dict,label = 'E'):
    mom_2 = []
    mom_3 = []    
    n = len(maps_sm_dict)
    # Loop through tomographic bins
    for i in range(n):
        map_i = np.load(maps_sm_dict[i][label],allow_pickle=True)#.item()
        
        for j in range(i,n):
            map_j = np.load(maps_sm_dict[j][label],allow_pickle=True)#.item()
            mom_2.extend(np.mean(map_i*map_j,axis=1))
            for k in range(j, n):
                map_k = np.load(maps_sm_dict[k][label],allow_pickle=True)#.item()
                
                mom_3.extend(np.mean(map_i*map_j*map_k,axis=1))
                del map_k
                gc.collect()
            del map_j
            gc.collect()
        del map_i
        gc.collect()
        
    return np.array(mom_2),np.array(mom_3)








if __name__ == '__main__':

    temp_folder = '/pscratch/sd/m/mgatti/temp_sbi/'
    
                
    #- Take maps and measure cls & WPH. 
    from pathlib import Path
    import os

    nside = 1024
    lmax = 2000
    lmin = 50
    smoothing_scales = [3,6,12,24,48,96,192]
    tomo_bin = [0,1,2,3]
    
    
    M = 256
    N = 256
    J = 7
    j_min = 0
    L = 3
    dn = 0 


    # Need to do: DESY6, NGC, SGC, DESY6+NGC.. not sure how long it will take to do all of thise
 
    # NORMAL

    experiments = ['DESY6','NGC','SGC']
    runs = []
    for letter in ['T']:
        BASE = Path("/global/cfs/cdirs/m5099/DESY6_mocks/runs{0}".format(letter))
        TARGET = "maps_Gower_baryonified_3_0_0_DESY6.h5"
        have = sorted(p for p in BASE.glob("run*/") if (p / TARGET).is_file())
        missing = sorted(set(BASE.glob("run*/")) - set(have))
        
        for rot in [0,1,2,3]:#,3]:
            for experiment in experiments:
                for delta_rot in [0]:
                    for noise_rel in [0]:
                        for path in have:
                            path_maps_gower = str(path)+'/maps_Gower_baryonified_{0}_{1}_{2}_{3}.h5'.format(rot,delta_rot,noise_rel,experiment)
                            if os.path.exists(path_maps_gower):
                                path_measurement = str(path)+'/statistics_baryonified_{0}_{1}_{2}_{3}.npy'.format(rot,delta_rot,noise_rel,experiment)
                                if not os.path.exists(path_measurement):
                                    runs.append([path_maps_gower,rot,delta_rot,path_measurement])





    
    print (len(runs))
    #'''

    '''
    comm = MPI.COMM_WORLD
    size = comm.Get_size()
    rank = comm.Get_rank()

    # Start with run_count = 0, but each process handles tasks based on rank
    run_count = rank #+2500#+ 2000#+ 6000

    print ('todo ',len(runs))
    while run_count < len(runs):
        
        pathx, rotx,delta_rot,path_measurementx = runs[run_count]
        #if True:
        try:


    
            if not os.path.exists(path_measurementx):
                temp_subfolder = path_measurementx.split('/')[-1].split('.npy')[0]
                folder_ = path_measurementx.split('/')[-3]
                run_ = path_measurementx.split('/')[-2]
                temp_dir = temp_folder+temp_subfolder +'_{0}_{1}'.format(folder_,run_)
               
                if not os.path.exists(temp_dir):
                    try:
                        os.mkdir(temp_dir)
                    except:
                        pass
                        

                maps_ = None
                maps_dict = None
                maps_sm_dict = None
                patches = None
                weights = None
                mom_2 = None
                mom_3 = None
                WPH = None
                print ('doing ', path_measurementx)
                start = timeit.default_timer()
                
                maps_ = load_maps_h5(pathx)
                t0 = timeit.default_timer()
                maps_dict,maps_sm_dict,mask  = pre_process_maps(maps_,nside,lmin,lmax,tomo_bin,smoothing_scales,rotx,delta_rot,temp_dir)
                t1 = timeit.default_timer()
                patches,weights = cut_patches(maps_dict,mask, nside_small = 8,threshold = 0.3, temp_dir = temp_dir)
                t2 = timeit.default_timer()
                mom_2,mom_3 = compute_moments(maps_sm_dict,label = 'E')
                t3 = timeit.default_timer()
                WPH = compute_wph('E',M,N,J,L,j_min,dn,patches,patches,weights,weights)
                t4 = timeit.default_timer()

         
                
                np.save(path_measurementx,{'mom_2':mom_2,
                             'mom_3':mom_3,
                             'WPH':WPH,
                             'sims_pars':maps_['sims_parameters']
                            })
      

                end = timeit.default_timer()
                print ('time elapsed: ',end-start, ' ',path_measurementx)
                
        except:
            print ('failed ',pathx)
        finally:
            maps_ = None
            maps_dict = None
            maps_sm_dict = None
            patches = None
            weights = None
            mom_2 = None
            mom_3 = None
            WPH = None
            gc.collect()                
        run_count += size
    comm.Barrier()
   # '''
#module load python; source activate /global/common/software/des/mgatti/py38_clone; srun --nodes=4 --tasks-per-node=64 python  run_measurements_DES_DECADE.py

#module load python; source activate /global/common/software/des/mgatti/py38_clone; srun --nodes=4 --tasks-per-node=6 python  run_measurements_DES_DECADE.py

#module load python; source activate /global/common/software/des/mgatti/py38_clone; srun --nodes=4 --tasks-per-node=12 python  run_measurements_DES_DECADE.py
#salloc --nodes 4 --qos interactive --time 04:00:00 --constraint cpu  --account=m5099