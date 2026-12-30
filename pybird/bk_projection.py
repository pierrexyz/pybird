from pybird.module import *
from pybird.common import co
from pybird.bk_common import legendre_permutation_indices, restore_legendre_symmetries, binning_multipoles, symmetrise_tied_legs, snap_tied_legs
from pybird.io_pb import load_hdf5, save_hdf5
from pybird.utils import _get_path_cache, gauss_legendre_interval
from pybird._binning import bk_binning_spec, box_modes, mode_panel

import hashlib
import os

from sympy.physics.wigner import wigner_3j

try:
    from scipy.special import sph_harm_y as _sph_harm_impl

    def sph_harm(l, m, theta, phi):
        """Spherical harmonic Y_l^m at the polar angle theta and azimuth phi"""
        return _sph_harm_impl(l, m, theta, phi)

except ImportError:
    from scipy.special import sph_harm as _sph_harm_impl_old

    def sph_harm(l, m, theta, phi):
        """Spherical harmonic Y_l^m at the polar angle theta and azimuth phi (SciPy < 1.15 argument order)"""
        return _sph_harm_impl_old(m, l, phi, theta)

def wigner3j(j1, j2, j3, m1, m2, m3, dtype=float): # jax-compatible
    """Wigner 3j symbol, exact (SymPy), cast to dtype"""
    val = wigner_3j(j1, j2, j3, m1, m2, m3)  # exact (symbolic)
    return dtype(val.evalf())

# ===================================================

def _touch(path):
    """mtime = last use (pybird-clear-cache); a read-only cache is used as it is"""
    try: os.utime(path)
    except OSError: pass

class bk_Projection(object):
    """Bispectrum projection of the templates (multipole, ..., triangle) from their internal grids to the output: SH rotation, tripoSH, triangle binning (cached
    grid-to-bin operators), window (cached grid-to-window operator) or interpolation to the effective triangles; also sets the effective triangles (k123_eff, k12_eff)."""
    # Explicit grid families; all templates have shape (multipole, ..., triangle).
    _output_templates = (
        ('B211', 'tree'), ('B211fnl', 'png'),
        ('Bstoch1', 'stoch'), ('Bstoch2', 'stoch'), ('Bstloop', 'stoch'),
        ('B222', 'loop'), ('B321_I', 'loop'), ('B321_II', 'loop'),
        ('B411', 'loop'), ('Bctr1', 'loop'), ('Bctr2', 'loop'),
        ('Bnnlo1', 'nnlo'), ('Bnnlo2', 'nnlo'),
        ('Bloop', 'loop'), # merged one-loop templates (loops, counterterms, NNLO), on the loop grid
    )

    def __init__(self, k123_cen=None, k12_cen=None, 
                 dk=None, keff_def='k1-k2-k3', 
                 with_ap=True, H_fid=None, D_fid=None, 
                 with_bk_survey_mask=False, bk_survey_mask_arr_p=None, bk_survey_mask_mat_kp=None,
                 precompute_low_grid_binning=False, precompute_high_grid_binning=False, precompute_tripoSH=False,
                 co=co, survey_mask=None, binning=None):
        """k123_cen (3, Nt), k12_cen (2, Nt): bin centres; binning: _binning.bk_binning_spec of the triangle bins (default: +- dk/2, continuous shells); survey_mask:
        the window (Legendre: a _bk_window dictionary; bk_survey_mask_arr_p, bk_survey_mask_mat_kp: legacy arrays); ``precompute_*``: build the cached operators now"""
        self.co, self.binning_spec = co, binning
        
        if self.co.with_bk_tripoSH: # tripoSH -----
            if self.co.with_bk_binning or self.co.k12_eff is None: 
                self.set_binning_k12(k12_cen=k12_cen, dk=dk, keff_def=keff_def)
                if self.co.with_bk_binning: co.k12_2d = self.k12_2d
                if self.co.k12_eff is None: co.k12_eff = self.k12_eff
            self.set_tripoSH()
        else:
            if (self.co.with_bk_binning and not with_bk_survey_mask) or self.co.k123_eff is None: # binning, keff -----
                self.set_binning_k123(k123_cen=k123_cen, dk=dk, keff_def=keff_def)
                if self.co.with_bk_binning: co.k123_3d = self.k123_3d
                if self.co.k123_eff is None: co.k123_eff = self.k123_eff
            if self.co.k123_eff is not None and k123_cen is not None and np.shape(k123_cen) == np.shape(self.co.k123_eff): co.k123_eff = snap_tied_legs(self.co.k123_eff, k123_cen) # tied legs: exactly equal (symmetrise_tied_legs)

        self.mat_binning_k123_low, self.mat_binning_k123_high = None, None
        self.mat_binning_k123 = {} # cached grid-to-bin operators, keyed by internal grid length
        if self.co.with_bk_binning and self.co.bk_basis == 'legendre' and not self.co.with_bk_survey_mask:
            if precompute_low_grid_binning: self.set_binning_matrix_k123('low')
            if precompute_high_grid_binning: self.set_binning_matrix_k123('high')
        
        if with_bk_survey_mask:
            if survey_mask is None: # Legacy direct projection construction.
                survey_mask = {'arr_p': bk_survey_mask_arr_p, 'mat_kp': bk_survey_mask_mat_kp}
            if self.co.with_bk_tripoSH:
                self.arr_p, self.mat_kp = survey_mask['arr_p'], survey_mask['mat_kp']
                fake_B = ones((self.mat_kp.shape[1], 1, self.mat_kp.shape[-1]))
                self.optipath_window = einsum_path('alkp,l...p->a...k', self.mat_kp, fake_B, optimize='optimal')[0]
            else: self.set_window_matrix(survey_mask) # Legendre: the window composed with the spline of the internal grid

        if self.co.with_bk_sh: self.set_spherical_harmonics()

        self.mat_tSH, self.tsh_done = {}, set() # cached TripoSH operators, keyed by internal grid length; diagrams they already took to the final output
        if self.co.with_bk_tripoSH and precompute_tripoSH:
            self.set_tripoSH_matrix('high')
            if precompute_low_grid_binning: self.set_tripoSH_matrix('low')

    def set_binning_k123(self, k123_cen=None, dk=None, keff_def='k1-k2-k3'):
        """Quadrature of the triangle bins (precompute_geometry_k123; nodes on one flat axis (Ntot,), contiguous per bin) and the effective sides k123_eff (bin
        averages of k1, k2, k3 with keff_def 'k1-k2-k3', of the min, median, max with 'min-med-max'); Legendre binning: the leg partitions of the cached operators"""
        b = self.binning_spec if self.binning_spec is not None else bk_binning_spec({'binsize': dk}, k123_cen)
        pre = precompute_geometry_k123(np.asarray(k123_cen, dtype=float), None, lo=b['lo'], hi=b['hi'], boxsize=b['boxsize'] if b['scheme'] == 'radial' else None)
        self.nt, self.bin_offsets = pre["nt"], pre["offsets"]
        self.bin_index = np.repeat(np.arange(self.nt), np.diff(self.bin_offsets))
        self.W, self.M, self.binvol = array(pre["W"]), array(pre["M"]), array(pre["binvol"])

        k1_3d, k2_3d, mu_3d = array(pre["k1"]), array(pre["k2"]), array(pre["mu"])
        self.k123_3d_unsorted = stack([k1_3d, k2_3d, get_k3(k1_3d, k2_3d, mu_3d)], axis=0)  # (3, Ntot)

        def get_k(k, i=1): # integrand for keff integral
            if keff_def == 'min-med-max': # this assumes k1 <= k2 <= k3
                if i == 1: return npmin(k, axis=0) # k1
                elif i == 2: return median(k, axis=0) # k2
                elif i == 3: return npmax(k, axis=0) # k3
            elif keff_def == 'k1-k2-k3': return k[i-1] # k1, k2, or k3
        
        self.k123_eff = array([self._binning_k123(lambda k: get_k(k, i=i), k123_input=self.k123_3d_unsorted) for i in [1,2,3]]) # to define k123_eff, we do not use sorted k123_3d
        self.k123_3d = sort(self.k123_3d_unsorted, axis=0)
        if not self.co.with_bk_binning or self.co.with_bk_survey_mask or self.co.with_bk_sh: return
        # The cached operator fuses interpolation, leg restoration, and binning.
        indices = np.asarray(legendre_permutation_indices(
            self.k123_3d_unsorted,
            self.co.bk_multipole,
            self.co.bk_multipole_output,
        ))
        self.binning_sources, self.binning_partition = np.unique(
            indices.T, axis=0, return_inverse=True,
        )
        return

    def _binning_k123(self, fn_k123, k123_input=None):
        """Bin average (..., nt) of fn_k123 (3, Ntot) -> (..., Ntot) over the bin quadrature (default nodes: the sorted k123_3d)"""
        if k123_input is None: k123_input = self.k123_3d
        bk_3d = fn_k123(k123_input) # (nmult, nterm, Ntot)
        return bin_segment_sum(bk_3d * (self.M * self.W), self.bin_offsets, self.bin_index, self.nt) / self.binvol

    def set_binning_matrix_k123(self, grid='low', chunk=256):
        """Load or precompute the linear map from an internal grid ('low': loops, 'high': tree/stochastic) to bins (SciPy spline, shared by both backends)"""
        k123, xyz, p123 = (self.co._k123_low, self.co.xyz_low, self.co.p123_low) if grid == 'low' else (self.co._k123, self.co.xyz, self.co.p123)
        digest = hashlib.sha256(b"bk-%s-grid-to-bin-v6-%s" % (grid.encode(), self.co.bk_loop_spline_method.encode()))
        digest.update(repr(self.co.grid_params_low if grid == 'low' else self.co.grid_params).encode()) # the cube map
        _digest_arrays(digest, k123, *xyz, p123, self.k123_3d, self.M, self.W, self.binvol, self.binning_sources, self.binning_partition)
        cache_path = os.path.join(_get_path_cache(), 'Mbisp_grid_to_bin_%s.h5' % digest.hexdigest()[:16])
        if os.path.isfile(cache_path):
            _touch(cache_path); cached = load_hdf5(cache_path) # mtime = last use (clear_cache)
            return self._store_binning_matrix(grid, [(np.asarray(cached['bins_%d' % i]), array(cached['matrix_%d' % i])) for i in range(len(self.binning_sources))])

        ng, rows, MW, partition = k123.shape[-1], [], np.asarray(self.M * self.W), np.asarray(self.binning_partition).reshape(-1)
        for start in range(0, ng, chunk):
            values = self.co.get_spline_basis(self.k123_3d, grid, start, start + chunk) # (chunk, Ntot)
            rows.append(np.stack([np.add.reduceat(values * (MW * (partition == p)), self.bin_offsets[:-1], axis=-1) / np.asarray(self.binvol) for p in range(len(self.binning_sources))]))
        by_permutation = np.concatenate(rows, axis=1) # (partition, grid, bin)
        bins = [np.flatnonzero(np.any(m != 0., axis=0)) for m in by_permutation] # each partition only feeds the bins holding its nodes
        parts = [(b, array(m[:, b])) for b, m in zip(bins, by_permutation)]
        self._store_binning_matrix(grid, parts)

        temporary_path = '%s.%s.tmp' % (cache_path, os.getpid())
        try:
            save_hdf5(temporary_path, {**{'bins_%d' % i: b for i, (b, _) in enumerate(parts)}, **{'matrix_%d' % i: np.asarray(m) for i, (_, m) in enumerate(parts)}})
            os.replace(temporary_path, cache_path)
        finally:
            if os.path.isfile(temporary_path): os.remove(temporary_path)
        return

    def _store_binning_matrix(self, grid, parts):
        """parts: per leg partition, (bins, matrix (Ngrid, len(bins))); the dense sum over partitions is kept as mat_binning_k123_{grid}"""
        self.mat_binning_k123[parts[0][1].shape[0]] = [(source, bins, m) for source, (bins, m) in zip(self.binning_sources, parts)]
        matrix = np.zeros((parts[0][1].shape[0], self.nt))
        for bins, m in parts: matrix[:, bins] += np.asarray(m)
        setattr(self, 'mat_binning_k123_%s' % grid, array(matrix))

    def set_binning_k12(self, k12_cen=None, dk=None, keff_def='k1-k2'):
        """Gauss-Legendre quadrature of the (k1, k2) bins of width dk (default: from the last two k1 centres), and the effective pairs k12_eff (keff_def 'k1-k2': the
        exact mean of k under k^2 dk per leg; 'min-max': bin averages of the smaller and larger leg)"""
        if dk is None: dk = k12_cen[0][-1] - k12_cen[0][-2]
        if not dk > 0: raise ValueError("TripoSH Bk binning: the bin width inferred from the last two k1 centres is not positive (repeated centres): give 'bk_binsize'.")

        pre = precompute_gauss_geometry_k12(k12_cen, dk, hkq=4) # 90% Delta chi^2 0.012 at dk = 0.02 over the Stage IV ensemble (h_k = 3: 0.31)
        self.W = pre["W"]
        self.M = pre["M"]
        self.binvol = pre["binvol"]

        k1_2d = pre["k1_2d"]
        k2_2d = pre["k2_2d"]

        self.k12_2d_unsorted = stack([k1_2d, k2_2d], axis=0).reshape(2, -1) # (2, Ntot)

        self.nt, self.hkq, self.hkq2 = k1_2d.shape

        def get_k(k, i=1):
            if keff_def == 'min-max':
                if i == 1: return npmin(k, axis=0)
                elif i == 2: return npmax(k, axis=0)
            elif keff_def == 'k1-k2': return k[i-1]

        if keff_def == 'k1-k2':
            # Exact mean of k under k^2 dk in each independent radial bin.
            # Unlike a batched quadrature reduction, this preserves k1 == k2
            # exactly and is independent of which other output bins are kept.
            # Tiny roundoff differences can otherwise swap the labelled legs
            # at an isosceles interpolation boundary.
            self.k12_eff = k12_cen * (k12_cen**2 + dk**2/4.) / (k12_cen**2 + dk**2/12.)
        else:
            self.k12_eff = array([self._binning_k12(lambda k: get_k(k, i=i), k12_input=self.k12_2d_unsorted) for i in [1, 2]])
        self.k12_2d = self.k12_2d_unsorted # labelled nodes: the 2D spline mirrors k1 > k2 through the partner multipoles (sorting folded each diagonal bin onto k1 <= k2, wrong for 022, 202)
        return

    def _binning_k12(self, fn_k12, k12_input=None):
        """Bin average (..., nt) of fn_k12 (2, Ntot) -> (..., Ntot) over the (k1, k2) bin quadrature"""
        if k12_input is None: k12_input = self.k12_2d
        bk_2d = fn_k12(k12_input)  # (..., Ntot)
        bk_2d = bk_2d.reshape(*bk_2d.shape[:-1], self.nt, self.hkq, self.hkq2)
        num = einsum("...ijk,ijk,ijk->...i", bk_2d, self.M, self.W, optimize=True)
        return num / self.binvol

    def binning(self, bird):
        """Bin every active template: SH (spline at the bin nodes), tripoSH (2D spline, unless already taken to the output by the cached operator) or Legendre (cached
        grid-to-bin operator of its internal grid, else the labelled 3D spline at the bin nodes)"""
        diagrams = self.co.bk_diagrams
        for diagram in diagrams: 
            if self.co.with_bk_sh:
                iB = self.co.get_spline_3d_sh(getattr(bird, diagram))
                result = self._binning_k123(lambda k: iB(k, geometry=self.sh_queries['binning']), k123_input=self.k123_3d_unsorted)
                setattr(bird, diagram, result)
            elif self.co.with_bk_tripoSH:
                if diagram in self.tsh_done: continue
                iB = self.co.get_spline_2d(getattr(bird, diagram), partner=self.tSH_partner)
                setattr(bird, diagram, self._binning_k12(iB)[:self.co._Nl_tSH])
            else:
                B = getattr(bird, diagram)
                if B.shape[-1] in self.mat_binning_k123:
                    result = zeros((len(self.binning_sources[0]), *B.shape[1:-1], self.nt))
                    for source, bins, matrix in self.mat_binning_k123[B.shape[-1]]:
                        part = einsum('l...g,gt->l...t', B[array(source)], matrix, optimize=True)
                        if is_jax: result = result.at[..., bins].add(part)
                        else: result[..., bins] += part
                else:
                    iB = self.co.get_spline_3d_legendre(B)
                    result = self._binning_k123(iB, k123_input=self.k123_3d_unsorted)
                setattr(bird, diagram, result)
        return

    def set_spherical_harmonics(self):
        """Precompute internal rotations and frame changes at output/query nodes."""
        from pybird.bk_common import AP_MULTIPOLES
        from pybird.bk_harmonics import legendre_to_sh_matrix, sh_permutation_matrix
        self.sh_monopole_index = self.co.bk_multipole.index(AP_MULTIPOLES[0])
        self.sh_rotations, self.sh_queries = {}, {}
        full = len(self.co.sh_internal_multipole) > 1
        if full:
            self.sh_canonical = array([self.co.bk_multipole.index(m) for m in AP_MULTIPOLES])
            self.sh_rotations = {high: legendre_to_sh_matrix(k) for high, k in
                                 [(True, self.co._k123), (False, self.co._k123_low)]}
        queries = {'output': self.co.k123_eff}
        if self.co.with_bk_binning: queries['binning'] = self.k123_3d_unsorted
        for name, k in queries.items():
            transform = sh_permutation_matrix(k) if full else None
            if full and np.all(np.asarray(transform) == np.eye(4)[:, :, None]): transform = None
            self.sh_queries[name] = (sort(k, axis=0), transform)

    def spherical_harmonics(self, bird):
        """Rotate each active Legendre template on its original internal grid."""
        diagrams = self.co.bk_diagrams
        for name, family in self._output_templates:
            if name not in diagrams: continue
            values = getattr(bird, name)
            k = self.co._k123 if family in ('tree', 'png', 'nnlo') or name in ('Bctr1', 'Bctr2') else self.co.k123_loop
            if family == 'nnlo' and bird.tree_level:
                values = zeros((self.co.Nl_bk, values.shape[1], k.shape[-1]))
            if len(self.co.sh_internal_multipole) == 1:
                values = values[self.sh_monopole_index:self.sh_monopole_index+1]
            else:
                high = values.shape[-1] == self.co._k123.shape[-1]
                values = einsum('abk,b...k->a...k', self.sh_rotations[high], values[self.sh_canonical])
            setattr(bird, name, values)

    def _set_tripoSH(self, k1k2, l1l2L=None): 
        return get_mat_leg_to_tSH(k1k2, l1l2L=l1l2L, nmu=128) # nmu=128: sub-permil precision

    def set_tripoSH(self):
        """TripoSH projection at the pairs (_k12 with binning or a window, else k12_eff): the multipoles to project (with the partners l2l1L of asymmetric ones when the
        2D spline is used), the labelled triangles k123_for_tSH_unsorted of the mu12 nodes and the Legendre-to-tripoSH matrix (get_mat_leg_to_tSH)"""
        if self.co.with_bk_binning or self.co.with_bk_survey_mask: k12 = self.co._k12
        else: k12 = self.co.k12_eff
        # The 2D spline (binning, window) mirrors the pairs k1 <= k2 with B_l1l2L(k2, k1) = B_l2l1L(k1, k2): the partners of the asymmetric multipoles (022 <-> 202) are projected too,
        # and the requested multipoles are the first co._Nl_tSH ones.
        self.tSH_multipole = list(self.co._tripoSH_multipole)
        if self.co.with_bk_binning or self.co.with_bk_survey_mask: self.tSH_multipole += [m for m in ({'l1': m['l2'], 'l2': m['l1'], 'L': m['L']} for m in self.co._tripoSH_multipole) if m not in self.tSH_multipole]
        self.tSH_partner = array([self.tSH_multipole.index({'l1': m['l2'], 'l2': m['l1'], 'L': m['L']}) if {'l1': m['l2'], 'l2': m['l1'], 'L': m['L']} in self.tSH_multipole else i for i, m in enumerate(self.tSH_multipole)])
        self.tSH_k12 = k12 # with tSH_multipole, defines mat_leg_to_tSH and k123_for_tSH_unsorted (cache digest: the backends compute those to round-off only)
        self.Lmax_tSH, _, k123, self.mat_leg_to_tSH = self._set_tripoSH(k12, l1l2L=self.tSH_multipole)
        # Select the inputs of the angular rotation, not the final measured
        # multipoles. Windows can require L=2 even for monopole-only data.
        self.tripoSH_input_multipoles = [m for m in self.co.bk_multipole
                                        if m['l'] <= self.Lmax_tSH]
        self.k12_shape, self.mu_shape = k123.shape[1], k123.shape[2]
        self.k123_for_tSH_unsorted = stack([k123[0].ravel(), k123[1].ravel(), k123[2].ravel()]) # (3, Ntot)

        assert self.mat_leg_to_tSH.shape[0] == len(self.tSH_multipole)      # tripoSH multipole
        assert self.mat_leg_to_tSH.shape[1] == len(self.tripoSH_input_multipoles)

        fake_B = ones((len(self.tripoSH_input_multipoles), 1, self.k12_shape, self.mu_shape))
        if self.Lmax_tSH == 0:
            self.optipath_tripoSH = einsum_path('lpm,p...am->l...a', self.mat_leg_to_tSH, fake_B, optimize='optimal')[0]
        elif self.Lmax_tSH == 2:
            self.optipath_tripoSH = einsum_path('lpam,p...am->l...a', self.mat_leg_to_tSH, fake_B, optimize='optimal')[0]

    def _tripoSH(self, fn_k123):
        """TripoSH multipoles (Nl_tSH, ..., Npairs) of the labelled Legendre callable fn_k123, integrated over mu12"""
        B = fn_k123(self.k123_for_tSH_unsorted)
        template_shape = B.shape[1:-1]
        B = B.reshape(B.shape[0], -1, self.k12_shape, self.mu_shape)
        if self.Lmax_tSH == 0: result = einsum('lpm,p...am->l...a', self.mat_leg_to_tSH, B, optimize=self.optipath_tripoSH) # B000, B110, B220, ...
        elif self.Lmax_tSH == 2: result = einsum('lpam,p...am->l...a', self.mat_leg_to_tSH, B, optimize=self.optipath_tripoSH) # + B202, B022, B112, ...
        return result.reshape(result.shape[0], *template_shape, self.k12_shape)

    def set_tripoSH_matrix(self, grid='high', chunk=128):
        """Load or precompute the linear map (Lout, p, Ngrid, Nout) from a template on an internal grid ('high', 'low') to its final TripoSH output (bins, window
        outputs or k12_eff): 3D spline -> Legendre leg labels -> mu12 projection -> 2D spline of the (k1, k2) square -> bins / window. The 3D spline is SciPy's
        for both backends (bk_Common.get_spline_basis, the same for every Legendre component); the 2D one is the same not-a-knot spline on both, so both backends share the cache."""
        co = self.co
        k123, xyz, p123 = (co._k123_low, co.xyz_low, co.p123_low) if grid == 'low' else (co._k123, co.xyz, co.p123)
        post_geometry = ((self.k12_2d, self.M, self.W, self.binvol) if co.with_bk_binning and not co.with_bk_survey_mask else (self.arr_p, self.mat_kp) if co.with_bk_survey_mask else (co.k12_eff,))
        digest = hashlib.sha256(b"bk-%s-grid-to-tSH-v5-%s" % (grid.encode(), co.bk_loop_spline_method.encode()))
        digest.update(repr((co._tripoSH_multipole, self.tSH_multipole, co.bk_multipole, self.tripoSH_input_multipoles, co.grid_params_low if grid == 'low' else co.grid_params)).encode())
        _digest_arrays(digest, k123, *xyz, p123, self.tSH_k12, self.tSH_partner, *post_geometry)
        cache_path = os.path.join(_get_path_cache(), 'Mbisp_grid_to_tSH_%s.h5' % digest.hexdigest()[:16])
        required = binning_multipoles(self.tripoSH_input_multipoles)
        source = [i for i, m in enumerate(co.bk_multipole) if m in required]
        if os.path.isfile(cache_path):
            _touch(cache_path); self.mat_tSH[k123.shape[-1]] = (array(source), array(load_hdf5(cache_path)['matrix'])); return # mtime = last use (clear_cache)

        ### fixed factors: spline queries (sorted legs), leg labels, mu12 projection
        Q, P = np.asarray(self.k123_for_tSH_unsorted), len(source)
        modes = [co.bk_multipole[i] for i in source]
        labels = np.asarray(restore_legendre_symmetries(lambda k: array(np.broadcast_to(np.eye(P)[:, :, None], (P, P, k.shape[-1]))), modes, self.tripoSH_input_multipoles)(array(Q))).reshape(-1, P, self.k12_shape, self.mu_shape) # (m, p, pair, mu)
        mat = np.asarray(self.mat_leg_to_tSH); mat = mat if self.Lmax_tSH == 2 else np.broadcast_to(mat[:, :, None], (*mat.shape[:2], self.k12_shape, mat.shape[-1])) # (l, m, pair, mu)
        proj = np.einsum('lmau,mpau->lpau', mat, labels) # (l, p, pair, mu)

        ### the 2D spline and the binning / window / output, through the methods of the pipeline (extra template axes)
        def post(T):
            if not (co.with_bk_binning or co.with_bk_survey_mask): return T[:co._Nl_tSH]
            iB = co.get_spline_2d(array(T), partner=self.tSH_partner)
            if co.with_bk_survey_mask: return self._window(lambda k12: iB(k12)[:co._Nl_tSH])
            return self._binning_k12(iB)[:co._Nl_tSH]

        ng, rows = k123.shape[-1], []
        for start in range(0, ng, chunk):
            S = co.get_spline_basis(Q, grid, start, start + chunk) # (c, nq)
            rows.append(np.asarray(post(np.einsum('lpau,cau->lpca', proj, S.reshape(-1, self.k12_shape, self.mu_shape))))) # (Lout, p, c, Nout)
        matrix = np.concatenate(rows, axis=2)
        self.mat_tSH[ng] = (array(source), array(matrix))
        temporary_path = '%s.%s.tmp' % (cache_path, os.getpid())
        try:
            save_hdf5(temporary_path, {'matrix': matrix}); os.replace(temporary_path, cache_path)
        finally:
            if os.path.isfile(temporary_path): os.remove(temporary_path)

    def tripoSH(self, bird):
        """TripoSH projection of every active template: the cached operator mat_tSH of its internal grid (straight to the final output, recorded in tsh_done), else the
        labelled 3D spline (or the exact analytic tree with with_exact_tree_tripoSH) projected at the pairs"""
        diagrams = self.co.bk_diagrams
        self.tsh_done = set()
        for diagram in diagrams: 
            B = getattr(bird, diagram)
            if B.shape[-1] in self.mat_tSH and not (diagram == 'B211' and self.co.with_exact_tree_tripoSH): # cached operator: straight to the final output
                source, M = self.mat_tSH[B.shape[-1]]
                setattr(bird, diagram, einsum('lpgt,p...g->l...t', M, B[source], optimize=True)); self.tsh_done.add(diagram); continue
            if diagram == 'B211': 
                if self.co.with_exact_tree_tripoSH:
                    iB = restore_legendre_symmetries(
                        bird.get_B211_analytic,
                        self.co.bk_multipole,
                        self.tripoSH_input_multipoles,
                    )
                else:
                    iB = self.co.get_spline_3d_legendre(
                        getattr(bird, diagram), method='cubic',
                        output_multipoles=self.tripoSH_input_multipoles,
                    )
            else:
                iB = self.co.get_spline_3d_legendre(
                    getattr(bird, diagram),
                    output_multipoles=self.tripoSH_input_multipoles,
                )
            setattr(bird, diagram, self._tripoSH(iB))
        return

    def _window(self, fn_k123, geometry=None):
        values = fn_k123(self.arr_p) if geometry is None else fn_k123(self.arr_p, geometry=geometry)
        return einsum('alkp,l...p->a...k', self.mat_kp, values, optimize=self.optipath_window)

    def window(self, bird):
        """Window of every active template: Legendre, one product with the composed operator mat_window (templates on the tree-level grid); tripoSH, mat_kp applied to the
        2D spline at the labelled window pairs arr_p (unless already done by the cached operator)"""
        diagrams = self.co.bk_diagrams
        for diagram in diagrams: 
            if not self.co.with_bk_tripoSH: # Legendre: one matrix product with the composed operator, on the tree-level grid where every template lives
                values = getattr(bird, diagram)
                if values.shape[-1] != self.window_shape[-1]: raise ValueError(f'{diagram} is not on the internal grid of the Bk window operator.')
                No, Nc, Nk, Ng = self.window_shape
                out = matmul(self.mat_window, moveaxis(values, -1, 1).reshape(Nc * Ng, -1)) # (No Nk, terms): (c, g) contracted at once, no copy of W
                setattr(bird, diagram, moveaxis(out.reshape(No, Nk, *values.shape[1:-1]), 1, -1)); continue
            if diagram in self.tsh_done: continue
            iB = (lambda f: lambda k12: f(k12)[:self.co._Nl_tSH])(self.co.get_spline_2d(getattr(bird, diagram), partner=self.tSH_partner)) # labelled window pairs
            setattr(bird, diagram, self._window(iB))
        return

    def set_window_matrix(self, window, chunk=None, chunk_bytes=2**30):
        """Load or precompute the Legendre window operator W (No, Nl_bk, Nk, Ngrid) = mat_kp o (labelled cubic spline of the tree-level grid at arr_p), on the input
        columns kept (all sides <= pmax): W[o, c, k, g] = sum_{i, p} mat_kp[o, i, k, p] [label of input i at p = internal component c] U[g, p]. Built with the sparse
        spline adjoint (bk_Common.get_spline_adjoint), reading the matrix by row chunks (it can exceed memory); cached on disk (Mbisp_grid_to_window_<digest>.h5).
        Stored as the contiguous matrix mat_window (No Nk, Nl_bk Ngrid), so that window() is one matrix product (an einsum on the 4D layout copies W at every call)."""
        from pybird._bk_window import read_window, window_digest, stored_shape
        co = self.co
        columns, inputs = np.asarray(window['columns']), list(window['inputs'])
        q = np.asarray(window['arr_p'])[:, columns]
        labels = np.asarray(legendre_permutation_indices(q, co.bk_multipole, [window['input_multipoles'][i] for i in inputs])) # (inputs, Nq): internal component of each labelled input
        digest = hashlib.sha256(b"bk-grid-to-window-v2-%s" % co.bk_loop_spline_method.encode()) # v2: stored as (No Nk, Nl_bk Ngrid)
        digest.update(repr((co.grid_params, co.bk_multipole, window['input_multipoles'], inputs, window['output_multipoles'])).encode())
        _digest_arrays(digest, co._k123, *co.xyz, co.p123, q, columns, window['rows'], window['outputs'])
        window_digest(digest, window)
        cache_path = os.path.join(_get_path_cache(), 'Mbisp_grid_to_window_%s.h5' % digest.hexdigest()[:16])
        self.window_shape = (len(window['outputs']), len(co.bk_multipole), len(window['rows']), co._k123.shape[-1])
        if os.path.isfile(cache_path):
            _touch(cache_path); self.mat_window = array(load_hdf5(cache_path)['matrix']); return # mtime = last use (clear_cache)

        adjoint = co.get_spline_adjoint(q, 'high')
        if chunk is None: No_s, Ni_s, _, Np_s = stored_shape(window); chunk = max(1, int(chunk_bytes // (8 * No_s * Ni_s * Np_s))) # a fixed 256 rows took ~45 GB for the PT window to 0.30
        W = np.zeros(self.window_shape)
        for pos, M in read_window(window, columns, chunk): # M (No, Ni, n, Nq)
            M = M[:, inputs]
            for c in range(W.shape[1]):
                A = np.einsum('oikq,iq->okq', M, labels == c)
                if A.any(): W[:, c, pos] = adjoint(A.reshape(-1, q.shape[1])).reshape(*A.shape[:2], -1)
        No, Nc, Nk, Ng = W.shape
        W = np.ascontiguousarray(W.transpose(0, 2, 1, 3).reshape(No * Nk, Nc * Ng)); self.mat_window = array(W)
        temporary_path = '%s.%s.tmp' % (cache_path, os.getpid())
        try:
            save_hdf5(temporary_path, {'matrix': W}); os.replace(temporary_path, cache_path)
        finally:
            if os.path.isfile(temporary_path): os.remove(temporary_path)

    def set_output(self, tree_level=False, with_fnl=False, with_nnlo=False):
        """output_plan: the templates output() interpolates from an internal grid to k123_eff (internal), or only symmetrises and selects to the requested components (with
        mixing: AP, smearing or aniso IR damping); the others are already at the output triangles"""
        self.output_plan = []
        self.output_multipoles = array([self.co.bk_multipole.index(m) for m in self.co.bk_multipole_output])
        for name, family in self._output_templates:
            if (name not in self.co.bk_diagrams or family == 'png' and not with_fnl or family == 'loop' and tree_level
                    or family == 'nnlo' and (not with_nnlo or tree_level and not self.co.with_bk_ap)):
                continue
            internal = (family in ('loop', 'nnlo') or self.co.with_bk_ap and
                        (family == 'stoch' or self.co.linear_ap_tree))
            select = self.co.with_bk_mixing and not internal
            if internal or select:
                self.output_plan.append((name, internal))

    def output(self, bird):
        """Final output without binning, window or tripoSH: templates on an internal grid splined to k123_eff (SH: in the labelled frame), the others (computed at k123_eff)
        reduced to the requested components; quadrupoles averaged over tied legs"""
        if self.co.with_bk_tripoSH or self.co.with_bk_binning or self.co.with_bk_survey_mask: return # no additional output interpolation is needed.
        if getattr(self.co, 'with_bk_sh', False):
            for name in self.co.bk_diagrams:
                iB = self.co.get_spline_3d_sh(getattr(bird, name))
                setattr(bird, name, iB(self.co.k123_eff, geometry=self.sh_queries['output']))
            return
        spline = (lambda v: self.co.get_spline_3d_legendre(v, symmetrise=True)) if self.co.with_bk_mixing else self.co.get_spline_3d
        for name, internal in self.output_plan:
            values = getattr(bird, name)
            if internal:
                values = spline(values)(self.co.k123_eff)
                if not self.co.with_bk_mixing: values = symmetrise_tied_legs(values, self.co.k123_eff, self.co.bk_multipole) # (mixing: in the labelled spline)
            else: values = symmetrise_tied_legs(values, self.co.k123_eff, self.co.bk_multipole)[self.output_multipoles] # computed at the (ascending) output triangles
            setattr(bird, name, values)


# ==== tripoSH helpers =====
def get_k3(k1, k2, mu):
    """k3 = norm(k1 + k2) = sqrt(k1^2 + k2^2 + 2 k1 k2 mu), mu the cosine between k1 and k2"""
    arg = 2.*k1*k2*mu + k1**2 + k2**2
    return sqrt(maximum(arg, 0.0))


def get_mat_leg_to_tSH(k1k2, l1l2L=None, nmu=12, eps=1e-11, mu_cut=1.): 
    """Projection of the labelled Legendre components on the tripoSH multipoles l1l2L (default: the six with L <= 2) at the pairs k1k2 (2, Npairs), integrated over
    mu12 in [-mu_cut, mu_cut] with nmu Gauss-Legendre nodes: (Lmax, mu, k123 (3, Npairs, nmu), matrix); matrix (N, 1, nmu) on B0 for Lmax = 0, else (N, 4, Npairs, nmu)
    on (B0, Q1, Q2, Q3) through legendre_to_sh_matrix"""

    # B000, B110, B220, B202, B022, B112
    if l1l2L is None: l1l2L = [{'l1': 0, 'l2': 0, 'L': 0}, {'l1': 0, 'l2': 2, 'L': 2}, {'l1': 1, 'l2': 1, 'L': 0}, 
                               {'l1': 1, 'l2': 1, 'L': 2}, {'l1': 2, 'l2': 2, 'L': 0}, {'l1': 2, 'l2': 2, 'L': 2}] 
    
    # --- rotation from harmonic to tripoSH multipoles ---
    
    # harmonic-weighted mu-integral with Gauss-Legendre
    mu, w = gauss_legendre_interval(nmu, a=-mu_cut, b=mu_cut)  # shape (nmu,)
    theta = arccos(mu)
    
    # multipole to multipole 
    list_l1l2L = [(d['l1'], d['l2'], d['L']) for d in l1l2L] # shape (N,)
    N = len(list_l1l2L)
    requested_L = sorted({L for _, _, L in list_l1l2L})
    Lmax = max(requested_L)
    list_L = [0] if Lmax == 0 else [0, 2]
    list_LM = [(L, M) for L in list_L for M in range(L + 1)]
    NLM = len(list_LM)
    LM_to_idx = {LM: i for i, LM in enumerate(list_LM)} # Map (L,M) -> LM index

    mat_l1l2_LM_mu = zeros(shape=(N, NLM, nmu))
    for i, (l1, l2, L) in enumerate(list_l1l2L):
        fac_l1l2L = 0.5 * wigner3j(l1, l2, L, 0, 0, 0) * (2*l1+1) * sqrt(4*pi*(2*l2+1))
        for M in range(0, minimum(l2, L)+1):
            j = LM_to_idx[(L, M)]
            fac_l1l2LM = fac_l1l2L * wigner3j(l1, l2, L, 0, -M, M)
            if M > 0: fac_l1l2LM *= 2.
            Y = real(conjugate(sph_harm(l2, -M, theta, 0.)))  # shape (nmu,) 
            m_ij = fac_l1l2LM * w * Y
            if is_jax: mat_l1l2_LM_mu = mat_l1l2_LM_mu.at[i,j].set(m_ij) 
            else: mat_l1l2_LM_mu[i, j] = m_ij  # (nmu,)
    
    k1, k2 = k1k2 # k1: shape (nk,)| k2: shape (nk,)
    mu_2d = mu[None, :]                 # (1, nmu)  | here mu = \hat x_1 \cdot \hat x_2 = \cos \theta_{12}, evaluated on the nmu GL-nodes for the integral
    k1_2d = k1[:, None]                 # (npairs, 1)
    k2_2d = k2[:, None]                 # (npairs, 1)
    k3_2d = get_k3(k1_2d, k2_2d, mu_2d)  # (npairs, nmu)

    k123 = stack([broadcast_to(k1_2d, k3_2d.shape),
                 broadcast_to(k2_2d, k3_2d.shape),
                 k3_2d], axis=0)                 # (3, npairs, nmu)
    
    if Lmax == 0: return Lmax, mu, k123, mat_l1l2_LM_mu # matrix independent of (k1, k2, k3), shape: (1, 1, nmu)
    
    # Same real tilde-B rotation as the standalone SH projector; keep the
    # contraction fused with the angular weights for TripoSH efficiency.
    from pybird.bk_harmonics import legendre_to_sh_matrix
    mat_leg_to_harm = legendre_to_sh_matrix(k123, eps=eps)
    mat_leg_to_tSH = einsum('ijm,jkam->ikam', mat_l1l2_LM_mu, mat_leg_to_harm)
    return Lmax, mu, k123, mat_leg_to_tSH


def _digest_arrays(digest, *arrays):
    """Feed arrays to a cache digest (inputs identical on both backends, which share the caches)"""
    for values in arrays:
        values = np.ascontiguousarray(np.asarray(values))
        digest.update(str(values.shape).encode() + values.dtype.str.encode() + values.tobytes())

# ==== binning helper for k123 ========

def _closure_split_nodes(lo, hi, nk, xm, wm, modes=None):
    """
    Nodes (k1, k2, mu) and weights (dk1 dk2 dmu) of one bin, with Gauss-Legendre panels split at the kinks of the integrand: the closure bounds of k3 (abs(k1 - k2), k1 + k2) meeting a k3 edge, and the isosceles planes k2 = k3, k1 = k3 (functions of the sorted legs), each used only if it crosses the bin.
    Bins are [lo_i, hi_i] on a common grid (overlapping bins coincide). If the k1 and k2 bins coincide, the plane k1 = k2 is handled by integrating over k1 <= k2 and mirroring the nodes, which keeps the rule symmetric under k1 <-> k2.
    modes = (q, c, eps), the distinct norms of the box modes and their multiplicities: legs 1, 2 run over them (lo <= q < hi), each panel by the nk-point Gauss rule of its
    discrete measure (_binning.discrete_gauss), with weights c / q^2 (the caller's k1^2 k2^2 restores c); leg 3 keeps the continuous mu range of the closure. The k2 panels
    are then split at k1 instead of mirrored (a discrete diagonal would be counted twice).
    """
    (a1, a2, a3), (b1, b2, b3) = lo, hi
    tol = 1e-6 * np.min(hi - lo) # float32-safe: edges from float32-rounded centres differ by ~1e-8 of a bin, and 1e-12 then read adjacent bins as overlapping (mirror, kink lines: bins off by up to 23%)
    inside = lambda x, a, b: [xi for xi in x if a + tol < xi < b - tol]
    overlap = lambda a, b, c, d: bool(a < d - tol and c < b - tol) # [a, b] and [c, d] overlap
    o12, o23, o13 = overlap(a1, b1, a2, b2), overlap(a2, b2, a3, b3), overlap(a1, b1, a3, b3)
    mirror = o12 and modes is None
    rule = lambda a, b: gauss_legendre_interval(nk, a, b) if modes is None else (lambda q, c: (q, c / q**2))(*mode_panel(modes, a, b, nk))
    # kink lines k2 = s k1 + e in the (k1, k2) plane: closure bounds; k2 = k3 at a k3 edge or at k3 = |k1-k2|; k1 = k3 at k3 = |k1-k2|; k2 = k1 (box modes)
    lines = [(s, e) for e in (a3, b3) for s in (-1., 1.)] + [(1., -a3), (1., -b3)] + o23 * [(0., a3), (0., b3), (.5, 0.)] + o13 * [(2., 0.)] + (o12 and not mirror) * [(1., 0.)]
    edges = lines + [(0., a2), (0., b2)] + mirror * [(1., 0.)]
    vertex = lambda s, e, t, f: ((f - e) / (s - t), s * (f - e) / (s - t) + e)
    cand1 = [x for n, (s, e) in enumerate(edges) for (t, f) in edges[:n] if s != t for x, y in [vertex(s, e, t, f)] if a2 - tol <= y <= b2 + tol and (not mirror or y >= x - tol)] # k1 kinks of the k2 integral
    br1 = np.unique([a1, b1] + inside(cand1 + o13 * [a3, b3], a1, b1)) # and k1 = k3 at a k3 edge
    K1, K2, MU, W = [], [], [], []
    for lo1, hi1 in zip(br1[:-1], br1[1:]):
        for k1, w1 in zip(*rule(lo1, hi1)):
            lo = k1 if mirror else a2
            br2 = np.unique([lo, b2] + inside([s * k1 + e for s, e in lines], lo, b2))
            for lo2, hi2 in zip(br2[:-1], br2[1:]):
                for k2, w2 in zip(*rule(lo2, hi2)):
                    lo3, hi3 = max(abs(k1 - k2), a3), min(k1 + k2, b3)
                    if hi3 <= lo3: continue # (k1, k2) closes no triangle in the bin
                    mlo, mhi = max((lo3**2 - k1**2 - k2**2) / (2.*k1*k2), -1.), min((hi3**2 - k1**2 - k2**2) / (2.*k1*k2), 1.)
                    brm = np.unique([mlo, mhi] + inside(o23 * [-k1 / (2.*k2)] + o13 * [-k2 / (2.*k1)], mlo, mhi)) # k3 = k2, k3 = k1
                    for lom, him in zip(brm[:-1], brm[1:]):
                        mu, w = 0.5*(him - lom) * xm + 0.5*(him + lom), w1 * w2 * 0.5*(him - lom) * wm
                        for q1, q2 in ((k1, k2), (k2, k1))[:1 + mirror]: K1.append(np.full_like(mu, q1)); K2.append(np.full_like(mu, q2)); MU.append(mu); W.append(w)
    return [np.concatenate(v) if v else np.zeros(0) for v in (K1, K2, MU, W)]

def precompute_geometry_k123(k123, dk, nk=3, nmu=3, lo=None, hi=None, boxsize=None):
    """
    Closure-split quadrature of triangle bins: Gauss-Legendre panels split at the triangle-closure and isosceles planes (nk x nk x nmu product rule on bins they do not cross).
    Bins are k123 (3, nt) +- dk/2, or given by their edges lo, hi (3, nt). Flat node axis: k1, k2, mu, W (dk1 dk2 dmu weights), M = k1^2 k2^2 (Ntot,); offsets (nt+1,) delimit the bins; binvol (nt,).
    boxsize: legs 1, 2 on the discrete modes of that periodic box ('radial' binning, _closure_split_nodes).
    """
    if lo is None: lo, hi = np.maximum(k123 - dk/2., 0.), k123 + dk/2.
    nt = lo.shape[-1]
    xm, wm = np.polynomial.legendre.leggauss(nmu)
    modes = None if boxsize is None else (*box_modes(boxsize, float(np.max(hi[:2])), with_mu=False)[::2], 1e-8 * 2. * np.pi / boxsize)
    parts = [_closure_split_nodes(lo[:, t], hi[:, t], nk, xm, wm, modes=modes) for t in range(nt)]
    counts = np.array([p[3].size for p in parts])
    if np.any(counts == 0): raise ValueError("bins %s close no triangle" % np.where(counts == 0)[0])
    k1, k2, mu, W = (np.concatenate([p[i] for p in parts]) for i in range(4))
    M, offsets = k1**2 * k2**2, np.concatenate([[0], np.cumsum(counts)])
    return {"nt": nt, "offsets": offsets, "k1": k1, "k2": k2, "mu": mu, "W": W, "M": M, "binvol": np.add.reduceat(M * W, offsets[:-1])}

def bin_segment_sum(x, offsets, index, nt):
    """Sum the last (flat node) axis of x over the contiguous per-bin segments."""
    if is_jax: return moveaxis(jax.ops.segment_sum(moveaxis(x, -1, 0), index, num_segments=nt, indices_are_sorted=True), 0, -1)
    return np.add.reduceat(x, offsets[:-1], axis=-1)

# === binning helper for k12 ===============

def precompute_gauss_geometry_k12(k12, dk, hkq):
    """
    Gauss-Legendre geometry of (k1, k2) bins: k1_2d, k2_2d, W (dk1 dk2 weights), M = k1^2 k2^2 (nt, hkq, 2 hkq), binvol (nt,).
    The integrand has a kink on k1 = k2: diagonal bins use the triangle k1 <= k2 (k2 nodes on [k1, kmax]) and its mirror (k2, k1) (labelled multipoles such as 022 are not symmetric);
    off-diagonal bins use a tensor rule, repeated with zero weights in the second half (same shape).
    """
    k1_2d, k2_2d, W = [], [], []
    for c1, c2 in np.asarray(k12, dtype=float).T:
        k1, w1 = gauss_legendre_interval(hkq, c1 - dk/2., c1 + dk/2.); K1 = np.broadcast_to(k1[:, None], (hkq, hkq))
        if abs(c1 - c2) < 1e-9 * dk:
            k2, w2 = (np.array(x) for x in zip(*[gauss_legendre_interval(hkq, k, c2 + dk/2.) for k in k1])); w = w1[:, None] * w2
            k1_2d.append(np.c_[K1, k2]); k2_2d.append(np.c_[k2, K1]); W.append(np.c_[w, w])
        else:
            k2, w2 = gauss_legendre_interval(hkq, c2 - dk/2., c2 + dk/2.); K2, w = np.broadcast_to(k2, (hkq, hkq)), w1[:, None] * w2
            k1_2d.append(np.c_[K1, K1]); k2_2d.append(np.c_[K2, K2]); W.append(np.c_[w, 0.*w])
    k1_2d, k2_2d, W = np.array(k1_2d), np.array(k2_2d), np.array(W)
    M = k1_2d**2 * k2_2d**2
    return {"nt": k1_2d.shape[0], "hkq": hkq, "k1_2d": array(k1_2d), "k2_2d": array(k2_2d), "W": array(W), "M": array(M), "binvol": array(np.sum(M * W, axis=(1, 2)))}
