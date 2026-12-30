"""Bispectrum AP (bk_ap.py): exact tree remapping, the linear response of the other templates, the separable dilation, grid handling and the JAX path."""
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss

from pybird.bk_ap import bk_AP, response_matrices, interpolate_with_gradient
from pybird.bk_common import bk_Common, AP_MULTIPOLES
from pybird.bk_treelevel import _ap_triangle_coordinates, bk_TreeLevel
from pybird.correlator import Correlator
from pybird.fnl import Fnl

K = np.array([[.04, .06, .09], [.07, .08, .11], [.09, .12, .14]])


def test_retained_angular_response_against_direct_remapping():
    # This field has only L=0,2. Its leg moments are analytic and include m!=0.
    def moments(k):
        scale=np.sum(k,axis=0)**1.3
        vectors=[]
        for i in range(3):
            cosine=1 if i==0 else (k[3-i]**2-k[0]**2-k[i]**2)/(2*k[0]*k[i])
            vectors.append(scale*(3*cosine**2-1)/2)
        return np.array([2*scale,*vectors])
    def angular(k,mu):
        return np.sum(k,axis=0)**1.3*(2+(3*mu[0]**2-1)/2)
    h=1.e-5
    derivatives=[]
    for i in range(3):
        plus=K.copy();minus=K.copy();plus[i]*=np.exp(h);minus[i]*=np.exp(-h)
        derivatives.append((moments(plus)-moments(minus))/(2*h))
    C,D=response_matrices(K)
    result=np.einsum('abk,bk->ak',C,moments(K))+np.einsum('aibk,ibk->ak',D,derivatives)
    mu,w=leggauss(20);phi=np.arange(48)*2*np.pi/48
    args=np.broadcast_arrays(mu[None,:,None],phi[None,None,:],*[x[:,None,None] for x in K])
    def project(eta):
        k,nu,mu_true=_ap_triangle_coordinates(*args,np.exp(-eta/3),np.exp(eta))
        factors=np.array([np.ones_like(nu[0])]+[5*(3*x*x-1)/2 for x in nu])
        return np.sum(factors*angular(np.array(k),mu_true)*w[:,None]/96,axis=(-2,-1))
    reference=(project(h)-project(-h))/(2*h)
    np.testing.assert_allclose(result,reference,rtol=2e-7,atol=1e-9)


def test_spline_derivative_preserves_leg_labels():
    co=bk_Common(with_bk=True,k123_cen=K,with_bk_ap=True)
    g=co._k123_low
    values=np.array([np.sum(g*g,axis=0)]+[g[i]**2 for i in range(3)])[:,None,:]
    query=K[[2,0,1]]
    value,grad=interpolate_with_gradient(co,values,query)
    h=1.e-5
    fn=co.get_spline_3d_legendre(values,output_multipoles=AP_MULTIPOLES)
    for i in range(3):
        plus=query.copy();minus=query.copy();plus[i]*=np.exp(h);minus[i]*=np.exp(-h)
        np.testing.assert_allclose(grad[i],(fn(plus)-fn(minus))/(2*h),rtol=2e-6,atol=1e-9)
    np.testing.assert_allclose(value,fn(query))


@pytest.mark.slow
@pytest.mark.parametrize('method',['linear','tree:integral loop:linear'])
@pytest.mark.parametrize('binning',[False,True])
def test_tree_ap_methods_keep_requested_output_shape(method,binning,linear_cosmology,make_bias):
    c=Correlator(dict(output='bBk',z=.57,k123=K,bk_binsize=.01,
        bk_multipole=[AP_MULTIPOLES[3],AP_MULTIPOLES[0]],
        with_bk_ap=True,with_bk_ap_method=method,
        H_fid=float(linear_cosmology['H'])*.99,D_fid=float(linear_cosmology['DA'])/1.01,
        with_bk_tree_level=True,with_bk_binning=binning,with_bk_resum=False,with_exact_time=False))
    c.compute(linear_cosmology)
    assert c.co.Nl_bk==4
    assert c.bird.B211.shape==(2,14,3)
    assert c.bird.Bstoch2.shape==(2,32,3)
    assert np.isfinite(c.get(make_bias(c))).all()


def test_isotropic_dilation_and_constant_stochastic_template():
    co=bk_Common(with_bk=True,k123_cen=K,with_bk_ap=True)
    ap=bk_AP(co,1.,1.)
    g=co._k123 # the loop grid is nudged off its cube nodes (zero-area triangles), where the separable dilation keeps the node values
    values=np.zeros((4,2,g.shape[1]));values[0,0]=1.;values[0,1]=np.prod(g,axis=0)
    transformed=ap.transform(values,1.03,1.03)
    fn=co.get_spline_3d_legendre(values,output_multipoles=AP_MULTIPOLES)
    np.testing.assert_allclose(transformed,fn(g/1.03)/1.03**6,rtol=1e-10,atol=1e-12)
    # Constant monopole has only the exact volume response, with no quadrupole.
    warped=ap.transform(values[:,:1],.98,1.02)
    np.testing.assert_allclose(warped[0],(.98**2*1.02)**-2,atol=1e-11)
    np.testing.assert_allclose(warped[1:],0,atol=1e-11)


@pytest.mark.parametrize('tripoSH',[False,True])
def test_separable_dilation_matches_3d_spline(tripoSH):
    # The dilation k -> k/q moves x along x only and z per (x, y) fibre, keeping y: the axis-by-axis spline is the 3D spline, with the same response.
    co=bk_Common(with_bk=True,with_bk_ap=True,with_bk_tripoSH=tripoSH)
    ap=bk_AP(co,1.,1.);k=co._k123;S=np.sum(k,axis=0)
    Q=lambda a:a**2*np.exp(-S/.2)/S+a*np.sin(20*a)*np.cos(10*S)
    values=np.stack([np.exp(-S/.3)*np.cos(30*np.prod(k,axis=0)**(1/3))/S,Q(k[0]),Q(k[1]),Q(k[2])])[:,None]*np.array([1.,.5])[None,:,None]
    np.testing.assert_allclose(ap.transform(values,1.,1.),values,rtol=0,atol=1e-12*np.abs(values).max()) # q = 1, eta = 0: the node values
    dilation=ap.dilation;new=ap.transform(values,.98,1.03)
    ap.dilation={};old=ap.transform(values,.98,1.03);ap.dilation=dilation
    np.testing.assert_allclose(new[0],old[0],rtol=0,atol=1e-12*np.abs(old[0]).max()) # the monopole response has no leg derivative at ties
    np.testing.assert_allclose(new,old,rtol=0,atol=1e-3*np.abs(old).max()) # quadrupoles: leg labels of 1-ulp ties at the face k1 = k2 (rank labelling vs grid order)


def test_ap_default_and_matrix_resolution():
    c=Correlator(dict(output='bBk',z=.57,k123=K,with_bk_ap=True,H_fid=1.,D_fid=1.),load_engines=False)
    assert c.c['with_bk_ap_method']=='tree:integral loop:linear'
    assert c.co.bk_multipole==AP_MULTIPOLES
    assert c.co.bk_multipole_output==AP_MULTIPOLES[:1]
    assert len(c.c['bk_loop_matrix_path'])==4


def test_output_uses_grid_ownership_not_triangle_count():
    from pybird.bk_projection import bk_Projection
    projection = bk_Projection.__new__(bk_Projection)
    calls = []

    def spline(values):
        calls.append(values)
        return lambda k: values + 1.

    projection.co = SimpleNamespace(
        with_bk_ap=False, with_bk_mixing=False, with_bk_tripoSH=False, with_bk_binning=False,
        with_bk_survey_mask=False, k123_eff=K,
        bk_multipole=AP_MULTIPOLES[:1], bk_multipole_output=AP_MULTIPOLES[:1],
        get_spline_3d=spline)
    # Every array has the output triangle count, but only loops are internal.
    fields = ['B211', 'Bstoch1', 'Bstoch2', 'B222', 'B321_I', 'B321_II',
              'B411', 'Bctr1', 'Bctr2']
    projection.co.bk_diagrams = fields
    bird = SimpleNamespace(**{name: np.zeros((1, 2, K.shape[1])) for name in fields})
    projection.set_output()
    projection.output(bird)
    assert len(calls) == 6
    np.testing.assert_array_equal(bird.B211, 0.)
    np.testing.assert_array_equal(bird.Bstoch1, 0.)
    np.testing.assert_array_equal(bird.B222, 1.)
    projection.co.with_bk_tripoSH = True
    projection.output(bird)
    assert len(calls) == 6  # TripoSH was evaluated directly at k12_eff.


@pytest.mark.parametrize('linear_tree', [False, True])
@pytest.mark.parametrize('projected', [False, True])
def test_ap_keeps_internal_grids_until_output_projection(linear_tree, projected):
    from pybird.bk_projection import bk_Projection

    co = bk_Common(with_bk=True, k123_cen=K, with_bk_ap=True)
    co.linear_ap_tree = linear_tree
    co.set_bk_diagrams(with_fnl=True, with_bk_nnlo=True)  # as the stub bird below
    co.with_bk_binning = projected
    co.k123_eff = K
    ap = bk_AP(co, 1., 1.)
    ap.transform = lambda values, *args: values + 1.
    fields = ['Bstoch1', 'Bstoch2', 'B222', 'B321_I', 'B321_II',
              'B411', 'Bctr1', 'Bctr2', 'Bnnlo1', 'Bnnlo2']
    bird = SimpleNamespace(DA=1., H=1., tree_level=False, with_bk_nnlo=True, with_fnl=True)
    for name in fields:
        setattr(bird, name, np.zeros((4, 2, co._k123_low.shape[1])))
    tree_n = co._k123.shape[1] if linear_tree else K.shape[1]
    bird.B211 = np.zeros((4, 2, tree_n))
    bird.B211fnl = np.zeros((4, 2, 2, tree_n))
    ap.apply(bird)
    assert bird.B222.shape[-1] == co._k123_low.shape[1]
    assert bird.B211.shape[-1] == tree_n
    np.testing.assert_array_equal(bird.B211, 1. if linear_tree else 0.)

    projection = bk_Projection.__new__(bk_Projection)
    projection.co = co
    projection.set_output(with_fnl=True, with_nnlo=True)
    projection.output(bird)
    if projected:
        assert bird.B222.shape[-1] == co._k123_low.shape[1]
    else:
        assert bird.B222.shape == (1, 2, K.shape[1])
        assert bird.B211.shape == (1, 2, K.shape[1])
        assert bird.B211fnl.shape == (1, 2, 2, K.shape[1])
        np.testing.assert_allclose(bird.B222, 1.)


@pytest.mark.slow
@pytest.mark.parametrize('extra',[{'with_exact_time':True},{'with_fnl':True,'fnl_shape':['eq']}])
def test_linear_tree_supports_exact_time_and_png(extra,linear_cosmology,make_bias):
    config=dict(output='bBk',z=.57,k123=K,bk_binsize=.01,with_bk_ap=True,
        with_bk_ap_method='linear',H_fid=float(linear_cosmology['H']),
        D_fid=float(linear_cosmology['DA']),with_bk_tree_level=True,
        with_bk_resum=False,with_exact_time=False)
    config.update(extra)
    c=Correlator(config)
    cosmo=dict(linear_cosmology)
    if extra.get('with_fnl'):
        k=cosmo['kk']
        cosmo['alphain']={'k (h/Mpc)':k,'alpha':1000*k*k}
    c.compute(cosmo)
    assert c.bird.B211.shape==(1,14,3)
    if extra.get('with_fnl'):
        assert c.bird.B211fnl.shape==(1,1,20,3)
    assert np.isfinite(c.get(make_bias(c))).all()


@pytest.mark.slow
def test_ap_stochastic_template_survives_taylor_pack(linear_cosmology,make_bias):
    c=Correlator(dict(output='bBk',z=.57,k123=K,bk_binsize=.01,
        with_bk_ap=True,H_fid=float(linear_cosmology['H'])*1.01,
        D_fid=float(linear_cosmology['DA'])/.99,with_bk_tree_level=True,with_bk_resum=False))
    c.compute(linear_cosmology)
    original=c.bird.Bstoch1.copy()
    vector=c.bird.concatenate()
    c.bird.Bstoch1[:]=0.
    c.bird.unravel(vector)
    np.testing.assert_array_equal(c.bird.Bstoch1,original)
    assert 'Bd3' not in c.gauss_eft_parameters_list
    b=make_bias(c);prediction=c.get(b).copy()
    analytic=c.getmarg(b,['Bd1','Be1','Be5'])
    for i,name in enumerate(['Bd1','Be1','Be5']):
        shifted=dict(b);shifted[name]=b[name]+1.
        np.testing.assert_allclose(analytic[i],(c.get(shifted)-prediction).ravel(),rtol=1e-8,atol=1e-7)


@pytest.mark.slow
@pytest.mark.jax
def test_jax_ap_jit_and_gradient(child_env):
    import subprocess,sys
    for name in ('jax','equinox','interpax'):
        pytest.importorskip(name)
    script='''
from pybird.config import set_jax_enabled
set_jax_enabled(True)
import jax,jax.numpy as jnp,numpy as np
from pybird.bk_common import bk_Common
from pybird.bk_ap import bk_AP
co=bk_Common(with_bk=True,k123_cen=np.array([[.04],[.07],[.09]]),with_bk_ap=True)
ap=bk_AP(co,1.,1.);k=co._k123_low
v=jnp.stack([jnp.sum(k*k,axis=0)]+[k[i]**2 for i in range(3)])[:,None,:]
f=jax.jit(lambda eta:ap.transform(v,jnp.exp(-eta/3),jnp.exp(2*eta/3)))
y=f(.01);d=jax.jacfwd(f)(.01)
assert np.isfinite(y).all() and np.isfinite(d).all()
np.testing.assert_allclose(d,(f(.01001)-f(.00999))/.00002,rtol=1e-7,atol=1e-10)
np.testing.assert_allclose(ap.transform(v,np.exp(-.01/3),np.exp(2*.01/3)),y,rtol=1e-10,atol=1e-15) # eager boundary fallback = jitted lax.map
'''
    result=subprocess.run([sys.executable,'-c',script],env=child_env(),capture_output=True,text=True,timeout=120)
    assert result.returncode==0,result.stdout+result.stderr


@pytest.mark.slow
@pytest.mark.parametrize('method',['linear','tree:integral loop:linear'])
def test_ap_before_triposh_projection(method,linear_cosmology,make_bias):
    c=Correlator(dict(output='bBk',z=.57,k123=None,k12=np.array([[.04,.06],[.05,.07]]),
        with_bk_tripoSH=True,bk_tripoSH_multipole=[{'l1':0,'l2':0,'L':0},{'l1':2,'l2':0,'L':2}],
        bk_kmin=.02,bk_kmax=.10,bk_binsize=.02,with_bk_tree_level=True,with_bk_resum=False,
        with_bk_ap=True,with_bk_ap_method=method,H_fid=float(linear_cosmology['H'])*1.01,
        D_fid=float(linear_cosmology['DA'])/.99))
    c.compute(linear_cosmology)
    result=c.get(make_bias(c))
    assert result.shape==(2,2)
    assert np.isfinite(result).all()


@pytest.mark.slow
def test_identity_ap_tree_bispectrum_matches_unprojected_result(
    linear_cosmology, make_bias, tree_config
):
    multipoles = [{"l": 0, "mu_i": 1}] + [
        {"l": 2, "mu_i": leg} for leg in (1, 2, 3)
    ]
    plain = Correlator(tree_config(bk_multipole=multipoles))
    plain.compute(linear_cosmology)
    expected = np.asarray(plain.get(make_bias(plain)))
    projected = Correlator(
        tree_config(
            bk_multipole=multipoles,
            with_bk_ap=True,
            H_fid=float(linear_cosmology["H"]),
            D_fid=float(linear_cosmology["DA"]),
        )
    )
    # A fine angular grid isolates the AP identity from the quadrature error of the default (4, 5) grid (~3e-3 on these triangles).
    projected.bk_treelevel.angular_grid = (16, 24)
    projected.bk_treelevel.set_angular_grid(H_fid=float(linear_cosmology["H"]), D_fid=float(linear_cosmology["DA"]))
    projected.compute(linear_cosmology)
    actual = np.asarray(projected.get(make_bias(projected)))

    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-5)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("qperp", "qpar"),
    [(0.95, 0.95), (0.98, 1.02), (1.02, 0.98), (0.8, 1.2), (1.2, 0.8)],
)
def test_ap_correlator_is_finite_across_triangle_shapes(
    qperp, qpar, linear_cosmology, make_bias, tree_config
):
    triangles = np.array([
        [0.070, 0.050, 0.005, 0.050],
        [0.070, 0.070, 0.100, 0.070],
        [0.070, 0.090, 0.104, 0.120],
    ])
    multipoles = [{"l": 0, "mu_i": 1}] + [
        {"l": 2, "mu_i": leg} for leg in (1, 2, 3)
    ]
    correlator = Correlator(
        tree_config(
            k123=triangles,
            k123_eff=triangles,
            bk_multipole=multipoles,
            with_bk_ap=True,
            H_fid=float(qpar * linear_cosmology["H"]),
            D_fid=float(linear_cosmology["DA"] / qperp),
        )
    )
    correlator.compute(linear_cosmology)
    prediction = np.asarray(correlator.get(make_bias(correlator)))

    assert prediction.shape == (4, triangles.shape[1])
    assert np.all(np.isfinite(prediction))


@pytest.mark.parametrize("with_fnl", [False, True])
def test_ap_quadrupoles_are_weighted_by_fiducial_leg_angles(with_fnl):
    multipoles = [{"l": 0, "mu_i": 1}] + [
        {"l": 2, "mu_i": leg} for leg in (1, 2, 3)
    ]
    tree = bk_TreeLevel.__new__(bk_TreeLevel)
    tree.co = SimpleNamespace(bk_multipole=multipoles)
    tree.qperp = 1.02
    tree.F = 0.96
    tree.APfactor = 1.

    mu, phi = 0.37, 0.41
    k1, k2, k3 = 0.05, 0.07, 0.09
    cos12 = -(k1**2 + k2**2 - k3**2) / (2. * k1 * k2)
    nu1 = mu
    nu2 = mu * cos12 + np.sqrt(1. - mu**2) * np.sqrt(1. - cos12**2) * np.sin(phi)
    nu3 = -(k1 * nu1 + k2 * nu2) / k3

    bird = SimpleNamespace(
        G1=1., G1t=3./7.,
        iPBtree=lambda q, angle: np.ones_like(q),
        iPBtree_ext=lambda q, angle: np.ones_like(q),
    )
    primordial = None
    if with_fnl:
        primordial = Fnl.__new__(Fnl)
        primordial.co = tree.co
        primordial.phit = lambda q: np.ones_like(q)
        primordial.W123 = lambda q1, q2, q3: np.ones_like(q1)

    integrand = tree.getB211AP_integrand(
        mu, phi, k1, k2, k3, bird, fnl=primordial,
    )
    for component, nu in zip(integrand[1:], (nu1, nu2, nu3)):
        expected_ratio = 5. * 0.5 * (-1. + 3. * nu**2)
        np.testing.assert_allclose(component, expected_ratio * integrand[0])


@pytest.mark.parametrize("F", [0.8, 0.95, 1.05, 1.2])
def test_ap_remap_preserves_flattened_triangle(F):
    mu = np.linspace(0., 1., 51)[:, None]
    phi = np.linspace(-np.pi/2., np.pi/2., 53)[None, :]
    k1, k2, k3 = 0.05, 0.07, 0.12

    q, nu, mu_true = _ap_triangle_coordinates(
        mu, phi, k1, k2, k3, qperp=1.03, F=F,
    )

    # An invertible linear map preserves both closure and collinearity, so a
    # zero-area fiducial triangle remains exactly on the flattened boundary.
    np.testing.assert_allclose(q[0] + q[1], q[2], rtol=2.e-14, atol=2.e-14)
    assert max(np.max(np.abs(value)) for value in nu) <= 1. + 2.e-14
    assert max(np.max(np.abs(value)) for value in mu_true) <= 1. + 2.e-14


def test_ap_remap_rejects_open_fiducial_triangle():
    with pytest.raises(ValueError, match="positive, closed fiducial triangles"):
        _ap_triangle_coordinates(
            mu=0.4, phi=0.2, k1=0.05, k2=0.07, k3=0.121,
            qperp=1.03, F=1.05,
        )


def test_ap_remap_clips_only_roundoff_open_triangle():
    k1, k2 = 0.05, 0.07
    k3 = np.nextafter(k1+k2, np.inf)
    q, _, _ = _ap_triangle_coordinates(
        mu=0.4, phi=0.2, k1=k1, k2=k2, k3=k3,
        qperp=1.03, F=1.05,
    )
    np.testing.assert_allclose(q[0] + q[1], q[2], rtol=0., atol=2.e-16)
