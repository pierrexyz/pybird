"""Real tilde-B spherical harmonics in the k1-axis, k1-k2-plane frame, and double-Legendre coefficients.

SH: real tilde-B_lm with B(n) = sum_l sqrt(4 pi/(2l + 1)) sum_m tilde-B_lm Y_l^m(n) and tilde-B_l,-m = (-1)^m tilde-B_lm (docs/source/bispectrum_bases.rst).
Rows are (0,0), (2,0), (2,1), (2,2); columns are B0, Q1, Q2, Q3.
Double Legendre: B = B00 + B20 L2(mu1) + B02 L2(mu2) + B11 mu1 mu2 on the labelled legs (L1 + L2 <= 2).
"""
from pybird.module import *

SH_MULTIPOLES = [{'l': 0, 'm': 0}] + [{'l': 2, 'm': m} for m in range(3)]
DL_MULTIPOLES = [{'L1': 0, 'L2': 0}, {'L1': 2, 'L2': 0}, {'L1': 0, 'L2': 2}, {'L1': 1, 'L2': 1}]


def harmonic_geometry(k123):
    """y = (k3^2 - k1^2 - k2^2)/(2 k1 k2) and the coefficients (a0, a1, a2, b0, b1, b2) of the Legendre-SH maps (docs/source/bispectrum_bases.rst)"""
    k1, k2, k3 = asarray(k123)
    y = clip((k3*k3-k1*k1-k2*k2)/(2*k1*k2), -1., 1.)
    root = sqrt(maximum(0., 1-y*y))
    a0 = (3*y*y-1)/2
    a1 = -sqrt(1.5)*y*root
    a2 = sqrt(1.5)*(y*y-1)/2
    b0 = (2*k1*k1+4*k1*k2*y+k2*k2*(3*y*y-1))/(2*k3*k3)
    b1 = -sqrt(1.5)*k2*(k1+k2*y)*root/(k3*k3)
    b2 = sqrt(1.5)*k2*k2*(y*y-1)/(2*k3*k3)
    return y, a0, a1, a2, b0, b1, b2


def legendre_to_sh_matrix(k123, eps=1.e-11):
    """Map R (4, 4, Ntri) from (B0, Q1, Q2, Q3) to the SH components (00, 20, 21, 22), regularised as D -> D + sign(D) eps; exact axial limit (B21 = B22 = 0) on a
    round-off band at abs(mu12) = 1."""
    y, a0, a1, a2, b0, b1, b2 = harmonic_geometry(k123)
    determinant = 2*(a2*b1-a1*b2)
    boundary = 1-y*y <= 8*finfo(y.dtype).eps
    denominator = determinant + eps*where(determinant >= 0, 1., -1.)
    denominator = where(boundary, 1., denominator)
    invd = where(boundary, 0., 1/denominator)
    one, zero = ones_like(y), zeros_like(y)
    return stack([
        stack([one, zero, zero, zero]),
        stack([zero, one, zero, zero]),
        stack([zero, (a0*b2-a2*b0)*invd, -b2*invd, a2*invd]),
        stack([zero, (a0*b1-a1*b0)*invd, -b1*invd, a1*invd]),
    ])


def sh_to_legendre_matrix(k123):
    """Map S (4, 4, Ntri) from the SH components (00, 20, 21, 22) to (B0, Q1, Q2, Q3), finite even on flattened triangles."""
    y, a0, a1, a2, b0, b1, b2 = harmonic_geometry(k123)
    one, zero = ones_like(y), zeros_like(y)
    return stack([
        stack([one, zero, zero, zero]),
        stack([zero, one, zero, zero]),
        stack([zero, a0, 2*a1, -2*a2]),
        stack([zero, b0, 2*b1, -2*b2]),
    ])


def sh_permutation_matrix(k123, eps=1.e-11):
    """SH components (4, 4, Ntri) at the labelled triangles k123 from those at the sorted ones, R(k) P S(sort(k)) (P relabelling the quadrupoles): exactly the identity
    for ordered queries, and B21 = B22 = 0 on flattened ones."""
    k = asarray(k123).reshape(3, -1)
    ranks = argsort(argsort(k, axis=0), axis=0)
    forward = sh_to_legendre_matrix(sort(k, axis=0))
    rows = concatenate([zeros((1, k.shape[1]), dtype=int), ranks+1], axis=0)
    permuted = forward[rows, :, arange(k.shape[1])[None, :]]
    permuted = moveaxis(permuted, -1, 1)  # row, column, triangle
    transform = einsum('abk,bck->ack', legendre_to_sh_matrix(k, eps), permuted)
    ordered = (ranks[0] == 0) & (ranks[1] == 1) & (ranks[2] == 2)
    transform = where(ordered[None, None, :], eye(4)[:, :, None], transform)
    y = harmonic_geometry(k)[0]
    boundary = 1-y*y <= 8*finfo(y.dtype).eps
    # Also impose the axial limit on interpolated (including nudged-grid) values.
    keep = (arange(4)[:, None] < 2) | ~boundary[None, :]
    return where(keep[:, None, :], transform, 0.)


### Double Legendre

def dl_geometry(k123):
    """Leg cosines (eta12, eta13, eta23) of the labelled triangle."""
    k1, k2, k3 = asarray(k123)
    return [clip((kc*kc-ka*ka-kb*kb)/(2*ka*kb), -1., 1.) for ka, kb, kc in [(k1, k2, k3), (k1, k3, k2), (k2, k3, k1)]]


def dl_to_legendre_matrix(k123):
    """Forward map (B0,Q1,Q2,Q3) <- (B00,B20,B02,B11), finite on flattened triangles."""
    e12, e13, e23 = dl_geometry(k123)
    L2 = lambda x: (3*x*x-1)/2
    one, zero = ones_like(e12), zeros_like(e12)
    return stack([
        stack([one, zero, zero, e12/3]),
        stack([zero, one, L2(e12), 2*e12/3]),
        stack([zero, L2(e12), one, 2*e12/3]),
        stack([zero, L2(e13), L2(e23), e13*e23-e12/3]),
    ])


def legendre_to_dl_matrix(k123, lam=1.e-6):
    """Inverse map (B00,B20,B02,B11) <- (B0,Q1,Q2,Q3) on the labelled legs, any leg order.

    The quadrupole Gram matrix G2 (unit diagonal, L2(eta_ij) off it) is singular on
    flattened triangles; it is inverted as (G2 + lam)^-1, which bounds the
    reconstructed angular function (bias of order the distance to the face).
    """
    k1, k2, k3 = asarray(k123)
    e12, e13, e23 = dl_geometry(k123)
    a, b, c = [(3*e*e-1)/2 for e in (e12, e13, e23)]
    u = 1+lam
    det = 9/4*(1-e12*e12)*(1-e13*e13)*(1-e23*e23) + lam*(3+3*lam+lam*lam-a*a-b*b-c*c)
    g = stack([stack([u*u-c*c, b*c-a*u, a*c-b*u]), stack([b*c-a*u, u*u-b*b, a*b-c*u]), stack([a*c-b*u, a*b-c*u, u*u-a*a])]) / det
    r1, r2 = k1/k3, k2/k3
    one, zero = ones_like(e12)[None], zeros_like(e12)[None]
    return stack([
        concatenate([one, -r1*r2*e12*g[2]]),
        concatenate([zero, g[0]+r1*r1*g[2]]),
        concatenate([zero, g[1]+r2*r2*g[2]]),
        concatenate([zero, 3*r1*r2*g[2]]),
    ])
