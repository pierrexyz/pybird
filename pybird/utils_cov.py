"""Gaussian covariances of P_ell and of the bispectrum (thin-shell, finite triangle bins, tripoSH) for fake data and forecasts; k in h/Mpc,
P in (Mpc/h)^3, Vs in (Mpc/h)^3, nbar in (h/Mpc)^3, ipklin an interpolator of the linear P(k)."""
import numpy as np
from scipy.interpolate import interp1d
from scipy.integrate import quad
from scipy.integrate import trapezoid as trapz
from scipy.special import legendre

def Imat(k1, k2, k3):
    """Angular coupling tensor (2, 2, 3, 3, 3, ...) of get_cov_b_PPP_full: output pairs of (B0, Q3 = 5 <L2(k3.n) B>) and the Legendre orders (0, 2, 4) of the three legs."""
    entries = np.array([
         [[[[1, 0, 0], 
    [0, (-1 + (3*(-k1**2 + k2**2 + k3**2)**2)/(4*k2**2*k3**2))/10, 0], 
    [0, 0, (48*k2**4*k3**4 - 120*k2**2*k3**2*(-k1**2 + k2**2 + k3**2)**2 + 35*(-k1**2 + k2**2 + k3**2)**4)/(1152*k2**4*k3**4)]], 
   [[0, (-4*k1**2*k3**2 + 3*(k1**2 - k2**2 + k3**2)**2)/(40*k1**2*k3**2), 
     0], [(-4 + (3*(k1**2 + k2**2 - k3**2)**2)/(k1**2*k2**2))/40, (3*k1**6 - 3*k1**4*(k2**2 + k3**2) + 3*(k2**2 - k3**2)**2*(k2**2 + k3**2) - k1**2*(3*k2**4 + 2*k2**2*k3**2 + 3*k3**4))/(280*k1**2*k2**2*k3**2), (35*k1**8 - 20*k1**6*(7*k2**2 + 3*k3**2) + 6*k1**4*(35*k2**4 + 10*k2**2*k3**2 + 3*k3**4) + (k2**2 - k3**2)**2*(35*k2**4 + 10*k2**2*k3**2 + 3*k3**4) + 4*k1**2*(-35*k2**6 + 15*k2**4*k3**2 + 3*k2**2*k3**4 + k3**6))/(2240*k1**2*k2**2*k3**4)], [0, (35*k1**8 - 20*k1**6*(3*k2**2 + 7*k3**2) + 6*k1**4*(3*k2**4 + 10*k2**2*k3**2 + 35*k3**4) + (k2**2 - k3**2)**2*(3*k2**4 + 10*k2**2*k3**2 + 35*k3**4) + 4*k1**2*(k2**6 + 3*k2**4*k3**2 + 15*k2**2*k3**4 - 35*k3**6))/(2240*k1**2*k2**4*k3**2), (5*(49*k1**10 - 175*k1**8*(k2**2 + k3**2) + 30*k1**6*(7*k2**4 + 10*k2**2*k3**2 + 7*k3**4) - 10*k1**4*(7*k2**6 + 9*k2**4*k3**2 + 9*k2**2*k3**4 + 7*k3**6) + 3*(k2**2 - k3**2)**2*(7*k2**6 + 9*k2**4*k3**2 + 9*k2**2*k3**4 + 7*k3**6) - k1**2*(35*k2**8 + 20*k2**6*k3**2 + 18*k2**4*k3**4 + 20*k2**2*k3**6 + 35*k3**8)))/(44352*k1**2*k2**4*k3**4)]], 
   [[0, 0, (48*k1**4*k3**4 - 120*k1**2*k3**2*(k1**2 - k2**2 + k3**2)**2 + 35*(k1**2 - k2**2 + k3**2)**4)/(1152*k1**4*k3**4)], 
    [0, (3*k1**8 + 35*(k2**2 - k3**2)**4 + 4*k1**6*(k2**2 + k3**2) - 60*k1**2*(k2**2 - k3**2)**2*(k2**2 + k3**2) + 6*k1**4*(3*k2**4 + 2*k2**2*k3**2 + 3*k3**4))/(2240*k1**4*k2**2*k3**2), (5*(21*k1**10 - 5*k1**8*(7*k2**2 + 3*k3**2) + 7*(k2**2 - k3**2)**4*(7*k2**2 + 3*k3**2) - 2*k1**6*(35*k2**4 + 10*k2**2*k3**2 + 3*k3**4) - 5*k1**2*(k2**2 - k3**2)**2*(35*k2**4 + 10*k2**2*k3**2 + 3*k3**4) + 6*k1**4*(35*k2**6 - 15*k2**4*k3**2 - 3*k2**2*k3**4 - k3**6)))/(44352*k1**4*k2**2*k3**4)], 
    [(48 - (120*(k1**2 + k2**2 - k3**2)**2)/(k1**2*k2**2) + (35*(k1**2 + k2**2 - k3**2)**4)/(k1**4*k2**4))/1152, (5*(21*k1**10 - 5*k1**8*(3*k2**2 + 7*k3**2) + 7*(k2**2 - k3**2)**4*(3*k2**2 + 7*k3**2) - 2*k1**6*(3*k2**4 + 10*k2**2*k3**2 + 35*k3**4) - 5*k1**2*(k2**2 - k3**2)**2*(3*k2**4 + 10*k2**2*k3**2 + 35*k3**4) - 6*k1**4*(k2**6 + 3*k2**4*k3**2 + 15*k2**2*k3**4 - 35*k3**6)))/(44352*k1**4*k2**4*k3**2), (3*(245*k1**12 - 630*k1**10*(k2**2 + k3**2) + 45*k1**8*(7*k2**4 + 10*k2**2*k3**2 + 7*k3**4) + 35*(k2**2 - k3**2)**4*(7*k2**4 + 10*k2**2*k3**2 + 7*k3**4) + 20*k1**6*(7*k2**6 + 9*k2**4*k3**2 + 9*k2**2*k3**4 + 7*k3**6) - 90*k1**2*(k2**2 - k3**2)**2*(7*k2**6 + 9*k2**4*k3**2 + 9*k2**2*k3**4 + 7*k3**6) + 9*k1**4*(35*k2**8 + 20*k2**6*k3**2 + 18*k2**4*k3**4 + 20*k2**2*k3**6 + 35*k3**8)))/(512512*k1**4*k2**4*k3**4)]]], 
  [[[0, 1, 0], 
    [(-1 + (3*(-k1**2 + k2**2 + k3**2)**2)/(4*k2**2*k3**2))/2, 
     (-1 + (3*(-k1**2 + k2**2 + k3**2)**2)/(4*k2**2*k3**2))/7, 
     (-1 + (3*(-k1**2 + k2**2 + k3**2)**2)/(4*k2**2*k3**2))/7], 
    [0, (48*k2**4*k3**4 - 120*k2**2*k3**2*(-k1**2 + k2**2 + k3**2)**2 + 35*(-k1**2 + k2**2 + k3**2)**4)/(448*k2**4*k3**4), (25*(48*k2**4*k3**4 - 120*k2**2*k3**2*(-k1**2 + k2**2 + k3**2)**2 + 35*(-k1**2 + k2**2 + k3**2)**4))/(22176*k2**4*k3**4)]], [[(3*k1**4 + 3*(k2**2 - k3**2)**2 + k1**2*(-6*k2**2 + 2*k3**2))/(8*k1**2*k3**2), 
     (-4*k1**2*k3**2 + 3*(k1**2 - k2**2 + k3**2)**2)/(28*k1**2*k3**2), 
     (-4*k1**2*k3**2 + 3*(k1**2 - k2**2 + k3**2)**2)/(28*k1**2*k3**2)], 
    [(3*k1**6 - 3*k1**4*(k2**2 + k3**2) + 3*(k2**2 - k3**2)**2*(k2**2 + k3**2) - k1**2*(3*k2**4 + 2*k2**2*k3**2 + 3*k3**4))/(56*k1**2*k2**2*k3**2), 
     (3*(3*k1**8 - 4*k1**6*(3*k2**2 + k3**2) + 2*k1**4*(9*k2**4 + 2*k2**2*k3**2 + 3*k3**4) + (k2**2 - k3**2)**2*(3*k2**4 + 2*k2**2*k3**2 + 7*k3**4) - 4*k1**2*(3*k2**6 - k2**4*k3**2 - k2**2*k3**4 + 3*k3**6)))/(224*k1**2*k2**2*k3**4), (25*k1**8 - 4*k1**6*(25*k2**2 + 6*k3**2) + 6*k1**4*(25*k2**4 + 4*k2**2*k3**2 - k3**4) + (k2**2 - k3**2)**2*(25*k2**4 + 26*k2**2*k3**2 + 21*k3**4) - 4*k1**2*(25*k2**6 - 6*k2**4*k3**2 + k2**2*k3**4 + 4*k3**6))/(1232*k1**2*k2**2*k3**4)], 
    [(35*k1**8 - 20*k1**6*(3*k2**2 + 7*k3**2) + 6*k1**4*(3*k2**4 + 10*k2**2*k3**2 + 35*k3**4) + (k2**2 - k3**2)**2*(3*k2**4 + 10*k2**2*k3**2 + 35*k3**4) + 4*k1**2*(k2**6 + 3*k2**4*k3**2 + 15*k2**2*k3**4 - 35*k3**6))/(448*k1**2*k2**4*k3**2), (35*k1**10 - 5*k1**8*(25*k2**2 + 14*k3**2) + 10*k1**6*(15*k2**4 + 12*k2**2*k3**2 - 7*k3**4) + (k2**2 - k3**2)**2*(15*k2**6 + 24*k2**4*k3**2 + 35*k2**2*k3**4 + 70*k3**6) + k1**4*(-50*k2**6 - 36*k2**4*k3**2 + 30*k2**2*k3**4 + 280*k3**6) + k1**2*(-25*k2**8 - 8*k2**6*k3**2 + 6*k2**4*k3**4 + 80*k2**2*k3**6 - 245*k3**8))/(2464*k1**2*k2**4*k3**4), (165375*k1**12 - 1750*k1**10*(567*k2**2 + 323*k3**2) + 5*k1**8*(496125*k2**4 + 403750*k2**2*k3**2 + 169309*k3**4) - 60*k1**6*(55125*k2**6 + 40375*k2**4*k3**2 + 24187*k2**2*k3**4 + 17353*k3**6) + 3*(k2**2 - k3**2)**2*(55125*k2**8 + 29500*k2**6*k3**2 + 28062*k2**4*k3**4 + 36540*k2**2*k3**6 + 79765*k3**8) + k1**4*(2480625*k2**8 + 807500*k2**6*k3**2 + 435366*k2**4*k3**4 + 446220*k2**2*k3**6 + 1216145*k3**8) + k1**2*(-992250*k2**10 + 403750*k2**8*k3**2 + 96748*k2**6*k3**4 + 89244*k2**4*k3**6 + 347470*k2**2*k3**8 - 860930*k3**10))/(9225216*k1**2*k2**4*k3**6)]], 
   [[0, (48*k1**4*k3**4 - 120*k1**2*k3**2*(k1**2 - k2**2 + k3**2)**2 + 35*(k1**2 - k2**2 + k3**2)**4)/(448*k1**4*k3**4), (25*(48*k1**4*k3**4 - 120*k1**2*k3**2*(k1**2 - k2**2 + k3**2)**2 + 35*(k1**2 - k2**2 + k3**2)**4))/(22176*k1**4*k3**4)], [(3*k1**8 + 35*(k2**2 - k3**2)**4 + 4*k1**6*(k2**2 + k3**2) - 60*k1**2*(k2**2 - k3**2)**2*(k2**2 + k3**2) + 6*k1**4*(3*k2**4 + 2*k2**2*k3**2 + 3*k3**4))/(448*k1**4*k2**2*k3**2), (15*k1**10 + 35*(k2**2 - k3**2)**4*(k2**2 + 2*k3**2) - k1**8*(25*k2**2 + 6*k3**2) + k1**6*(-50*k2**4 - 8*k2**2*k3**2 + 2*k3**4) - 5*k1**2*(k2**2 - k3**2)**2*(25*k2**4 + 26*k2**2*k3**2 + 21*k3**4) + 6*k1**4*(25*k2**6 - 6*k2**4*k3**2 + k2**2*k3**4 + 4*k3**6))/(2464*k1**4*k2**2*k3**4), (165375*k1**12 - 750*k1**10*(1323*k2**2 + 323*k3**2) + 35*(k2**2 - k3**2)**4*(4725*k2**4 + 2750*k2**2*k3**2 + 6837*k3**4) + k1**8*(2480625*k2**4 + 403750*k2**2*k3**2 + 72561*k3**4) + k1**6*(-3307500*k2**6 + 807500*k2**4*k3**2 + 96748*k2**2*k3**4 + 29748*k3**6) - 10*k1**2*(k2**2 - k3**2)**2*(99225*k2**6 - 3425*k2**4*k3**2 + 39047*k2**2*k3**4 + 36897*k3**6) + 3*k1**4*(826875*k2**8 - 807500*k2**6*k3**2 + 145122*k2**4*k3**4 + 29748*k2**2*k3**6 + 34747*k3**8))/(9225216*k1**4*k2**2*k3**6)], 
    [(25*(21*k1**10 - 5*k1**8*(3*k2**2 + 7*k3**2) + 7*(k2**2 - k3**2)**4*(3*k2**2 + 7*k3**2) - 2*k1**6*(3*k2**4 + 10*k2**2*k3**2 + 35*k3**4) - 5*k1**2*(k2**2 - k3**2)**2*(3*k2**4 + 10*k2**2*k3**2 + 35*k3**4) - 6*k1**4*(k2**6 + 3*k2**4*k3**2 + 15*k2**2*k3**4 - 35*k3**6)))/(44352*k1**4*k2**4*k3**2), (8505*k1**12 - 30*k1**10*(729*k2**2 + 469*k3**2) + 35*(k2**2 - k3**2)**4*(243*k2**4 + 570*k2**2*k3**2 + 2765*k3**4) + 5*k1**8*(2187*k2**4 + 2010*k2**2*k3**2 + 13601*k3**4) + 20*k1**6*(243*k2**6 + 201*k2**4*k3**2 + 1943*k2**2*k3**4 - 15071*k3**6) - 10*k1**2*(k2**2 - k3**2)**2*(2187*k2**6 + 3369*k2**4*k3**2 + 665*k2**2*k3**4 + 36715*k3**6) + 3*k1**4*(3645*k2**8 + 1340*k2**6*k3**2 + 11658*k2**4*k3**4 - 129180*k2**2*k3**6 + 169785*k3**8))/(2306304*k1**4*k2**4*k3**4), (25*(245*k1**14 - 35*k1**12*(35*k2**2 + 19*k3**2) + 9*k1**10*(245*k2**4 + 190*k2**2*k3**2 + 77*k3**4) - 5*k1**8*(245*k2**6 + 171*k2**4*k3**2 + 99*k2**2*k3**4 + 77*k3**6) + 7*(k2**2 - k3**2)**4*(35*k2**6 + 45*k2**4*k3**2 + 69*k2**2*k3**4 + 91*k3**6) - 5*k1**2*(k2**2 - k3**2)**2*(245*k2**8 + 148*k2**6*k3**2 + 150*k2**4*k3**4 + 196*k2**2*k3**6 + 413*k3**8) - k1**6*(1225*k2**8 + 380*k2**6*k3**2 + 198*k2**4*k3**4 + 220*k2**2*k3**6 + 665*k3**8) + 9*k1**4*(245*k2**10 - 95*k2**8*k3**2 - 22*k2**6*k3**4 - 22*k2**4*k3**6 - 95*k2**2*k3**8 + 245*k3**10)))/(1537536*k1**4*k2**4*k3**6)]]]], 
 [[[[0, 1, 0], 
    [(-1 + (3*(-k1**2 + k2**2 + k3**2)**2)/(4*k2**2*k3**2))/2, 
     (-1 + (3*(-k1**2 + k2**2 + k3**2)**2)/(4*k2**2*k3**2))/7, 
     (-1 + (3*(-k1**2 + k2**2 + k3**2)**2)/(4*k2**2*k3**2))/7], 
    [0, (48*k2**4*k3**4 - 120*k2**2*k3**2*(-k1**2 + k2**2 + k3**2)**2 + 35*(-k1**2 + k2**2 + k3**2)**4)/(448*k2**4*k3**4), (25*(48*k2**4*k3**4 - 120*k2**2*k3**2*(-k1**2 + k2**2 + k3**2)**2 + 35*(-k1**2 + k2**2 + k3**2)**4))/(22176*k2**4*k3**4)]], [[(3*k1**4 + 3*(k2**2 - k3**2)**2 + k1**2*(-6*k2**2 + 2*k3**2))/(8*k1**2*k3**2), 
     (-4*k1**2*k3**2 + 3*(k1**2 - k2**2 + k3**2)**2)/(28*k1**2*k3**2), 
     (-4*k1**2*k3**2 + 3*(k1**2 - k2**2 + k3**2)**2)/(28*k1**2*k3**2)], 
    [(3*k1**6 - 3*k1**4*(k2**2 + k3**2) + 3*(k2**2 - k3**2)**2*(k2**2 + k3**2) - k1**2*(3*k2**4 + 2*k2**2*k3**2 + 3*k3**4))/(56*k1**2*k2**2*k3**2), 
     (3*(3*k1**8 - 4*k1**6*(3*k2**2 + k3**2) + 2*k1**4*(9*k2**4 + 2*k2**2*k3**2 + 3*k3**4) + (k2**2 - k3**2)**2*(3*k2**4 + 2*k2**2*k3**2 + 7*k3**4) - 4*k1**2*(3*k2**6 - k2**4*k3**2 - k2**2*k3**4 + 3*k3**6)))/(224*k1**2*k2**2*k3**4), (25*k1**8 - 4*k1**6*(25*k2**2 + 6*k3**2) + 6*k1**4*(25*k2**4 + 4*k2**2*k3**2 - k3**4) + (k2**2 - k3**2)**2*(25*k2**4 + 26*k2**2*k3**2 + 21*k3**4) - 4*k1**2*(25*k2**6 - 6*k2**4*k3**2 + k2**2*k3**4 + 4*k3**6))/(1232*k1**2*k2**2*k3**4)], 
    [(35*k1**8 - 20*k1**6*(3*k2**2 + 7*k3**2) + 6*k1**4*(3*k2**4 + 10*k2**2*k3**2 + 35*k3**4) + (k2**2 - k3**2)**2*(3*k2**4 + 10*k2**2*k3**2 + 35*k3**4) + 4*k1**2*(k2**6 + 3*k2**4*k3**2 + 15*k2**2*k3**4 - 35*k3**6))/(448*k1**2*k2**4*k3**2), (35*k1**10 - 5*k1**8*(25*k2**2 + 14*k3**2) + 10*k1**6*(15*k2**4 + 12*k2**2*k3**2 - 7*k3**4) + (k2**2 - k3**2)**2*(15*k2**6 + 24*k2**4*k3**2 + 35*k2**2*k3**4 + 70*k3**6) + k1**4*(-50*k2**6 - 36*k2**4*k3**2 + 30*k2**2*k3**4 + 280*k3**6) + k1**2*(-25*k2**8 - 8*k2**6*k3**2 + 6*k2**4*k3**4 + 80*k2**2*k3**6 - 245*k3**8))/(2464*k1**2*k2**4*k3**4), (165375*k1**12 - 1750*k1**10*(567*k2**2 + 323*k3**2) + 5*k1**8*(496125*k2**4 + 403750*k2**2*k3**2 + 169309*k3**4) - 60*k1**6*(55125*k2**6 + 40375*k2**4*k3**2 + 24187*k2**2*k3**4 + 17353*k3**6) + 3*(k2**2 - k3**2)**2*(55125*k2**8 + 29500*k2**6*k3**2 + 28062*k2**4*k3**4 + 36540*k2**2*k3**6 + 79765*k3**8) + k1**4*(2480625*k2**8 + 807500*k2**6*k3**2 + 435366*k2**4*k3**4 + 446220*k2**2*k3**6 + 1216145*k3**8) + k1**2*(-992250*k2**10 + 403750*k2**8*k3**2 + 96748*k2**6*k3**4 + 89244*k2**4*k3**6 + 347470*k2**2*k3**8 - 860930*k3**10))/(9225216*k1**2*k2**4*k3**6)]], 
   [[0, (48*k1**4*k3**4 - 120*k1**2*k3**2*(k1**2 - k2**2 + k3**2)**2 + 35*(k1**2 - k2**2 + k3**2)**4)/(448*k1**4*k3**4), (25*(48*k1**4*k3**4 - 120*k1**2*k3**2*(k1**2 - k2**2 + k3**2)**2 + 35*(k1**2 - k2**2 + k3**2)**4))/(22176*k1**4*k3**4)], [(3*k1**8 + 35*(k2**2 - k3**2)**4 + 4*k1**6*(k2**2 + k3**2) - 60*k1**2*(k2**2 - k3**2)**2*(k2**2 + k3**2) + 6*k1**4*(3*k2**4 + 2*k2**2*k3**2 + 3*k3**4))/(448*k1**4*k2**2*k3**2), (15*k1**10 + 35*(k2**2 - k3**2)**4*(k2**2 + 2*k3**2) - k1**8*(25*k2**2 + 6*k3**2) + k1**6*(-50*k2**4 - 8*k2**2*k3**2 + 2*k3**4) - 5*k1**2*(k2**2 - k3**2)**2*(25*k2**4 + 26*k2**2*k3**2 + 21*k3**4) + 6*k1**4*(25*k2**6 - 6*k2**4*k3**2 + k2**2*k3**4 + 4*k3**6))/(2464*k1**4*k2**2*k3**4), (165375*k1**12 - 750*k1**10*(1323*k2**2 + 323*k3**2) + 35*(k2**2 - k3**2)**4*(4725*k2**4 + 2750*k2**2*k3**2 + 6837*k3**4) + k1**8*(2480625*k2**4 + 403750*k2**2*k3**2 + 72561*k3**4) + k1**6*(-3307500*k2**6 + 807500*k2**4*k3**2 + 96748*k2**2*k3**4 + 29748*k3**6) - 10*k1**2*(k2**2 - k3**2)**2*(99225*k2**6 - 3425*k2**4*k3**2 + 39047*k2**2*k3**4 + 36897*k3**6) + 3*k1**4*(826875*k2**8 - 807500*k2**6*k3**2 + 145122*k2**4*k3**4 + 29748*k2**2*k3**6 + 34747*k3**8))/(9225216*k1**4*k2**2*k3**6)], 
    [(25*(21*k1**10 - 5*k1**8*(3*k2**2 + 7*k3**2) + 7*(k2**2 - k3**2)**4*(3*k2**2 + 7*k3**2) - 2*k1**6*(3*k2**4 + 10*k2**2*k3**2 + 35*k3**4) - 5*k1**2*(k2**2 - k3**2)**2*(3*k2**4 + 10*k2**2*k3**2 + 35*k3**4) - 6*k1**4*(k2**6 + 3*k2**4*k3**2 + 15*k2**2*k3**4 - 35*k3**6)))/(44352*k1**4*k2**4*k3**2), (8505*k1**12 - 30*k1**10*(729*k2**2 + 469*k3**2) + 35*(k2**2 - k3**2)**4*(243*k2**4 + 570*k2**2*k3**2 + 2765*k3**4) + 5*k1**8*(2187*k2**4 + 2010*k2**2*k3**2 + 13601*k3**4) + 20*k1**6*(243*k2**6 + 201*k2**4*k3**2 + 1943*k2**2*k3**4 - 15071*k3**6) - 10*k1**2*(k2**2 - k3**2)**2*(2187*k2**6 + 3369*k2**4*k3**2 + 665*k2**2*k3**4 + 36715*k3**6) + 3*k1**4*(3645*k2**8 + 1340*k2**6*k3**2 + 11658*k2**4*k3**4 - 129180*k2**2*k3**6 + 169785*k3**8))/(2306304*k1**4*k2**4*k3**4), (25*(245*k1**14 - 35*k1**12*(35*k2**2 + 19*k3**2) + 9*k1**10*(245*k2**4 + 190*k2**2*k3**2 + 77*k3**4) - 5*k1**8*(245*k2**6 + 171*k2**4*k3**2 + 99*k2**2*k3**4 + 77*k3**6) + 7*(k2**2 - k3**2)**4*(35*k2**6 + 45*k2**4*k3**2 + 69*k2**2*k3**4 + 91*k3**6) - 5*k1**2*(k2**2 - k3**2)**2*(245*k2**8 + 148*k2**6*k3**2 + 150*k2**4*k3**4 + 196*k2**2*k3**6 + 413*k3**8) - k1**6*(1225*k2**8 + 380*k2**6*k3**2 + 198*k2**4*k3**4 + 220*k2**2*k3**6 + 665*k3**8) + 9*k1**4*(245*k2**10 - 95*k2**8*k3**2 - 22*k2**6*k3**4 - 22*k2**4*k3**6 - 95*k2**2*k3**8 + 245*k3**10)))/(1537536*k1**4*k2**4*k3**6)]]], [[[5, 10/7, 10/7], 
    [(5*(-1 + (3*(-k1**2 + k2**2 + k3**2)**2)/(4*k2**2*k3**2)))/7, 
     (15*(-1 + (3*(-k1**2 + k2**2 + k3**2)**2)/(4*k2**2*k3**2)))/14, (15*(3*k1**4 + 3*k2**4 + 2*k2**2*k3**2 + 3*k3**4 - 6*k1**2*(k2**2 + k3**2)))/(154*k2**2*k3**2)], [(5*(48*k2**4*k3**4 - 120*k2**2*k3**2*(-k1**2 + k2**2 + k3**2)**2 + 35*(-k1**2 + k2**2 + k3**2)**4))/(448*k2**4*k3**4), (15*(48*k2**4*k3**4 - 120*k2**2*k3**2*(-k1**2 + k2**2 + k3**2)**2 + 35*(-k1**2 + k2**2 + k3**2)**4))/(2464*k2**4*k3**4), (8945*(48*k2**4*k3**4 - 120*k2**2*k3**2*(-k1**2 + k2**2 + k3**2)**2 + 35*(-k1**2 + k2**2 + k3**2)**4))/(1153152*k2**4*k3**4)]], [[(5*(3*k1**4 + 3*(k2**2 - k3**2)**2 + k1**2*(-6*k2**2 + 2*k3**2)))/(28*k1**2*k3**2), 
     (15*(-4*k1**2*k3**2 + 3*(k1**2 - k2**2 + k3**2)**2))/(56*k1**2*k3**2), 
     (15*(3*k1**4 + 3*(k2**2 - k3**2)**2 + k1**2*(-6*k2**2 + 2*k3**2)))/(154*k1**2*k3**2)], [(15*(3*k1**8 - 4*k1**6*(3*k2**2 + k3**2) + 2*k1**4*(9*k2**4 + 2*k2**2*k3**2 + 3*k3**4) + (k2**2 - k3**2)**2*(3*k2**4 + 2*k2**2*k3**2 + 7*k3**4) - 4*k1**2*(3*k2**6 - k2**4*k3**2 - k2**2*k3**4 + 3*k3**6)))/(224*k1**2*k2**2*k3**4), (5*(27*k1**8 - 18*k1**6*(6*k2**2 + k3**2) + 6*k1**4*(27*k2**4 + 3*k2**2*k3**2 + 2*k3**4) + 3*(k2**2 - k3**2)**2*(9*k2**4 + 12*k2**2*k3**2 + 19*k3**4) - 2*k1**2*(54*k2**6 - 9*k2**4*k3**2 - 4*k2**2*k3**4 + 39*k3**6)))/(1232*k1**2*k2**2*k3**4), (5*(1789*k1**8 - 4*k1**6*(1789*k2**2 + 633*k3**2) + 6*k1**4*(1789*k2**4 + 422*k2**2*k3**2 + 293*k3**4) + (k2**2 - k3**2)**2*(1789*k2**4 + 1046*k2**2*k3**2 + 2061*k3**4) - 4*k1**2*(1789*k2**6 - 633*k2**4*k3**2 - 293*k2**2*k3**4 + 769*k3**6)))/(64064*k1**2*k2**2*k3**4)], 
    [(5*(35*k1**10 - 5*k1**8*(25*k2**2 + 14*k3**2) + 10*k1**6*(15*k2**4 + 12*k2**2*k3**2 - 7*k3**4) + (k2**2 - k3**2)**2*(15*k2**6 + 24*k2**4*k3**2 + 35*k2**2*k3**4 + 70*k3**6) + k1**4*(-50*k2**6 - 36*k2**4*k3**2 + 30*k2**2*k3**4 + 280*k3**6) + k1**2*(-25*k2**8 - 8*k2**6*k3**2 + 6*k2**4*k3**4 + 80*k2**2*k3**6 - 245*k3**8)))/(2464*k1**2*k2**4*k3**4), (15*(1575*k1**12 - 70*k1**10*(135*k2**2 + 67*k3**2) + 5*k1**8*(4725*k2**4 + 3350*k2**2*k3**2 + 1869*k3**4) - 20*k1**6*(1575*k2**6 + 1005*k2**4*k3**2 + 801*k2**2*k3**4 + 1099*k3**6) + (k2**2 - k3**2)**2*(1575*k2**8 + 1140*k2**6*k3**2 + 1506*k2**4*k3**4 + 2500*k2**2*k3**6 + 6335*k3**8) + k1**4*(23625*k2**8 + 6700*k2**6*k3**2 + 4806*k2**4*k3**4 + 9420*k2**2*k3**6 + 33145*k3**8) + k1**2*(-9450*k2**10 + 3350*k2**8*k3**2 + 1068*k2**6*k3**4 + 1884*k2**4*k3**6 + 9470*k2**2*k3**8 - 23730*k3**10)))/(512512*k1**2*k2**4*k3**6), (5*(42525*k1**12 - 70*k1**10*(3645*k2**2 + 1669*k3**2) + 5*k1**8*(127575*k2**4 + 83450*k2**2*k3**2 + 23807*k3**4) - 60*k1**6*(14175*k2**6 + 8345*k2**4*k3**2 + 3401*k2**2*k3**4 + 2639*k3**6) + 3*(k2**2 - k3**2)**2*(14175*k2**8 + 11660*k2**6*k3**2 + 12546*k2**4*k3**4 + 14940*k2**2*k3**6 + 25655*k3**8) + k1**4*(637875*k2**8 + 166900*k2**6*k3**2 + 61218*k2**4*k3**4 + 67860*k2**2*k3**6 + 291235*k3**8) + k1**2*(-255150*k2**10 + 83450*k2**8*k3**2 + 13604*k2**6*k3**4 + 13572*k2**4*k3**6 + 83210*k2**2*k3**8 - 254590*k3**10)))/(4612608*k1**2*k2**4*k3**6)]], 
   [[(5*(48*k1**4*k3**4 - 120*k1**2*k3**2*(k1**2 - k2**2 + k3**2)**2 + 35*(k1**2 - k2**2 + k3**2)**4))/(448*k1**4*k3**4), (15*(48*k1**4*k3**4 - 120*k1**2*k3**2*(k1**2 - k2**2 + k3**2)**2 + 35*(k1**2 - k2**2 + k3**2)**4))/(2464*k1**4*k3**4), (8945*(48*k1**4*k3**4 - 120*k1**2*k3**2*(k1**2 - k2**2 + k3**2)**2 + 35*(k1**2 - k2**2 + k3**2)**4))/(1153152*k1**4*k3**4)], [(5*(15*k1**10 + 35*(k2**2 - k3**2)**4*(k2**2 + 2*k3**2) - k1**8*(25*k2**2 + 6*k3**2) + k1**6*(-50*k2**4 - 8*k2**2*k3**2 + 2*k3**4) - 5*k1**2*(k2**2 - k3**2)**2*(25*k2**4 + 26*k2**2*k3**2 + 21*k3**4) + 6*k1**4*(25*k2**6 - 6*k2**4*k3**2 + k2**2*k3**4 + 4*k3**6)))/(2464*k1**4*k2**2*k3**4), (15*(1575*k1**12 - 30*k1**10*(315*k2**2 + 67*k3**2) + 35*(k2**2 - k3**2)**4*(45*k2**4 + 46*k2**2*k3**2 + 181*k3**4) + k1**8*(23625*k2**4 + 3350*k2**2*k3**2 + 801*k3**4) + k1**6*(-31500*k2**6 + 6700*k2**4*k3**2 + 1068*k2**2*k3**4 + 628*k3**6) - 10*k1**2*(k2**2 - k3**2)**2*(945*k2**6 + 215*k2**4*k3**2 + 1087*k2**2*k3**4 + 1017*k3**6) + 3*k1**4*(7875*k2**8 - 6700*k2**6*k3**2 + 1602*k2**4*k3**4 + 628*k2**2*k3**6 + 947*k3**8)))/(512512*k1**4*k2**2*k3**6), (5*(42525*k1**12 - 30*k1**10*(8505*k2**2 + 1669*k3**2) + 35*(k2**2 - k3**2)**4*(1215*k2**4 + 1522*k2**2*k3**2 + 2199*k3**4) + k1**8*(637875*k2**4 + 83450*k2**2*k3**2 + 10203*k3**4) + k1**6*(-850500*k2**6 + 166900*k2**4*k3**2 + 13604*k2**2*k3**4 + 4524*k3**6) - 10*k1**2*(k2**2 - k3**2)**2*(25515*k2**6 + 9305*k2**4*k3**2 + 13501*k2**2*k3**4 + 10911*k3**6) + 3*k1**4*(212625*k2**8 - 166900*k2**6*k3**2 + 20406*k2**4*k3**4 + 4524*k2**2*k3**6 + 8321*k3**8)))/(4612608*k1**4*k2**2*k3**6)], 
    [(5*(8505*k1**12 - 30*k1**10*(729*k2**2 + 469*k3**2) + 35*(k2**2 - k3**2)**4*(243*k2**4 + 570*k2**2*k3**2 + 2765*k3**4) + 5*k1**8*(2187*k2**4 + 2010*k2**2*k3**2 + 13601*k3**4) + 20*k1**6*(243*k2**6 + 201*k2**4*k3**2 + 1943*k2**2*k3**4 - 15071*k3**6) - 10*k1**2*(k2**2 - k3**2)**2*(2187*k2**6 + 3369*k2**4*k3**2 + 665*k2**2*k3**4 + 36715*k3**6) + 3*k1**4*(3645*k2**8 + 1340*k2**6*k3**2 + 11658*k2**4*k3**4 - 129180*k2**2*k3**6 + 169785*k3**8)))/(2306304*k1**4*k2**4*k3**4), (5*(4725*k1**14 - 945*k1**12*(25*k2**2 + 11*k3**2) + 45*k1**10*(945*k2**4 + 594*k2**2*k3**2 + 329*k3**4) - 5*k1**8*(4725*k2**6 + 2673*k2**4*k3**2 + 2115*k2**2*k3**4 - 581*k3**6) + 35*(k2**2 - k3**2)**4*(135*k2**6 + 243*k2**4*k3**2 + 585*k2**2*k3**4 + 1505*k3**6) - 5*k1**6*(4725*k2**8 + 1188*k2**6*k3**2 + 846*k2**4*k3**4 - 332*k2**2*k3**6 + 23429*k3**8) - 5*k1**2*(k2**2 - k3**2)**2*(4725*k2**8 + 4104*k2**6*k3**2 + 5598*k2**4*k3**4 + 6760*k2**2*k3**6 + 38045*k3**8) + 3*k1**4*(14175*k2**10 - 4455*k2**8*k3**2 - 1410*k2**6*k3**4 + 498*k2**4*k3**6 - 50205*k2**2*k3**8 + 80885*k3**10)))/(2306304*k1**4*k2**4*k3**6), (5*(900375*k1**16 - 7000*k1**14*(1029*k2**2 + 419*k3**2) + 140*k1**12*(180075*k2**4 + 104750*k2**2*k3**2 + 26413*k3**4) - 120*k1**10*(420175*k2**6 + 219975*k2**4*k3**2 + 79239*k2**2*k3**4 + 17479*k3**6) + 35*(k2**2 - k3**2)**4*(25725*k2**8 + 19100*k2**6*k3**2 + 27702*k2**4*k3**4 + 39180*k2**2*k3**6 + 94885*k3**8) + 10*k1**8*(6302625*k2**8 + 1466500*k2**6*k3**2 + 475434*k2**4*k3**4 + 149820*k2**2*k3**6 + 187957*k3**8) - 40*k1**6*(1260525*k2**10 - 366625*k2**8*k3**2 - 52826*k2**6*k3**4 - 14982*k2**4*k3**6 - 26851*k2**2*k3**8 + 206647*k3**10) - 40*k1**2*(k2**2 - k3**2)**2*(180075*k2**10 - 6475*k2**8*k3**2 + 44692*k2**6*k3**4 + 58404*k2**4*k3**6 + 45265*k2**2*k3**8 + 297815*k3**10) + 12*k1**4*(2100875*k2**12 - 2199750*k2**10*k3**2 + 396195*k2**8*k3**4 + 49940*k2**6*k3**6 + 80553*k2**4*k3**8 - 885630*k2**2*k3**10 + 1284185*k3**12)))/(209104896*k1**4*k2**4*k3**8)]]]]
], dtype=object)
    broadcasted = [np.broadcast_to(np.asarray(entry), k1.shape) for entry in entries.flat]
    return np.stack(broadcasted).reshape(entries.shape + k1.shape)

def get_cov_gauss(kk, dk, ipk_lin, b1, f1, Vs=3.e9, nbar=3.e-4, n_mult=3): 
    """Gaussian covariance of the Kaiser P_ell (ell = 0, ..., 2(n_mult - 1)) in bins of width dk: (n_mult Nk, n_mult Nk), multipole-major, diagonal in k."""
    # dk = np.concatenate((kk[1:]-kk[:-1], np.array([kk[-1]-kk[-2]]))) # this is true for k >> kf
    Nmode = 4 * np.pi * kk**2 * dk * (Vs / (2*np.pi)**3)
    mu_arr = np.linspace(0., 1., 200)
    k_mesh, mu_mesh = np.meshgrid(kk, mu_arr, indexing='ij')
    legendre_mesh = np.array([legendre(2*l)(mu_mesh) for l in range(3)])
    legendre_ell_mesh = np.array([(2*(2*l)+1)*legendre(2*l)(mu_mesh) for l in range(3)])
    pkmu_mesh = (b1 + f1 * mu_mesh**2)**2 * ipk_lin(k_mesh)
    integrand_mu_mesh = np.einsum('k,km,lkm,pkm->lpkm', 1./Nmode, (pkmu_mesh + 1/nbar)**2, legendre_ell_mesh, legendre_ell_mesh)
    cov_diagonal = 2 * trapz(integrand_mu_mesh, x=mu_arr, axis=-1)
    return np.block([[np.diag(cov_diagonal[i,j]) for i in range(n_mult)] for j in range(n_mult)]) 

def _ppp_symmetry(k1k2k3, rtol=1e-6):
    """Symmetry factor of the thin-shell Gaussian Bk variance: 6 (equilateral), 2 (isosceles), 1, from sides equal to rtol in any order (exact equality on
    effective sides missed them through round-off). The thin-shell formula underestimates flattened bins (by ~40% against get_cov_bk_legendre): use that one there."""
    k = np.sort(np.asarray(k1k2k3, dtype=float), axis=0)
    t12, t23 = np.isclose(k[0], k[1], rtol=rtol, atol=0), np.isclose(k[1], k[2], rtol=rtol, atol=0)
    return np.where(t12 & t23, 6., np.where(t12 | t23, 2., 1.))

def get_cov_b_PPP(k1k2k3, dk, ipklin, b1, f1, Vs=3.1e3**3, nbar=3.e-4):
    """Thin-shell, diagonal Gaussian variance of B0 (Kaiser monopole legs + 1/nbar) on the triangles k1k2k3 (3, Nt): (Nt, Nt)."""
    k1, k2, k3 = k1k2k3
    s123 = _ppp_symmetry(k1k2k3)
    # N123 = 8*np.pi**2 * k1 * k2 * k3 * dk**3 / ( (2*np.pi)**3 / Vs)**2
    cov_diagonal = (2*np.pi)**3 * np.pi * s123 / (k1 * k2 * k3 * dk**3 * Vs)
    kaiser0 = b1**2 + 2. * b1 * f1 / 3. + f1**2 / 5.
    plink1 = kaiser0 * ipklin(k1)
    plink2 = kaiser0 * ipklin(k2)
    plink3 = kaiser0 * ipklin(k3)
    cov_diagonal *= (plink1 + 1/nbar) * (plink2 + 1/nbar) * (plink3 + 1/nbar)
    return np.diag(cov_diagonal)

def get_cov_b_PPP_full(k1k2k3, dk, ipklin, b1, f1, Vs=3.1e3**3, nbar=3.e-4):
    """Thin-shell Gaussian covariance of (B0, Q3), the quadrupole along the third side as given, with the Kaiser multipoles of the legs (coupling Imat):
    (2 Nt, 2 Nt), multipole-major, diagonal in triangles."""
    k1, k2, k3 = k1k2k3
    s123 = _ppp_symmetry(k1k2k3)
    # N123 = 8*np.pi**2 * k1 * k2 * k3 * dk**3 / ( (2*np.pi)**3 / Vs)**2
    cov_diagonal = (2*np.pi)**3 * np.pi * s123 / (k1 * k2 * k3 * dk**3 * Vs)
    kaiserl = np.array([b1**2 + 2. * b1 * f1 / 3. + f1**2 / 5., 4. * b1 * f1 / 3. + 4. * f1**2 / 7., 8. * f1**2 / 35.])
    plink1 = np.einsum('l,k->lk', kaiserl, ipklin(k1))
    plink2 = np.einsum('l,k->lk', kaiserl, ipklin(k2))
    plink3 = np.einsum('l,k->lk', kaiserl, ipklin(k3))
    plink1[0] += 1/nbar
    plink2[0] += 1/nbar
    plink3[0] += 1/nbar
    Imatk1k2k3 = Imat(k1, k2, k3)
    cov_blocks = np.einsum('k,lk,mk,nk,LJlmnk->LJk', cov_diagonal, plink1, plink2, plink3, Imatk1k2k3)
    n_mult = cov_blocks.shape[0]
    return np.block([[np.diag(cov_blocks[i, j]) for i in range(n_mult)] for j in range(n_mult)])

def get_cov_b_(k1k2k3, dk, ipklin, b1, f1, Vs=3.1e3**3, nbar=3.e-4):
    """Same as get_cov_b_PPP."""
    k1, k2, k3 = k1k2k3
    s123 = _ppp_symmetry(k1k2k3)
    # N123 = 8*np.pi**2 * k1 * k2 * k3 * dk**3 / ( (2*np.pi)**3 / Vs)**2
    cov_diagonal = (2*np.pi)**3 * np.pi * s123 / (k1 * k2 * k3 * dk**3 * Vs)
    kaiser0 = b1**2 + 2. * b1 * f1 / 3. + f1**2 / 5.
    plink1 = kaiser0 * ipklin(k1)
    plink2 = kaiser0 * ipklin(k2)
    plink3 = kaiser0 * ipklin(k3)
    cov_diagonal *= (plink1 + 1/nbar) * (plink2 + 1/nbar) * (plink3 + 1/nbar)
    return np.diag(cov_diagonal)

def get_cov_tSH(k12, dk, ipklin, b1, f1, Vs=3.1e3**3, nbar=3.e-4):
    """Thin-shell, diagonal approximation of the B000 variance on the (k1, k2) grid (var[i, j] for the pair (k1_i, k2_j)); 5-35% low at dk = 0.01 and without shared-leg covariance: use get_cov_tSH_gauss."""
    k1, k2 = k12
    k1vol = Vs * k1**2 * dk / (2*np.pi**2)
    k2vol = Vs * k2**2 * dk / (2*np.pi**2)
    kaiser0 = b1**2 + 2. * b1 * f1 / 3. + f1**2 / 5.
    P1 = kaiser0 * ipklin(k1) + 1/nbar
    P2 = kaiser0 * ipklin(k2)+ 1/nbar
    mu = np.linspace(-1, 1, 256)
    k1g, k2g, mu3 = np.meshgrid(k1, k2, mu, indexing="ij")
    q = np.sqrt(k1g**2 + k2g**2 + 2.0 * k1g * k2g * mu3)
    P0_q = kaiser0 * ipklin(q) + 1/nbar
    I = 0.5 * trapz(P0_q, x=mu, axis=2)
    cov = Vs / (k1vol[:, None] * k2vol[None, :]) * P1[:, None] * P2[None, :] * I
    cov[np.diag_indices_from(cov)] *= 2
    return cov


### Gaussian bispectrum covariances on finite bins: mode counts and line-of-sight averages integrated with the closure-split quadrature of the triangle bins

from itertools import permutations, product
from numpy.polynomial.legendre import leggauss

def _legendre_moments(k1, k2, k3, ipklin, b1, f1, nbar, nnu=10, nphi=24):
    """Line-of-sight average of w_p w_r prod_i (P_s(k_i, mu_i) + 1/nbar), w = (1, 5 L2(mu_1), 5 L2(mu_2), 5 L2(mu_3)): (..., 4, 4); exact for the Kaiser integrand (degree 16 in the mu_i)."""
    pk = [np.asarray(ipklin(k), dtype=float)[..., None, None] for k in (k1, k2, k3)]
    nu, w = leggauss(nnu)
    phi = 2*np.pi*np.arange(nphi)/nphi
    cos12 = np.clip((k3**2 - k1**2 - k2**2)/(2*k1*k2), -1, 1)[..., None, None]
    mu1 = nu[:, None] + 0*phi
    mu2 = cos12*mu1 + np.sqrt(1 - cos12**2)*np.sqrt(1 - nu[:, None]**2)*np.cos(phi)
    mu3 = -(k1[..., None, None]*mu1 + k2[..., None, None]*mu2)/k3[..., None, None]
    ppp = np.prod([(b1 + f1*m**2)**2*p + 1/nbar for m, p in zip((mu1, mu2, mu3), pk)], axis=0)
    wl = [np.ones_like(mu2)] + [2.5*(3*m**2 - 1) + 0*mu2 for m in (mu1, mu2, mu3)]
    return np.einsum('p...ij,r...ij,...ij,i->...pr', np.array(wl), np.array(wl), ppp, w)/(2*nphi)

def _triangle_bin_nodes(lo, hi, Vs, nk, nmu):
    """Per triangle bin [lo, hi] (3, nt): nodes k (3, n) and mode-count weights (Vs^2/8pi^4) k1 k2 k3 dk1 dk2 dk3 (n,)."""
    from pybird.bk_projection import precompute_geometry_k123
    pre = precompute_geometry_k123(None, None, nk, nmu, lo=lo, hi=hi)
    k = np.array([pre["k1"], pre["k2"], np.sqrt(np.maximum(pre["k1"]**2 + pre["k2"]**2 + 2*pre["k1"]*pre["k2"]*pre["mu"], 0.))])
    om = Vs**2/(8*np.pi**4)*pre["M"]*pre["W"]
    return [(k[:, a:b], om[a:b]) for a, b in zip(pre["offsets"][:-1], pre["offsets"][1:])]

_IX = {p: [0] + [1 + i for i in p] for p in permutations(range(3))} # (B0, Q1, Q2, Q3) components with the legs permuted by p

def get_cov_bk_legendre(k123, dk, ipklin, b1, f1, Vs=3.1e3**3, nbar=3.e-4, nk=6, nmu=6):
    """Gaussian covariance of the binned (B0, Q1, Q2, Q3) of each triangle bin k123 (3, nt) +- dk/2, legs labelled as given: (nt, 4, 4) blocks (block-diagonal in triangles)."""
    k123 = np.asarray(k123, dtype=float)
    lo, hi = np.maximum(k123 - dk/2, 0.), k123 + dk/2
    cov = []
    for t, (k, om) in enumerate(_triangle_bin_nodes(lo, hi, Vs, nk, nmu)):
        G, nt = _legendre_moments(*k, ipklin, b1, f1, nbar), om.sum()
        stab = [p for p in _IX if np.allclose(k123[list(p), t], k123[:, t])] # leg permutations that leave the bin unchanged
        cov.append(Vs/nt**2*sum(np.einsum('n,npr->pr', om, G[:, :, _IX[p]]) for p in stab))
    return np.array(cov)

def _legendre_moments_poly(k1, k2, k3, ipklin, nbar, nnu=10, nphi=24):
    """_legendre_moments as a polynomial in (b1, f): {(i, j): (n, 4, 4)}, G = sum_ij b1^i f^j G_ij (each leg: P_s + 1/nbar = (b1^2 P + 1/nbar) + 2 b1 f P mu^2 + f^2 P mu^4)."""
    nu, w = leggauss(nnu); phi = 2*np.pi*np.arange(nphi)/nphi
    c12 = np.clip((k3**2 - k1**2 - k2**2)/(2*k1*k2), -1, 1)[:, None, None]
    mu1 = np.broadcast_to(nu[:, None] + 0*phi, (len(k1), nnu, nphi)); mu2 = c12*mu1 + np.sqrt(1 - c12**2)*np.sqrt(1 - nu[:, None]**2)*np.cos(phi); mu3 = -(k1[:, None, None]*mu1 + k2[:, None, None]*mu2)/k3[:, None, None]
    wl = np.array([np.ones_like(mu2)] + [2.5*(3*m**2 - 1) for m in (mu1, mu2, mu3)])
    M = np.einsum('pnij,rnij,anij,i->anpr', wl, wl, np.array([mu1**(2*a)*mu2**(2*b)*mu3**(2*c) for a in range(3) for b in range(3) for c in range(3)]), w)/(2*nphi) # (27, n, 4, 4)
    legs = [[[((2, 0), p), ((0, 0), 1/nbar + 0*p)], [((1, 1), 2*p)], [((0, 2), p)]] for p in (np.asarray(ipklin(q), dtype=float) for q in (k1, k2, k3))] # per leg, per power of mu^2
    G = {}
    for abc, (a, b, c) in enumerate((a, b, c) for a in range(3) for b in range(3) for c in range(3)):
        for (e1, x1), (e2, x2), (e3, x3) in product(legs[0][a], legs[1][b], legs[2][c]):
            ij = (e1[0] + e2[0] + e3[0], e1[1] + e2[1] + e3[1]); G[ij] = G.get(ij, 0.) + (x1*x2*x3)[:, None, None]*M[abc]
    return G

def get_cov_bk_legendre_poly(k123, dk, ipklin, Vs=3.1e3**3, nbar=3.e-4, nk=6, nmu=6):
    """get_cov_bk_legendre as a polynomial in (b1, f) at fixed P: {(i, j): (nt, 4, 4)}, cov = sum_ij b1^i f^j G_ij."""
    k123 = np.asarray(k123, dtype=float); G = {}
    for t, (k, om) in enumerate(_triangle_bin_nodes(np.maximum(k123 - dk/2, 0.), k123 + dk/2, Vs, nk, nmu)):
        stab = [p for p in _IX if np.allclose(k123[list(p), t], k123[:, t])] # leg permutations that leave the bin unchanged
        for ij, g in _legendre_moments_poly(*k, ipklin, nbar).items(): G.setdefault(ij, np.zeros((k123.shape[1], 4, 4)))[t] = Vs/om.sum()**2*sum(np.einsum('n,npr->pr', om, g[:, :, _IX[p]]) for p in stab)
    return G

def tSH_kernel(k1, k2, k3, l1l2L):
    """Legendre (B0, Q1, Q2, Q3) -> B_{l1 l2 L} weight per unit dmu12/2 at the triangle (k1, k2, k3), L in {0, 2}: (Nmult, 4, ...); get_mat_leg_to_tSH = (w/2) K on its mu nodes."""
    from pybird.bk_projection import wigner3j, sph_harm
    from pybird.bk_harmonics import legendre_to_sh_matrix
    k1, k2, k3 = np.broadcast_arrays(*(np.asarray(k, dtype=float) for k in (k1, k2, k3)))
    theta = np.arccos(np.clip((k3**2 - k1**2 - k2**2)/(2*k1*k2), -1, 1))
    R, LM = np.asarray(legendre_to_sh_matrix(np.stack([k1, k2, k3]))), {(0, 0): 0, (2, 0): 1, (2, 1): 2, (2, 2): 3} # R rows (00, 20, 21, 22)
    K = np.zeros((len(l1l2L), 4) + k1.shape)
    for i, m in enumerate(l1l2L):
        l1, l2, L = m['l1'], m['l2'], m['L']
        if L not in (0, 2) or (l1 + l2 + L) % 2: raise ValueError("only L in {0, 2} with l1 + l2 + L even are spanned by (B0, Q1, Q2, Q3)")
        fac = wigner3j(l1, l2, L, 0, 0, 0)*(2*l1 + 1)*np.sqrt(4*np.pi*(2*l2 + 1))
        for M in range(min(l2, L) + 1): K[i] += fac*wigner3j(l1, l2, L, 0, -M, M)*(2. if M else 1.)*np.real(np.conj(sph_harm(l2, -M, theta, 0.)))*R[LM[(L, M)]]
    return K

def get_cov_tSH_gauss(k12, dk, ipklin, b1, f1, l1l2L=[{'l1': 0, 'l2': 0, 'L': 0}], Vs=3.1e3**3, nbar=3.e-4, nk=6, nmu=6, rotated=False):
    """
    Gaussian covariance of the binned tripoSH multipoles B_{l1 l2 L} (L in {0, 2}) on the pairs k12 (2, npair) +- dk/2 (common grid of width dk), multipole-major data vector.
    The six Wick contractions are summed over every triangle bin (third leg on the same grid, down to k = 0), with the tripoSH weight at each node.
    rotated=True also returns the projection of the per-triangle-bin (B0, Q1, Q2, Q3) covariance with the bin-averaged weight: exact for B000, B202, B022 only.
    On equal-leg pairs B_{l1 l2 L} = B_{l2 l1 L} (the same estimator): keep one of them, or the matrix is singular.
    """
    pairs = np.sort(np.asarray(k12, dtype=float).T, axis=1)
    lo0 = pairs.min() - dk/2; lo0 -= dk*np.floor(lo0/dk + 1e-9)
    edges = lo0 + dk*np.arange(int(np.ceil((2*(pairs.max() + dk/2) - lo0)/dk)) + 1)
    if edges[0] > 1e-9*dk: edges = np.r_[0., edges]
    ids = np.searchsorted(edges, pairs, side='right') - 1
    lookup = {tuple(p): i for i, p in enumerate(ids)}
    norm = np.prod((Vs*(edges[1:]**3 - edges[:-1]**3)/(6*np.pi**2))[ids], axis=1)
    tri = sorted({tuple(sorted((a, b, c))) for a, b in ids for c in range(len(edges) - 1) if edges[c] < edges[a+1] + edges[b+1] - 1e-9*dk and edges[c+1] > max(0., edges[b] - edges[a+1]) + 1e-9*dk}) # closing triangles of nonzero measure
    nX, nP = len(l1l2L), len(pairs)
    D, R = np.zeros((nX, nP, nX, nP)), np.zeros((nX, nP, nX, nP))
    nodes = _triangle_bin_nodes(edges[np.array(tri).T], edges[np.array(tri).T + 1], Vs, nk, nmu)
    for abc, (k, om) in zip(tri, nodes):
        G, nt = _legendre_moments(*k, ipklin, b1, f1, nbar), om.sum()
        pair = {p: lookup.get((abc[p[0]], abc[p[1]])) for p in _IX}
        K = {p: tSH_kernel(*k[list(p)], l1l2L) for p in _IX if pair[p] is not None} # (nX, 4, n)
        reps = {}
        for p in _IX:
            if pair[p] is not None: reps.setdefault(pair[p], p) # one leg labelling per observed pair
        for i, p in reps.items():
            for s in K: D[:, i, :, pair[s]] += Vs/(norm[i]*norm[pair[s]])*np.einsum('n,xpn,npr,yrn->xy', om, K[p], G[:, _IX[p]][:, :, _IX[s]], K[s])
        if rotated:
            C = Vs/nt**2*sum(np.einsum('n,npr->pr', om, G[:, :, _IX[s]]) for s in _IX if tuple(abc[i] for i in s) == abc)
            T = {i: np.zeros((nX, 4)) for i in reps}
            for i, p in reps.items(): T[i][:, _IX[p]] = np.einsum('n,xpn->xp', om, K[p])/norm[i]
            for i in T:
                for j in T: R[:, i, :, j] += T[i] @ C @ T[j].T
    D = D.reshape(nX*nP, nX*nP); D = 0.5*(D + D.T)
    return (D, R.reshape(nX*nP, nX*nP)) if rotated else D

def get_cov_tSH_gauss_poly(k12, dk, ipklin, l1l2L=[{'l1': 0, 'l2': 0, 'L': 0}], Vs=3.1e3**3, nbar=3.e-4, nk=6, nmu=6):
    """get_cov_tSH_gauss as a polynomial in (b1, f) at fixed P: {(i, j): (nX*npair, nX*npair)}, cov = sum_ij b1^i f^j G_ij."""
    pairs = np.sort(np.asarray(k12, dtype=float).T, axis=1)
    lo0 = pairs.min() - dk/2; lo0 -= dk*np.floor(lo0/dk + 1e-9)
    edges = lo0 + dk*np.arange(int(np.ceil((2*(pairs.max() + dk/2) - lo0)/dk)) + 1)
    if edges[0] > 1e-9*dk: edges = np.r_[0., edges]
    ids = np.searchsorted(edges, pairs, side='right') - 1
    lookup = {tuple(p): i for i, p in enumerate(ids)}
    norm = np.prod((Vs*(edges[1:]**3 - edges[:-1]**3)/(6*np.pi**2))[ids], axis=1)
    tri = sorted({tuple(sorted((a, b, c))) for a, b in ids for c in range(len(edges) - 1) if edges[c] < edges[a+1] + edges[b+1] - 1e-9*dk and edges[c+1] > max(0., edges[b] - edges[a+1]) + 1e-9*dk})
    nX, nP, D = len(l1l2L), len(pairs), {}
    for abc, (k, om) in zip(tri, _triangle_bin_nodes(edges[np.array(tri).T], edges[np.array(tri).T + 1], Vs, nk, nmu)):
        Gp = _legendre_moments_poly(*k, ipklin, nbar)
        pair = {p: lookup.get((abc[p[0]], abc[p[1]])) for p in _IX}
        K = {p: tSH_kernel(*k[list(p)], l1l2L) for p in _IX if pair[p] is not None}
        reps = {}
        for p in _IX:
            if pair[p] is not None: reps.setdefault(pair[p], p)
        for ij, G in Gp.items():
            Dij = D.setdefault(ij, np.zeros((nX, nP, nX, nP)))
            for i, p in reps.items():
                for s in K: Dij[:, i, :, pair[s]] += Vs/(norm[i]*norm[pair[s]])*np.einsum('n,xpn,npr,yrn->xy', om, K[p], G[:, _IX[p]][:, :, _IX[s]], K[s])
    return {ij: 0.5*(d.reshape(nX*nP, nX*nP) + d.reshape(nX*nP, nX*nP).T) for ij, d in D.items()}
