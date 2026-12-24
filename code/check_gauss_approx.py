import numpy as np
from scipy.special import ive
from scipy.stats import norm
import sys; sys.stdout.reconfigure(encoding='utf-8')

def _grid(lam, nsig=9.0, pad=80):
    x=2.0*lam
    hi=int(np.ceil(2.0*lam+nsig*np.sqrt(2.0*lam)+pad))
    k=np.arange(-hi,hi+1); g=ive(np.abs(k),x); return g/g.sum()

def hs_true(lam,eps):
    g=_grid(lam); gp=np.concatenate([[0.0],g[:-1]])
    return max(float(np.sum(np.maximum(0,g-np.exp(eps)*gp))),
               float(np.sum(np.maximum(0,gp-np.exp(eps)*g))))

def gauss_delta(lam,eps):
    s=np.sqrt(2.0*lam)
    return (norm.cdf(1/(2*s)-eps*s)-np.exp(eps)*norm.cdf(-1/(2*s)-eps*s))

def lam_from_gauss(eps,delta):
    # sigma_c = 1/(sqrt(2pi)(delta+eps/2)) approx -> refine numerically
    from scipy.optimize import brentq
    f=lambda s: gauss_delta(s*s/2.0,eps)-delta
    lo,hi=1e-3,1e12
    # s must be large; use log bisection
    a,b=np.log(1e-3),np.log(1e10)
    for _ in range(200):
        m=(a+b)/2
        if f(np.exp(m))>delta: a=m
        else: b=m
    return float(np.exp(b)**2/2.0)

print(f"{'lam':>10} {'eps':>6} {'HS_true':>14} {'Gauss':>14} {'ratio':>9}")
for lam in [1.0,2.0,5.5,20,100,1000,1e4,1e5]:
    for eps in [0.1,1.0]:
        t=hs_true(lam,eps); gg=gauss_delta(lam,eps)
        print(f'{lam:>10.1f} {eps:>6.2f} {t:>14.5e} {gg:>14.5e} {t/gg:>9.4f}')

print('\nlambda_min exact vs gauss-approx calibration:')
def lam_min_exact(eps,delta=1e-5):
    lo,hi=1e-3,2e5
    if hs_true(hi,eps)>delta: return float('nan')
    for _ in range(60):
        m=np.sqrt(lo*hi)
        if hs_true(m,eps)>delta: lo=m
        else: hi=m
    return hi
for eps in [0.05,0.1,0.5,1.0,2.5,0.001,5e-4,1e-4]:
    lg=lam_from_gauss(eps,1e-5)
    if eps>=0.05:
        le=lam_min_exact(eps)
        print(f'  eps={eps:<8} lam_exact={le:>12.2f} lam_gauss={lg:>12.2f} ratio={le/lg:.4f}')
    else:
        print(f'  eps={eps:<8} lam_exact=NA(tiny eps) lam_gauss={lg:>14.2f}')
