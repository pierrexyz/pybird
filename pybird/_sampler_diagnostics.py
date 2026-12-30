"""Sampler diagnostics; ESS refers to post-burn-in, unthinned draws."""
import numpy as np


def synchronize(value):
    """Wait until a JAX array is computed (block_until_ready); returns it."""
    if hasattr(value, 'block_until_ready'):
        value.block_until_ready()
    return value


def chain_ess(chain):
    """Autocorrelation ESS per parameter of a (draws, walkers, ndim) or (draws, ndim) chain (emcee's integrated time; walkers are not independent chains).

    Returns ess, ess_min, ess_reliable (the 50-tau length heuristic, not a convergence test), ess_kind and tau; undefined estimates are None.
    """
    from emcee.autocorr import integrated_time, AutocorrError
    result = dict(ess=None, ess_min=None, ess_reliable=False, ess_kind='autocorrelation')
    chain = np.asarray(chain)
    if chain.ndim == 2:
        chain = chain[:, None, :]
    if chain.ndim != 3 or chain.shape[0] < 4 or not np.isfinite(chain).all():
        return result
    if np.any(np.var(chain, axis=0) == 0):
        return result
    try:
        tau = integrated_time(chain, quiet=False)
        reliable = True
    except AutocorrError as error:
        tau, reliable = error.tau, False
    if not np.isfinite(tau).all() or np.any(tau <= 0):
        return result
    ess = np.minimum(chain.shape[0] * chain.shape[1] / tau, chain.shape[0] * chain.shape[1])
    result.update(ess=ess, ess_min=float(np.min(ess)), ess_reliable=reliable, tau=tau)
    return result


def split_rhat(chain):
    """Split-chain Gelman-Rubin R-hat per parameter of a (draws, chains, ndim) chain (each chain halved: 2 x chains sequences)"""
    chain = np.asarray(chain); S = chain.shape[0] // 2
    if S < 2: return None
    c = np.concatenate([chain[:S], chain[S:2 * S]], axis=1); W, B = c.var(0, ddof=1).mean(0), S * c.mean(0).var(0, ddof=1)
    return np.sqrt(((S - 1) / S * W + B / S) / W)


def efficiency(ess, seconds):
    """ESS per second, None when either is undefined."""
    return float(ess / seconds) if ess is not None and seconds is not None and seconds > 0 else None
