"""The JAX backend against the NumPy reference (data/reference.h5), with jit and derivatives of the core pieces (jax_checks/jax_reference.py)."""
import pytest


@pytest.mark.slow
@pytest.mark.jax
def test_jax_backend_matches_the_reference(run_check):
    run_check("jax_reference", timeout=300)
