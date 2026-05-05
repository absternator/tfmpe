"""Shared fixtures for transformer tests."""

import jax.numpy as jnp
import pytest

from tfmpe.preprocessing import Tokens, Labeller


@pytest.fixture
def simple_labeller() -> Labeller:
    """Labeller for simple hierarchical structure."""
    return Labeller(label_map={'mu': 0, 'theta': 1, 'obs': 2})


@pytest.fixture
def simple_tokens(simple_labeller: Labeller) -> Tokens:
    """Create context tokens with mu and obs."""
    pytree = {
        'mu': jnp.array([[[1.0]]]),
        'obs': jnp.array([[[0.1], [0.2]]]),
        'theta': jnp.array([[[2.0], [3.0]]]),
    }
    return Tokens.from_pytree(
        pytree,
        labeller=simple_labeller,
        condition=['obs'],
        sample_ndims=1,
        batch_ndims={'mu': 1, 'obs': 1},
    )


@pytest.fixture
def large_tokens(simple_labeller: Labeller) -> Tokens:
    """Large tokens fixture with data.shape == (4900, 2002, 1).

    1999 obs tokens (conditioning) + 1 mu + 1 theta = 2001 (odd, padded to 2002).
    """
    n_samples = 4900
    pytree = {
        'mu': jnp.ones((n_samples, 1, 1)),
        'obs': jnp.ones((n_samples, 1999, 1)),
        'theta': jnp.ones((n_samples, 1, 1)),
    }
    return Tokens.from_pytree(
        pytree,
        labeller=simple_labeller,
        condition=['obs'],
        sample_ndims=1,
        batch_ndims={'mu': 1, 'obs': 1, 'theta': 1},
    )
