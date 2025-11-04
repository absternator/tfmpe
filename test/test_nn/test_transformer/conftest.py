"""Shared fixtures for transformer tests."""

import jax.numpy as jnp
import pytest

from tfmpe.preprocessing import Tokens, Independence, Labeller


@pytest.fixture
def simple_labeller() -> Labeller:
    """Labeller for simple hierarchical structure."""
    return Labeller(label_map={'mu': 0, 'theta': 1, 'obs': 2})


@pytest.fixture
def context_tokens(simple_labeller: Labeller) -> Tokens:
    """Create context tokens with mu and obs."""
    pytree = {
        'mu': jnp.array([[1.0]]),
        'obs': jnp.array([[0.1], [0.2]]),
    }
    independence = Independence(
        local=['obs'],
        cross=[('mu', 'obs'), ('obs', 'mu')],
    )
    return Tokens.from_pytree(
        pytree,
        labeller=simple_labeller,
        independence=independence,
        sample_ndims=0,
        batch_ndims={'mu': 1, 'obs': 1},
    )


@pytest.fixture
def param_tokens(simple_labeller: Labeller) -> Tokens:
    """Create parameter tokens with theta."""
    pytree = {
        'theta': jnp.array([[2.0], [3.0]]),
    }
    independence = Independence(local=['theta'])
    return Tokens.from_pytree(
        pytree,
        labeller=simple_labeller,
        independence=independence,
        sample_ndims=0,
        batch_ndims={'theta': 1},
    )
