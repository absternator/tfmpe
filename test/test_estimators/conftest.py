"""Shared fixtures for estimator tests."""

import diffrax
import jax.numpy as jnp
import pytest

from tfmpe.preprocessing.tokens import Tokens
from tfmpe.preprocessing.utils import (
    Independence,
    SliceInfo,
)


def create_mock_tokens(data: jnp.ndarray) -> Tokens:
    """Create a mock Tokens object for testing.

    Parameters
    ----------
    data : Array
        Data array for the tokens

    Returns
    -------
    Tokens
        Mock Tokens object with minimal setup
    """
    return Tokens(
        data=data,
        labels=jnp.zeros(data.shape[1], dtype=jnp.int32),
        self_attention_mask=jnp.ones(
            (data.shape[1], data.shape[1])
        ),
        padding_mask=None,
        functional_inputs=None,
        slices={'x': SliceInfo(offset=0, event_shape=(), batch_shape=(
            data.shape[-1],))},
        label_map={'x': 0},
        key_order=['x'],
        independence=None,
    )


@pytest.fixture
def doubling_vf():
    """Vector field for doubling flow: f(context, params, t)
    -> Array.

    For testing, ignores context and applies log(2) · params.data.
    """
    def vf(context: Tokens, params: Tokens, t):
        return jnp.log(2.0) * params.data
    return vf


@pytest.fixture
def solver():
    """Diffrax ODE solver instance."""
    return diffrax.Dopri5()
