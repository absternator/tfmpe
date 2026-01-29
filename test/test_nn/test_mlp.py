"""Tests for MLP model."""

import jax.numpy as jnp
import pytest
from flax import nnx

from tfmpe.nn.mlp import MLP
from tfmpe.preprocessing import Tokens


@pytest.fixture
def simple_tokens() -> Tokens:
    """Create simple tokens with obs and theta."""
    data = {
        'obs': jnp.ones((1, 3, 2)),   # 3 obs tokens, value_dim=2
        'theta': jnp.ones((1, 2, 2))  # 2 param tokens
    }
    return Tokens.from_pytree(data, condition=['obs'], sample_ndims=1)


@pytest.fixture
def mlp(simple_tokens: Tokens) -> MLP:
    """Create MLP for testing."""
    rngs = nnx.Rngs(0)
    return MLP(n_ff=2, latent_dim=32, tokens=simple_tokens, rngs=rngs)


class TestMLPScalarTime:
    """Tests for MLP with scalar time (ODE solver case)."""

    def test_output_shape_scalar_time(
        self,
        mlp: MLP,
        simple_tokens: Tokens,
    ) -> None:
        """Test MLP output shape with scalar time.

        Given:
        - MLP initialized with tokens
        - Scalar time value (as passed by ODE solver)

        When:
        - Forward pass through MLP

        Then:
        - Output shape is (*sample_shape, n_target_tokens, value_dim)
        - All values are finite
        """
        time = jnp.array(0.5)
        output = mlp(simple_tokens, time)

        # n_target_tokens = 2 (theta), value_dim = 2
        expected_shape = (1, 2, 2)
        assert output.shape == expected_shape, (
            f"Expected shape {expected_shape}, got {output.shape}"
        )
        assert jnp.all(jnp.isfinite(output))


class TestMLPBatchedTime:
    """Tests for MLP with batched time."""

    def test_output_shape_batched_time(
        self,
        mlp: MLP,
    ) -> None:
        """Test MLP output shape with batched samples and time.

        Given:
        - MLP initialized with tokens
        - Batched tokens with sample_shape=(4,)
        - Batched time with shape (4,)

        When:
        - Forward pass through MLP

        Then:
        - Output shape is (4, n_target_tokens, value_dim)
        - All values are finite
        """
        batched_data = {
            'obs': jnp.ones((4, 3, 2)),
            'theta': jnp.ones((4, 2, 2))
        }
        batched_tokens = Tokens.from_pytree(
            batched_data, condition=['obs'], sample_ndims=1
        )
        batched_time = jnp.ones((4,)) * 0.5

        output = mlp(batched_tokens, batched_time)

        expected_shape = (4, 2, 2)
        assert output.shape == expected_shape, (
            f"Expected shape {expected_shape}, got {output.shape}"
        )
        assert jnp.all(jnp.isfinite(output))
