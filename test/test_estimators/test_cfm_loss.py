"""Unit tests for CFM loss function."""

import jax
import jax.numpy as jnp
import pytest

from tfmpe.estimators.tfmpe import TFMPE
from tfmpe.estimators.training import cfm_loss
from tfmpe.preprocessing.tokens import Tokens
from jaxtyping import Array, PRNGKeyArray


class TestCFMLoss:
    """Test CFM loss function."""

    @pytest.fixture
    def simple_vf(self):
        """Simple vector field for testing."""
        def vf(context: Tokens, params: Tokens,
               t: float) -> Array:
            return jnp.tanh(params.data / 10.0)
        return vf

    @pytest.fixture
    def tfmpe_instance(self, simple_vf):
        """TFMPE for loss testing."""
        base_dist = lambda rng, shape: (
            jax.random.normal(rng, shape)
        )
        base_log_prob = lambda x: jnp.sum(
            jax.scipy.stats.norm.logpdf(x)
        )

        return TFMPE(
            vf_network=simple_vf,
            base_dist_fn=base_dist,
            base_log_prob_fn=base_log_prob,
        )

    def test_cfm_loss_returns_scalar(
        self, tfmpe_instance: TFMPE
    ) -> None:
        """Test cfm_loss returns a scalar value.

        Given:
        - TFMPE instance
        - Theta (parameters) and context Tokens

        When:
        - Compute cfm_loss()

        Then:
        - Loss is a scalar (shape ())
        - Loss is finite
        """
        # Create simple data using from_pytree
        theta = Tokens.from_pytree(
            {'x': jax.random.normal(
                jax.random.PRNGKey(42), (1, 10)
            )},
            sample_ndims=0,
        )

        context = Tokens.from_pytree(
            {'x': jax.random.normal(
                jax.random.PRNGKey(43), (1, 5)
            )},
            sample_ndims=0,
        )

        # Sample random time
        t = jax.random.uniform(
            jax.random.PRNGKey(44), ()
        )
        rng = jax.random.PRNGKey(45)

        loss = cfm_loss(
            tfmpe=tfmpe_instance,
            theta=theta,
            context=context,
            time=t,
            rng=rng,
        )

        # Check scalar
        assert loss.shape == (), (
            f"Expected scalar loss, got shape {loss.shape}"
        )

        # Check finite
        assert jnp.isfinite(loss), (
            "Loss is not finite"
        )

    def test_cfm_loss_is_non_negative(
        self, tfmpe_instance: TFMPE
    ) -> None:
        """Test CFM loss is non-negative (MSE).

        Given:
        - TFMPE instance
        - Random theta and context data

        When:
        - Compute loss for multiple random times

        Then:
        - All losses are non-negative
        """
        theta = Tokens.from_pytree(
            {'x': jax.random.normal(
                jax.random.PRNGKey(42), (5, 10)
            )},
            sample_ndims=0,
        )

        context = Tokens.from_pytree(
            {'x': jax.random.normal(
                jax.random.PRNGKey(43), (5, 5)
            )},
            sample_ndims=0,
        )

        rng = jax.random.PRNGKey(45)
        times = jax.random.uniform(rng, (10,))

        for t in times:
            loss = cfm_loss(
                tfmpe=tfmpe_instance,
                theta=theta,
                context=context,
                time=t,
                rng=jax.random.fold_in(
                    rng, int(t * 1000)
                ),
            )
            assert loss >= 0, (
                f"Loss is negative: {loss}"
            )
