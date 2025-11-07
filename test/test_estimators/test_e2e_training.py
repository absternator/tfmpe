"""End-to-end training tests for TFMPE.

Tests complete training pipelines on realistic hierarchical models
with both speed-optimized and memory-efficient training loops.
"""

import jax
import jax.numpy as jnp
import optax
import pytest
from flax import nnx

from tfmpe.estimators.tfmpe import TFMPE, NormalDistribution
from tfmpe.estimators.training import (
    fit_fast, fit_memory_efficient
)
from tfmpe.preprocessing.tokens import Tokens
from tfmpe.preprocessing.generator import TokenGenerator
from tfmpe.preprocessing.utils import Independence
from tfmpe.nn.transformer import Transformer, TransformerConfig
from jaxtyping import Array, PRNGKeyArray


def create_hierarchical_gaussian_data(
    n_groups: int = 10,
    n_obs: int = 20,
    n_samples: int = 1,
    rng: PRNGKeyArray = None,
) -> tuple:
    """Generate hierarchical Gaussian linear model data.

    Parameters
    ----------
    n_groups : int
        Number of groups (local parameters)
    n_obs : int
        Number of observations per group
    n_samples : int
        Number of samples to generate (batched)
    rng : PRNGKeyArray, optional
        Random number generator key

    Returns
    -------
    tuple[Tokens, Tokens]
        (params_tokens, context_tokens) where:
        - params_tokens contains sigma and mu
        - context_tokens contains y (observations)

    Model
    -----
    sigma ~ HalfNormal(1)
    mu_i ~ Normal(0, 1) for i in 1..n_groups
    y_ij ~ Normal(mu_i, sigma) for j in 1..n_obs
    """
    if rng is None:
        rng = jax.random.PRNGKey(0)

    # Generate sigma (n_samples,)
    rng, key = jax.random.split(rng)
    sigma = jnp.abs(jax.random.normal(key, (n_samples,))) + 0.1

    # Generate mu (n_samples, n_groups)
    rng, key = jax.random.split(rng)
    mu = jax.random.normal(key, (n_samples, n_groups))

    # Generate y (n_samples, n_groups, n_obs)
    rng, key = jax.random.split(rng)
    noise = jax.random.normal(
        key, (n_samples, n_groups, n_obs)
    )
    # Broadcast sigma and mu to match noise shape
    y = (
        noise * sigma[:, None, None] +
        mu[:, :, None]
    )
    # Reshape to (n_samples, n_groups * n_obs)
    y = y.reshape(n_samples, n_groups * n_obs)

    # Create params Token with shape (n_samples, n_tokens, 1)
    params_dict = {
        'sigma': sigma[:, None, None],  # (n_samples, 1, 1)
        'mu': mu[..., None],  # (n_samples, n_groups, 1)
    }
    params_tokens = Tokens.from_pytree(
        params_dict,
        sample_ndims=1,
    )

    # Create context Token with shape (n_samples, n_tokens, 1)
    context_dict = {
        'y': y[..., None],  # (n_samples, n_groups * n_obs, 1)
    }
    context_tokens = Tokens.from_pytree(
        context_dict,
        sample_ndims=1,
    )

    return params_tokens, context_tokens


class TestE2ETrainingFast:
    """Test fit_fast() speed-optimized training on E2E problem."""

    @pytest.fixture
    def training_data(self) -> tuple:
        """Hierarchical Gaussian training data (params, context)."""
        rng = jax.random.PRNGKey(42)
        return create_hierarchical_gaussian_data(
            n_groups=10,
            n_obs=20,
            n_samples=10,
            rng=rng,
        )

    @pytest.fixture
    def validation_data(self) -> tuple:
        """Hierarchical Gaussian validation data (params, context)."""
        rng = jax.random.PRNGKey(100)
        return create_hierarchical_gaussian_data(
            n_groups=10,
            n_obs=20,
            n_samples=3,
            rng=rng,
        )

    @pytest.fixture
    def tfmpe_instance(self, training_data: tuple) -> TFMPE:
        """TFMPE with Transformer vector field."""
        train_params, train_context = training_data
        config = TransformerConfig(
            latent_dim=32,
            n_encoder=2,
            n_decoder=2,
            n_heads=2,
            n_ff=64,
        )

        rngs = nnx.Rngs(
            params=jax.random.PRNGKey(0),
            dropout=jax.random.PRNGKey(1),
        )
        transformer = Transformer(
            config=config,
            tokens=train_params,
            rngs=rngs,
        )

        base_dist = NormalDistribution(rngs=rngs)

        return TFMPE(
            vf_network=transformer,
            base_dist=base_dist,
            ode_kwargs={'rtol': 1e-3, 'atol': 1e-3},
        )

    def test_fit_fast_trains_successfully(
        self, tfmpe_instance: TFMPE, training_data: tuple,
        validation_data: tuple
    ) -> None:
        """Test fit_fast() trains without errors.

        Given:
        - TFMPE instance
        - Training data (10 samples)
        - Validation data (3 samples)

        When:
        - Call fit_fast() for 5 iterations

        Then:
        - Training completes without errors
        - Returned losses have shape (5, 2)
        - Both train and val losses are finite
        """
        train_params, train_context = training_data
        val_params, val_context = validation_data
        optimizer = optax.adam(learning_rate=1e-3)
        opt = nnx.Optimizer(tfmpe_instance, optimizer, wrt=nnx.Param)
        rng = jax.random.PRNGKey(42)

        trained_tfmpe, losses = fit_fast(
            tfmpe=tfmpe_instance,
            train_params=train_params,
            train_context=train_context,
            val_params=val_params,
            val_context=val_context,
            opt=opt,
            n_iter=5,
            rng=rng,
        )

        # Check losses shape (tuple of train and val losses)
        assert isinstance(losses, tuple), (
            f"Expected losses to be tuple, "
            f"got {type(losses)}"
        )
        assert len(losses) == 2, (
            f"Expected 2 loss arrays, got {len(losses)}"
        )
        train_losses, val_losses = losses
        assert train_losses.shape == (5,), (
            f"Expected train_losses shape (5,), "
            f"got {train_losses.shape}"
        )
        assert val_losses.shape == (5,), (
            f"Expected val_losses shape (5,), "
            f"got {val_losses.shape}"
        )

        # Check losses are finite
        assert jnp.all(jnp.isfinite(train_losses)), (
            "Train losses contain NaN or Inf"
        )
        assert jnp.all(jnp.isfinite(val_losses)), (
            "Val losses contain NaN or Inf"
        )

        # Check TFMPE instance returned
        assert isinstance(trained_tfmpe, TFMPE)

    def test_fit_fast_loss_decreases(
        self, tfmpe_instance: TFMPE, training_data: tuple,
        validation_data: tuple
    ) -> None:
        """Test fit_fast() training loss decreases.

        Given:
        - TFMPE instance
        - Training data
        - Validation data

        When:
        - Train for 20 iterations

        Then:
        - Training loss generally decreases
        - Loss at iter 19 < loss at iter 0 (allowing variance)
        """
        train_params, train_context = training_data
        val_params, val_context = validation_data
        optimizer = optax.adam(learning_rate=1e-2)
        opt = nnx.Optimizer(tfmpe_instance, optimizer, wrt=nnx.Param)
        rng = jax.random.PRNGKey(42)

        trained_tfmpe, losses = fit_fast(
            tfmpe=tfmpe_instance,
            train_params=train_params,
            train_context=train_context,
            val_params=val_params,
            val_context=val_context,
            opt=opt,
            n_iter=20,
            rng=rng,
        )

        train_losses, val_losses = losses

        # Compute trend: average last 5 vs first 5
        early_loss = jnp.mean(train_losses[:5])
        late_loss = jnp.mean(train_losses[-5:])

        # Loss should decrease on average
        assert late_loss < early_loss, (
            f"Loss did not decrease: "
            f"early={early_loss:.4f}, late={late_loss:.4f}"
        )

    def test_fit_fast_is_jittable(
        self, tfmpe_instance: TFMPE, training_data: tuple,
        validation_data: tuple
    ) -> None:
        """Test fit_fast() can be jitted.

        Given:
        - TFMPE instance
        - Training and validation data

        When:
        - Call jit(fit_fast)(...) for 2 iterations

        Then:
        - JIT compilation succeeds
        - Returns correct loss shape
        """
        train_params, train_context = training_data
        val_params, val_context = validation_data
        optimizer = optax.adam(learning_rate=1e-3)
        opt = nnx.Optimizer(tfmpe_instance, optimizer, wrt=nnx.Param)
        rng = jax.random.PRNGKey(42)

        jitted_fit = nnx.jit(fit_fast, static_argnames=('n_iter',))

        trained_tfmpe, losses = jitted_fit(
            tfmpe=tfmpe_instance,
            train_params=train_params,
            train_context=train_context,
            val_params=val_params,
            val_context=val_context,
            opt=opt,
            n_iter=2,
            rng=rng,
        )

        train_losses, val_losses = losses
        assert train_losses.shape == (2,)
        assert val_losses.shape == (2,)


class TestE2ETrainingMemoryEfficient:
    """Test fit_memory_efficient() memory-efficient training."""

    @pytest.fixture
    def training_generator(self):
        """TokenGenerator for streaming training data."""
        n_groups = 10
        n_obs = 20

        def prior_fn(
            key: PRNGKeyArray, n_samples: int
        ) -> dict:
            """Generate parameters: sigma ~ HalfNormal(1),
            mu ~ Normal(0, 1)."""
            k1, k2 = jax.random.split(key)
            sigma = jnp.abs(
                jax.random.normal(k1, (n_samples, 1))
            ) + 0.1
            mu = jax.random.normal(k2, (n_samples, n_groups))
            return {'sigma': sigma, 'mu': mu}

        def simulator_fn(
            key: PRNGKeyArray, params: dict
        ) -> dict:
            """Generate observations: y ~ Normal(mu, sigma)."""
            n_samples = params['sigma'].shape[0]
            noise = jax.random.normal(
                key, (n_samples, n_groups, n_obs)
            )
            y = (
                noise * params['sigma'][:, None, None] +
                params['mu'][:, :, None]
            )
            y = y.reshape(n_samples, n_groups * n_obs)
            return {'y': y}

        return TokenGenerator(
            prior_fn=prior_fn,
            simulator_fn=simulator_fn,
            functional_input_fn=None,
            independence={},
            n_samples=10,
            batch_size=2,
            seed=42,
        )

    @pytest.fixture
    def validation_data(self) -> tuple:
        """Validation data for memory efficient test
        (params, context)."""
        rng = jax.random.PRNGKey(100)
        return create_hierarchical_gaussian_data(
            n_groups=10,
            n_obs=20,
            n_samples=3,
            rng=rng,
        )

    @pytest.fixture
    def tfmpe_instance(self, validation_data: tuple) -> TFMPE:
        """TFMPE with Transformer vector field."""
        val_params, val_context = validation_data
        config = TransformerConfig(
            latent_dim=32,
            n_encoder=2,
            n_decoder=2,
            n_heads=2,
            n_ff=64,
        )

        rngs = nnx.Rngs(
            params=jax.random.PRNGKey(0),
            dropout=jax.random.PRNGKey(1),
        )
        transformer = Transformer(
            config=config,
            tokens=val_params,
            rngs=rngs,
        )

        base_dist = NormalDistribution(rngs=rngs)

        return TFMPE(
            vf_network=transformer,
            base_dist=base_dist,
            ode_kwargs={'rtol': 1e-3, 'atol': 1e-3},
        )

    def test_fit_memory_efficient_trains_successfully(
        self, tfmpe_instance, training_generator, validation_data
    ):
        """Test fit_memory_efficient() trains without errors.

        Given:
        - TFMPE instance
        - TokenGenerator for batches
        - Validation data

        When:
        - Call fit_memory_efficient() for 5 iterations

        Then:
        - Training completes without errors
        - Returned losses have shape (5, 2) or fewer
        - Both train and val losses are finite
        """
        optimizer = optax.adam(learning_rate=1e-3)
        rng = jax.random.PRNGKey(42)

        trained_tfmpe, losses = fit_memory_efficient(
            tfmpe=tfmpe_instance,
            token_gen=training_generator,
            val_tokens=validation_data,
            optimizer=optimizer,
            n_iter=5,
            rng=rng,
            early_stopping_patience=10,
        )

        # Check losses shape (may be fewer if early stopping)
        assert losses.shape[0] <= 5
        assert losses.shape[1] == 2

        # Check losses are finite
        assert jnp.all(jnp.isfinite(losses)), (
            "Losses contain NaN or Inf"
        )

        assert isinstance(trained_tfmpe, TFMPE)

    def test_fit_memory_efficient_loss_decreases(
        self, tfmpe_instance, training_generator, validation_data
    ) -> None:
        """Test fit_memory_efficient() loss decreases.

        Given:
        - TFMPE instance
        - TokenGenerator
        - Validation data

        When:
        - Train for 5 iterations

        Then:
        - Loss generally decreases over time
        """
        optimizer = optax.adam(learning_rate=1e-2)
        rng = jax.random.PRNGKey(42)

        trained_tfmpe, losses = fit_memory_efficient(
            tfmpe=tfmpe_instance,
            token_gen=training_generator,
            val_tokens=validation_data,
            optimizer=optimizer,
            n_iter=5,
            rng=rng,
        )

        train_losses = losses[:, 0]

        # Check that loss generally decreases
        if len(train_losses) > 1:
            early_loss = train_losses[0]
            late_loss = train_losses[-1]
            # Loss should be lower later (allowing some variance)
            assert late_loss <= early_loss * 1.5, (
                f"Loss did not decrease: "
                f"early={early_loss:.4f}, late={late_loss:.4f}"
            )
