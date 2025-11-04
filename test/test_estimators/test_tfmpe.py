"""Integration tests for TFMPE class."""

import jax
import jax.numpy as jnp
from jax.scipy.stats import norm
import pytest

from tfmpe.estimators.tfmpe import TFMPE
from .conftest import create_mock_tokens


class TestTFMPESampling:
    """Test TFMPE sampling functionality."""

    @pytest.fixture
    def identity_vf(self):
        """Identity vector field for testing.

        f(context, params, t) = 0 (no change to state)
        """
        def vf(context, params, t):
            return jnp.zeros_like(params.data)
        return vf

    @pytest.fixture
    def simple_base_dist(self):
        """Standard normal base distribution sampler."""
        def sample(rng, shape):
            return jax.random.normal(rng, shape)
        return sample

    @pytest.fixture
    def simple_base_log_prob(self):
        """Standard normal base distribution log prob.

        Uses jax.scipy.stats.norm.logpdf.
        """
        def log_prob(x):
            return jnp.sum(norm.logpdf(x))
        return log_prob

    @pytest.fixture
    def tfmpe_identity(
        self, identity_vf, simple_base_dist,
        simple_base_log_prob, solver
    ):
        """TFMPE with identity vector field."""
        return TFMPE(
            vf_network=identity_vf,
            base_dist_fn=simple_base_dist,
            base_log_prob_fn=simple_base_log_prob,
            solver=solver,
            ode_kwargs={'rtol': 1e-5, 'atol': 1e-5},
        )

    def test_sample_posterior_single_sample(
        self, tfmpe_identity
    ):
        """Test sample_posterior returns correct shape.

        Given:
        - TFMPE instance
        - Context Token with (n_tokens=2, batch_size=1)
        - Params Token template with same structure
        - Single sample (one PRNG key)

        When:
        - Call sample_posterior()

        Then:
        - Output shape matches params shape
        - All values are finite
        """
        rng = jax.random.PRNGKey(42)
        context = create_mock_tokens(jnp.zeros((2, 1)))
        params = create_mock_tokens(jnp.zeros((2, 1)))

        samples = tfmpe_identity.sample_posterior(
            context=context,
            params=params,
            rng=rng,
        )

        # Check output is Tokens
        assert isinstance(samples, type(context))

        # Check shape matches input (single sample)
        assert samples.data.shape == context.data.shape

        # Check all values are finite
        assert jnp.all(jnp.isfinite(samples.data))

    def test_sample_posterior_preserves_token_metadata(
        self, tfmpe_identity
    ):
        """Test that sample_posterior preserves Token metadata.

        Given:
        - TFMPE instance
        - Context Token with specific metadata
        - Params Token template

        When:
        - Call sample_posterior()

        Then:
        - Labels match params labels
        - Self-attention mask matches params
        - Slices metadata is preserved
        """
        rng = jax.random.PRNGKey(42)
        context = create_mock_tokens(jnp.zeros((2, 1)))
        params = create_mock_tokens(jnp.zeros((2, 1)))

        samples = tfmpe_identity.sample_posterior(
            context=context,
            params=params,
            rng=rng,
        )

        # Check labels preserved
        assert jnp.array_equal(
            samples.labels, params.labels
        )

        # Check self-attention mask preserved
        assert jnp.array_equal(
            samples.self_attention_mask,
            params.self_attention_mask
        )

        # Check slices preserved
        assert samples.slices == params.slices

    def test_sample_posterior_with_identity_flow(
        self, tfmpe_identity
    ):
        """Test sample_posterior with identity vector field.

        With identity VF (f=0), samples should match base
        distribution (no transformation).

        Given:
        - TFMPE with f(x,c,t)=0
        - PRNG key
        - Params Token template

        When:
        - Call sample_posterior() twice with same key

        Then:
        - Samples are deterministic (same key gives same result)
        """
        rng = jax.random.PRNGKey(42)
        context = create_mock_tokens(jnp.zeros((1, 1)))
        params = create_mock_tokens(jnp.zeros((1, 1)))

        # Sample twice with same key
        samples1 = tfmpe_identity.sample_posterior(
            context=context,
            params=params,
            rng=rng,
        )
        params2 = create_mock_tokens(jnp.zeros((1, 1)))
        samples2 = tfmpe_identity.sample_posterior(
            context=context,
            params=params2,
            rng=rng,
        )

        # Should be identical (deterministic)
        assert jnp.allclose(samples1.data, samples2.data)

    def test_determinism_across_calls(
        self, tfmpe_identity
    ):
        """Test that same PRNG key gives deterministic results.

        Given:
        - TFMPE instance
        - Same PRNG key used twice
        - Params Token templates

        When:
        - Call sample_posterior() with same key

        Then:
        - Samples are identical
        """
        rng = jax.random.PRNGKey(42)
        context = create_mock_tokens(jnp.zeros((1, 1)))
        params = create_mock_tokens(jnp.zeros((1, 1)))

        samples1 = tfmpe_identity.sample_posterior(
            context=context,
            params=params,
            rng=rng,
        )
        params2 = create_mock_tokens(jnp.zeros((1, 1)))
        samples2 = tfmpe_identity.sample_posterior(
            context=context,
            params=params2,
            rng=rng,
        )

        assert jnp.allclose(samples1.data, samples2.data)

    def test_different_prng_keys_give_different_samples(
        self, tfmpe_identity
    ):
        """Test that different PRNG keys give different samples.

        Given:
        - TFMPE instance
        - Different PRNG keys
        - Params Token templates

        When:
        - Call sample_posterior() with different keys

        Then:
        - Samples differ
        """
        context = create_mock_tokens(jnp.zeros((1, 1)))
        params1 = create_mock_tokens(jnp.zeros((1, 1)))
        params2 = create_mock_tokens(jnp.zeros((1, 1)))

        samples1 = tfmpe_identity.sample_posterior(
            context=context,
            params=params1,
            rng=jax.random.PRNGKey(42),
        )
        samples2 = tfmpe_identity.sample_posterior(
            context=context,
            params=params2,
            rng=jax.random.PRNGKey(43),
        )

        # Should not be identical
        assert not jnp.allclose(samples1.data, samples2.data)

    @pytest.mark.parametrize(
        "n_tokens,batch_size",
        [
            (1, 1),
            (2, 1),
            (1, 3),
            (2, 2),
            (3, 5),
        ],
    )
    def test_sampling_various_token_shapes(
        self, tfmpe_identity, n_tokens, batch_size
    ):
        """Test sample_posterior with various token shapes.

        Given:
        - TFMPE instance
        - Different (n_tokens, batch_size) combinations
        - Params Token template

        When:
        - Call sample_posterior()

        Then:
        - Output shape matches params shape
        - All values finite
        """
        rng = jax.random.PRNGKey(42)
        context = create_mock_tokens(
            jnp.zeros((n_tokens, batch_size))
        )
        params = create_mock_tokens(
            jnp.zeros((n_tokens, batch_size))
        )

        samples = tfmpe_identity.sample_posterior(
            context=context,
            params=params,
            rng=rng,
        )

        assert samples.data.shape == (n_tokens, batch_size)
        assert jnp.all(jnp.isfinite(samples.data))


class TestTFMPELogProb:
    """Test TFMPE log probability computation."""

    @pytest.fixture
    def identity_vf(self):
        """Identity vector field."""
        def vf(context, params, t):
            return jnp.zeros_like(params.data)
        return vf

    @pytest.fixture
    def simple_base_log_prob(self):
        """Standard normal base distribution log prob.

        Uses jax.scipy.stats.norm.logpdf.
        """
        def log_prob(x):
            return jnp.sum(norm.logpdf(x))
        return log_prob

    @pytest.fixture
    def simple_base_dist(self):
        """Standard normal base distribution sampler."""
        def sample(rng, shape):
            return jax.random.normal(rng, shape)
        return sample

    @pytest.fixture
    def tfmpe_identity(
        self, identity_vf, simple_base_dist,
        simple_base_log_prob, solver
    ):
        """TFMPE with identity vector field."""
        return TFMPE(
            vf_network=identity_vf,
            base_dist_fn=simple_base_dist,
            base_log_prob_fn=simple_base_log_prob,
            solver=solver,
            ode_kwargs={'rtol': 1e-5, 'atol': 1e-5},
        )

    def test_log_prob_returns_scalar(
        self, tfmpe_identity
    ):
        """Test that log_prob_posterior_samples returns scalar.

        Given:
        - TFMPE instance
        - Single posterior sample Token (n_tokens=1,
          batch_size=1)

        When:
        - Call log_prob_posterior_samples()

        Then:
        - Output is a scalar (shape ())
        - Value is finite
        """
        context = create_mock_tokens(jnp.zeros((1, 1)))
        theta_data = jnp.zeros((1, 1))
        theta = create_mock_tokens(theta_data)

        log_prob = tfmpe_identity.log_prob_posterior_samples(
            theta=theta,
            context=context,
        )

        # Check output is scalar
        assert log_prob.shape == ()

        # Check value is finite
        assert jnp.isfinite(log_prob)

    def test_log_prob_consistency_with_samples(
        self, tfmpe_identity
    ):
        """Test log_prob is finite for samples from posterior.

        Given:
        - TFMPE instance
        - Sample from posterior using sample_posterior()
        - Params Token template

        When:
        - Compute log_prob for that sample

        Then:
        - Log prob is finite
        - Log prob is reasonable value
        """
        rng = jax.random.PRNGKey(42)
        context = create_mock_tokens(jnp.zeros((1, 1)))
        params = create_mock_tokens(jnp.zeros((1, 1)))

        # Generate sample
        sample = tfmpe_identity.sample_posterior(
            context=context,
            params=params,
            rng=rng,
        )

        # Compute log prob
        log_prob = tfmpe_identity.log_prob_posterior_samples(
            theta=sample,
            context=context,
        )

        # Check finiteness
        assert jnp.isfinite(log_prob)

        # For identity VF, log_prob should be negative
        # (since sample from standard normal)
        assert log_prob < 0

    @pytest.mark.parametrize(
        "n_tokens,batch_size",
        [
            (1, 1),
            (2, 1),
            (1, 3),
            (2, 2),
            (3, 5),
        ],
    )
    def test_log_prob_various_token_shapes(
        self, tfmpe_identity, n_tokens, batch_size
    ):
        """Test log_prob_posterior_samples with various shapes.

        Given:
        - TFMPE instance
        - Different (n_tokens, batch_size) combinations

        When:
        - Call log_prob_posterior_samples()

        Then:
        - Output is always a scalar
        - Value is finite
        """
        context = create_mock_tokens(
            jnp.zeros((n_tokens, batch_size))
        )
        theta_data = jax.random.normal(
            jax.random.PRNGKey(42), (n_tokens, batch_size)
        )
        theta = create_mock_tokens(theta_data)

        log_prob = tfmpe_identity.log_prob_posterior_samples(
            theta=theta,
            context=context,
        )

        # Always returns scalar
        assert log_prob.shape == ()
        assert jnp.isfinite(log_prob)


class TestTFMPEInitialization:
    """Test TFMPE initialization and configuration."""

    def test_tfmpe_initialization(self, solver):
        """Test TFMPE can be initialized.

        Given:
        - Vector field function
        - Base distribution sampler
        - Base log prob function
        - ODE solver

        When:
        - Create TFMPE instance

        Then:
        - Instance created successfully
        - Attributes set correctly
        """
        vf = lambda c, p, t: jnp.zeros_like(p.data)
        base_dist = lambda rng, shape: jax.random.normal(
            rng, shape
        )
        base_log_prob = lambda x: jnp.sum(norm.logpdf(x))

        tfmpe = TFMPE(
            vf_network=vf,
            base_dist_fn=base_dist,
            base_log_prob_fn=base_log_prob,
            solver=solver,
            ode_kwargs={'rtol': 1e-5, 'atol': 1e-5},
        )

        assert tfmpe.vf_network is not None
        assert tfmpe.base_dist_fn is not None
        assert tfmpe.base_log_prob_fn is not None
        assert tfmpe.solver is not None

    def test_tfmpe_with_custom_ode_kwargs(self, solver):
        """Test TFMPE with custom ODE kwargs.

        Given:
        - Custom rtol and atol values

        When:
        - Create TFMPE with custom kwargs

        Then:
        - ODE kwargs stored correctly
        """
        vf = lambda c, p, t: jnp.zeros_like(p.data)
        base_dist = lambda rng, shape: jax.random.normal(
            rng, shape
        )
        base_log_prob = lambda x: jnp.sum(norm.logpdf(x))

        custom_kwargs = {'rtol': 1e-3, 'atol': 1e-4}
        tfmpe = TFMPE(
            vf_network=vf,
            base_dist_fn=base_dist,
            base_log_prob_fn=base_log_prob,
            solver=solver,
            ode_kwargs=custom_kwargs,
        )

        assert tfmpe.ode_kwargs == custom_kwargs
