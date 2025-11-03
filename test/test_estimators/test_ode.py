"""Unit tests for ODE solving helpers."""

import numpy as np
import jax
import jax.numpy as jnp
from jax.scipy.stats import norm
import pytest

from tfmpe.estimators.ode import (
    solve_forward_ode,
    solve_backward_ode,
    solve_augmented_ode,
    batch_solve_forward_ode,
    batch_solve_augmented_ode,
)
from .conftest import create_mock_tokens


# Doubling Flow and Forward/Backward ODE
class TestSolveForwardODE:
    """Test forward ODE solver with doubling flow."""

    @pytest.mark.parametrize(
        "n_tokens,batch_size",
        [
            (1, 1),
            (2, 1),
            (1, 3),
            (2, 2),
        ],
    )
    def test_multidim_tokens_shapes(
        self, doubling_vf, solver, n_tokens, batch_size
    ):
        """Test forward ODE with different Tokens shapes.

        Verify that:
        1. Output shape matches input shape
        2. Output is doubled (doubling flow: f(x) = log(2)·x)
        """
        # Create data with specified shape
        # sample_shape=(1,) as per convention
        sample_shape = (1,)
        data_shape = sample_shape + (n_tokens, batch_size)
        seed = jax.random.PRNGKey(42)
        x0_data = jax.random.normal(seed, data_shape)

        # Create mock context and params
        context = create_mock_tokens(jnp.zeros((1, 1, 1)))
        params = create_mock_tokens(x0_data)

        # Solve forward ODE
        result = solve_forward_ode(
            doubling_vf,
            context,
            params,
            solver,
        )

        # Check output shape matches input shape
        assert result.data.shape == data_shape

        # Check that values are doubled (analytical solution for
        # doubling flow is 2x)
        np.testing.assert_allclose(
            result.data, 2.0 * x0_data, rtol=0.01
        )


class TestSolveBackwardODE:
    """Test backward ODE solver with doubling flow."""

    @pytest.mark.parametrize(
        "n_tokens,batch_size",
        [
            (1, 1),
            (2, 1),
            (1, 3),
            (2, 2),
        ],
    )
    def test_multidim_tokens_shapes(
        self, doubling_vf, solver, n_tokens, batch_size
    ):
        """Test backward ODE with different Tokens shapes.

        Verify that:
        1. Output shape matches input shape
        2. Output is halved (backward doubling flow: 1/2·x)
        """
        # Create data with specified shape
        # sample_shape=(1,) as per convention
        sample_shape = (1,)
        data_shape = sample_shape + (n_tokens, batch_size)
        seed = jax.random.PRNGKey(42)
        x1_data = jax.random.normal(seed, data_shape)

        # Create mock context and params
        context = create_mock_tokens(jnp.zeros((1, 1, 1)))
        params = create_mock_tokens(x1_data)

        # Solve backward ODE
        result = solve_backward_ode(
            doubling_vf,
            context,
            params,
            solver,
        )

        # Check output shape matches input shape
        assert result.data.shape == data_shape

        # Check that values are halved (analytical solution for
        # backward doubling flow is 0.5x)
        np.testing.assert_allclose(
            result.data, 0.5 * x1_data, rtol=0.01
        )


# Augmented ODE and Batch Operations
class TestSolveAugmentedODE:
    """Test augmented ODE with trace-based log determinant."""

    def test_constant_vf_preserves_density(self, solver):
        """Test that constant VF (f=0) preserves Gaussian density.

        For constant transform f(x)=0, the flow is identity.
        Sample density should equal base density N(0,1).
        """
        def constant_vf(x, t):
            return jnp.zeros_like(x)

        # Sample from N(0, 1)
        seed = jax.random.PRNGKey(42)
        samples = jax.random.normal(seed, (100, 2))

        # Compute expected log prob for N(0, 1)
        expected_log_prob = jnp.sum(norm.logpdf(samples), axis=1)

        # Compute via augmented ODE using batch solver
        rng_key = jax.random.PRNGKey(0)
        x_final_batch, log_det_batch = batch_solve_augmented_ode(
            constant_vf,
            samples,
            solver,
            rtol=1e-5,
            atol=1e-5,
            rng=rng_key,
            n_epsilon=20,
        )

        # Compute log prob: log_p(z_0) - log_det_jacobian
        log_p_z0 = jnp.sum(norm.logpdf(x_final_batch), axis=1)
        log_probs = log_p_z0 - log_det_batch

        # Compare with expected
        np.testing.assert_allclose(
            log_probs,
            expected_log_prob,
            rtol=0.1,
            atol=0.5,
        )

    def test_doubling_vf_log_prob(self, solver):
        """Test log prob computation for doubling VF.

        For f(x) = log(2)·x, the flow scales samples by 2.
        Sample density changes from N(0,1) to N(0,4).
        """
        def doubling_vf(x, t):
            return jnp.log(2.0) * x

        # Sample from N(0, 1)
        seed = jax.random.PRNGKey(42)
        samples = jax.random.normal(seed, (100, 2))

        # Expected log prob for transformed samples at N(0, 2)
        expected_log_prob = jnp.sum(norm.logpdf(samples, scale=2.0), axis=1)

        # Compute via augmented ODE using batch solver
        rng_key = jax.random.PRNGKey(0)
        x_final_batch, log_det_batch = batch_solve_augmented_ode(
            doubling_vf,
            samples,
            solver,
            rtol=1e-5,
            atol=1e-5,
            rng=rng_key,
            n_epsilon=30,
        )

        # Compute log prob: log_p(z_0) - log_det_jacobian
        log_p_z0 = jnp.sum(norm.logpdf(x_final_batch), axis=1)
        log_probs = log_p_z0 - log_det_batch

        # Compare with expected (moderate tolerance for stochastic trace)
        np.testing.assert_allclose(
            log_probs,
            expected_log_prob,
            rtol=0.1,
            atol=0.5,
        )

    def test_augmented_state_shape(self, solver):
        """Test that augmented ODE returns correct output shape."""
        def vf(x, t):
            return -x  # Simple decay

        x0 = jnp.array([1.0, 2.0, 3.0])

        x_final, log_det = solve_augmented_ode(
            vf,
            x0,
            solver,
        )

        assert x_final.shape == x0.shape
        assert log_det.shape == ()  # Scalar


class TestBatchSolveForwardODE:
    """Test batch forward ODE solving with vmap."""

    def test_batch_vs_loop(self, doubling_vf, solver):
        """Test that batch_solve gives same results as loop.

        Verify vmap correctness by comparing vectorized vs looped
        application of solve_forward_ode.
        """
        seed = jax.random.PRNGKey(123)
        batch_size = 10
        state_dim = 3

        x0_batch = jax.random.normal(seed, (batch_size, state_dim))

        # Batch solve
        x1_batch = batch_solve_forward_ode(
            doubling_vf,
            x0_batch,
            solver,
            rtol=1e-5,
            atol=1e-5,
        )

        # Loop solve for comparison
        x1_loop = jnp.array([
            solve_forward_ode(
                doubling_vf,
                x0,
                solver,
                rtol=1e-5,
                atol=1e-5,
            )
            for x0 in x0_batch
        ])

        # Verify shapes match
        assert x1_batch.shape == (batch_size, state_dim)
        np.testing.assert_allclose(x1_batch, x1_loop, rtol=1e-4, atol=1e-5)

    def test_batch_shape_correctness(self, doubling_vf, solver):
        """Test batch ODE preserves batch shape.

        Input: (batch, d)
        Output: (batch, d)
        """
        x0_batch = jnp.ones((5, 2))

        x1_batch = batch_solve_forward_ode(
            doubling_vf,
            x0_batch,
            solver,
        )

        assert x1_batch.shape == (5, 2)

    def test_batch_multidim_state(self, doubling_vf, solver):
        """Test batch with multidimensional state.

        Input: (batch, d1, d2)
        Output: (batch, d1, d2)
        """
        x0_batch = jnp.ones((8, 2, 3))

        x1_batch = batch_solve_forward_ode(
            doubling_vf,
            x0_batch,
            solver,
        )

        assert x1_batch.shape == (8, 2, 3)

    def test_batch_vectorization_consistency(self, doubling_vf, solver):
        """Test that batch operations are truly vectorized.

        All samples should be solved independently with same vf.
        """
        seed = jax.random.PRNGKey(456)
        x0_batch = jax.random.normal(seed, (100, 5))

        x1_batch = batch_solve_forward_ode(
            doubling_vf,
            x0_batch,
            solver,
        )

        # For doubling flow, x1 = x0 * 2
        # (analytical solution: e^(log(2) * t) * x0 = 2^t * x0)
        expected = x0_batch * 2.0

        np.testing.assert_allclose(x1_batch, expected, rtol=0.01)


class TestBatchSolveAugmentedODE:
    """Test batch augmented ODE solving with vmap."""

    def test_batch_augmented_vs_loop(self, solver):
        """Test batch_solve_augmented gives same results as loop.

        Note: Uses same RNG and n_epsilon for both batch and loop to
        ensure comparable stochastic trace estimates.
        """
        def linear_vf(x, t):
            A = jnp.array([[2.0, 0.0], [0.0, 1.0]])
            return A @ x

        seed = jax.random.PRNGKey(789)
        batch_size = 8
        state_dim = 2

        x0_batch = jax.random.normal(seed, (batch_size, state_dim))

        # Use consistent RNG across batch and loop
        rng_key = jax.random.PRNGKey(42)
        n_eps = 10

        # Batch augmented solve
        x_final_batch, log_det_batch = batch_solve_augmented_ode(
            linear_vf,
            x0_batch,
            solver,
            rtol=1e-5,
            atol=1e-5,
            rng=rng_key,
            n_epsilon=n_eps,
        )

        # Loop augmented solve for comparison with split RNGs
        rngs_split = jax.random.split(rng_key, batch_size)
        x_final_loop = []
        log_det_loop = []
        for x0, rng_i in zip(x0_batch, rngs_split):
            x_f, ld = solve_augmented_ode(
                linear_vf,
                x0,
                solver,
                rtol=1e-5,
                atol=1e-5,
                rng=rng_i,
                n_epsilon=n_eps,
            )
            x_final_loop.append(x_f)
            log_det_loop.append(ld)

        x_final_loop = jnp.array(x_final_loop)
        log_det_loop = jnp.array(log_det_loop)

        # Verify shapes and values
        assert x_final_batch.shape == (batch_size, state_dim)
        assert log_det_batch.shape == (batch_size,)
        np.testing.assert_allclose(
            x_final_batch,
            x_final_loop,
            rtol=1e-4,
            atol=1e-5,
        )
        np.testing.assert_allclose(
            log_det_batch,
            log_det_loop,
            rtol=1e-3,
            atol=1e-4,
        )

    def test_batch_augmented_output_shapes(self, solver):
        """Test batch augmented ODE output shapes."""
        def vf(x, t):
            return -x

        x0_batch = jnp.ones((10, 4))

        x_final, log_det = batch_solve_augmented_ode(
            vf,
            x0_batch,
            solver,
        )

        assert x_final.shape == (10, 4)
        assert log_det.shape == (10,)

    def test_batch_augmented_multidim_state(self, solver):
        """Test batch augmented ODE with multidimensional state.

        Input: (batch, d1, d2)
        Output: (batch, d1, d2) and (batch,)
        """
        def vf(x, t):
            return 0.1 * x

        x0_batch = jnp.ones((6, 3, 2))

        x_final, log_det = batch_solve_augmented_ode(
            vf,
            x0_batch,
            solver,
        )

        assert x_final.shape == (6, 3, 2)
        assert log_det.shape == (6,)
