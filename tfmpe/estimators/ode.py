"""ODE solving helpers for flow matching estimators."""

from typing import Callable, Tuple

import diffrax
import jax
import jax.numpy as jnp
from jaxtyping import Array, Scalar, PRNGKeyArray

from ..preprocessing.tokens import Tokens


def solve_forward_ode(
    vf_fn: Callable[[Tokens, Tokens, Scalar], Array],
    context: Tokens,
    params: Tokens,
    solver,
    rtol: float = 1e-5,
    atol: float = 1e-5,
) -> Tokens:
    """Solve forward ODE from t=0 to t=1 for sampling.

    Parameters
    ----------
    vf_fn : Callable
        Vector field function f(context, params, t) -> Array
    context : Tokens
        Context tokens (fixed during integration)
    params : Tokens
        Parameter tokens being evolved
    solver : diffrax solver
        Solver instance (e.g., Diffrax Dopri5)
    rtol : float
        Relative tolerance for ODE solver
    atol : float
        Absolute tolerance for ODE solver

    Returns
    -------
    Tokens
        Final parameter tokens at t=1
    """
    def ode_func(t, y_data: Array, args) -> Array:
        params.data = y_data
        return vf_fn(context, params, t)

    step_controller = diffrax.PIDController(
        rtol=rtol,
        atol=atol,
    )
    solution = diffrax.diffeqsolve(
        diffrax.ODETerm(ode_func),
        solver,
        t0=0.0,
        t1=1.0,
        dt0=None,
        y0=params.data,
        stepsize_controller=step_controller,
        saveat=diffrax.SaveAt(t1=True),
    )

    assert solution.ys is not None
    params.data = solution.ys[0]
    return params


def solve_backward_ode(
    vf_fn: Callable[[Tokens, Tokens, Scalar], Array],
    context: Tokens,
    params: Tokens,
    solver,
    rtol: float = 1e-5,
    atol: float = 1e-5,
) -> Tokens:
    """Solve backward ODE from t=1 to t=0 for log probability.

    Parameters
    ----------
    vf_fn : Callable
        Vector field function f(context, params, t) -> Array
    context : Tokens
        Context tokens (fixed during integration)
    params : Tokens
        Parameter tokens being evolved
    solver : diffrax solver
        Solver instance
    rtol : float
        Relative tolerance for ODE solver
    atol : float
        Absolute tolerance for ODE solver

    Returns
    -------
    Tokens
        Final parameter tokens at t=0
    """
    def ode_func(
        t: Scalar, y_data: Array, args
    ) -> Array:
        # Negate for backward direction (t: 1 -> 0)
        params.data = y_data
        return -vf_fn(context, params, 1.0 - t)

    step_controller = diffrax.PIDController(
        rtol=rtol,
        atol=atol,
    )
    solution = diffrax.diffeqsolve(
        diffrax.ODETerm(ode_func),
        solver,
        t0=0.0,
        t1=1.0,
        dt0=None,
        y0=params.data,
        stepsize_controller=step_controller,
        saveat=diffrax.SaveAt(t1=True),
    )

    assert solution.ys is not None
    params.data = solution.ys[0]
    return params


def solve_augmented_ode(
    vf_fn: Callable[[Tokens, Tokens, Scalar], Array],
    context: Tokens,
    params: Tokens,
    solver,
    rtol: float = 1e-5,
    atol: float = 1e-5,
    rng: PRNGKeyArray = None,
    n_epsilon: int = 1,
) -> Tuple[Tokens, Scalar]:
    """Solve augmented backward ODE for FFJORD log probability.

    Augmented state: [params, log_det_jacobian]

    Solves backward from t=1 to t=0 using FFJORD algorithm.
    Uses stochastic trace estimation via VJP.

    Parameters
    ----------
    vf_fn : Callable
        Vector field function f(context, params, t) -> Array
    context : Tokens
        Context tokens (fixed during integration)
    params : Tokens
        Parameter tokens being evolved
    solver : diffrax solver
        Solver instance
    rtol : float
        Relative tolerance for ODE solver
    atol : float
        Absolute tolerance for ODE solver
    rng : PRNGKeyArray, optional
        PRNG key for sampling epsilon. If None, uses PRNGKey(0)
    n_epsilon : int
        Number of trace samples for Hutchinson estimator

    Returns
    -------
    Tuple[Tokens, Scalar]
        (final_params at t=0, final_log_det_jacobian)
    """
    if rng is None:
        rng = jax.random.PRNGKey(0)

    # Pre-sample epsilon array for stochastic trace estimation
    epsilon_array = jax.random.normal(
        rng, (n_epsilon,) + params.data.shape
    )

    # Backward integration: negate both time and vector field
    vector_sign = -1.0

    def augmented_ode_func(
        t: Scalar,
        aug_state: Tuple[Array, Scalar],
        args,
    ) -> Tuple[Array, Scalar]:
        y_data, log_det = aug_state

        # Map ODE time back to original time direction
        # ODE integrates from t=1 to t=0 as t goes from -1 to 0
        # So actual time is -t
        actual_time = -t

        # Compute vector field at actual time
        def vf_wrapper(y_inner):
            # Apply vector sign to both time and dynamics
            params.data = y_inner
            return vector_sign * vf_fn(
                context, params, actual_time
            )

        # Compute trace via stochastic VJP
        # tr(∂f/∂x) ≈ mean_i[eps_i^T @ (∂f/∂x)^T @ eps_i]
        _, vjp_fn = jax.vjp(vf_wrapper, y_data)

        def compute_trace_single(eps):
            g = vjp_fn(eps)[0]
            return jnp.sum(g * eps)

        # Average over all epsilon samples
        trace_estimates = jax.vmap(
            compute_trace_single, in_axes=0
        )(epsilon_array)
        trace_estimate = jnp.mean(trace_estimates)

        # Return augmented dynamics
        f_y = vf_wrapper(y_data)
        return (f_y, -trace_estimate)

    # Initial augmented state at t=1
    aug_y0 = (params.data, jnp.array(0.0))

    step_controller = diffrax.PIDController(
        rtol=rtol,
        atol=atol,
    )
    # Integrate from -1 to 0 (equivalent to t=1 to t=0)
    solution = diffrax.diffeqsolve(
        diffrax.ODETerm(augmented_ode_func),
        solver,
        t0=-1.0,
        t1=0.0,
        dt0=None,
        y0=aug_y0,
        stepsize_controller=step_controller,
        saveat=diffrax.SaveAt(t1=True),
    )

    # solution.ys is a tuple (y_trajectory, log_det_trajectory)
    # With saveat=SaveAt(t1=True), each has 1 element along time
    final_y_data = solution.ys[0][0]
    final_log_det = solution.ys[1][0]
    params.data = final_y_data
    return params, final_log_det


def batch_solve_forward_ode(
    vf_fn: Callable[[Array, Scalar], Array],
    x0_batch: Array,
    solver,
    rtol: float = 1e-5,
    atol: float = 1e-5,
) -> Array:
    """Solve forward ODE for batch of samples using vmap.

    Parameters
    ----------
    vf_fn : Callable
        Vector field function f(x, t) -> Array
    x0_batch : Array
        Batch of initial states, shape (batch, *state_shape)
    solver : diffrax solver
        Solver instance
    rtol : float
        Relative tolerance for ODE solver
    atol : float
        Absolute tolerance for ODE solver

    Returns
    -------
    Array
        Batch of final states, shape (batch, *state_shape)
    """
    return jax.vmap(
        lambda x0: solve_forward_ode(
            vf_fn, x0, solver, rtol=rtol, atol=atol
        )
    )(x0_batch)
