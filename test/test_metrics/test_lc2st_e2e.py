import pytest
from jax import numpy as jnp, random as jr, vmap

from flax import nnx
from tfmpe.nn.transformer.transformer import Transformer
from tfmpe.metrics.lc2st import run_lc2st

pytestmark = pytest.mark.slow
@pytest.mark.parametrize(
    "dim,train_size",
    [
        (1, 1_000),
        (10, 1_000),
        (100, 1_000),
    ]
)
def test_lc2st_on_theoretical_distribution(dim, train_size):
    key = jr.PRNGKey(0)
    # Create training data
    sample_key, key = jr.split(key)
    theta = jr.normal(sample_key, (train_size, dim))
    n_obs = 10

    sigma = 1e-1

    # Create calibration data (x, theta, theta_q)
    key_theta, key_x, key = jr.split(key, 3)
    theta_cal = jr.normal(key_theta, (train_size, dim))
    x_cal = jnp.tile(theta_cal, (1, n_obs)) + jr.normal(key_x, (train_size, dim * n_obs)) * sigma

    # Compute theoretical posterior parameters
    # Prior: p(θ) = N(0, 1), Likelihood: p(y_i|θ) = N(θ, σ²) for n_obs observations
    # Posterior: p(θ|y) = N(μ_n, τ_n²) where τ_n² = σ²/(σ² + n), μ_n = Σy_i/(σ² + n)
    sigma_sq = sigma ** 2
    posterior_var = sigma_sq / (sigma_sq + n_obs)
    posterior_std = jnp.sqrt(posterior_var)

    # Posterior mean for calibration: sum of observations / (σ² + n)
    x_cal_reshaped = x_cal.reshape(train_size, dim, n_obs)
    posterior_mean_cal = x_cal_reshaped.sum(axis=2) / (sigma_sq + n_obs)

    # Good: sample from theoretical posterior
    key_post_cal, key = jr.split(key)
    theta_q_good = posterior_mean_cal + jr.normal(key_post_cal, (train_size, dim)) * posterior_std

    # Bad: incorrect sampling (just adds noise to prior samples, ignores observation weighting)
    key_bad_cal, key = jr.split(key)
    theta_q_bad = theta_cal + jr.normal(key_bad_cal, (train_size, dim)) * sigma

    # Create calibration dataset (x, theta, theta_q)
    d_cal_good = (x_cal, theta_cal, theta_q_good)
    d_cal_bad = (x_cal, theta_cal, theta_q_bad)

    ev_key, key = jr.split(key)
    theta_truth = jr.normal(ev_key, (dim,))
    obs_key, key = jr.split(key)
    observation = jnp.tile(theta_truth, (n_obs,)) + jr.normal(obs_key, (dim * n_obs,)) * sigma

    # Posterior mean for the observation
    obs_reshaped = observation.reshape(dim, n_obs)
    posterior_mean_obs = obs_reshaped.sum(axis=1) / (sigma_sq + n_obs)

    # Good: sample from theoretical posterior
    key_post_obs, key = jr.split(key)
    theta_post_good = posterior_mean_obs + jr.normal(key_post_obs, (train_size, dim)) * posterior_std

    # Bad: incorrect sampling (just adds noise to truth, ignores observation weighting)
    key_bad_obs, key = jr.split(key)
    theta_post_bad = theta_truth + jr.normal(key_bad_obs, (train_size, dim)) * sigma + 10

    r_good = run_lc2st(ev_key, d_cal_good, observation, theta_post_good)
    r_bad = run_lc2st(ev_key, d_cal_bad, observation, theta_post_bad)

    assert r_good.main_stat < r_bad.main_stat
    assert r_good.main_stat < jnp.quantile(r_good.null_stats, 0.95)
    assert r_bad.main_stat > jnp.quantile(r_bad.null_stats, 0.95)
    assert jnp.all(r_good.null_stats < 1e-1)
    assert jnp.all(r_bad.null_stats < 1e-1)

def create_transformer(rngs, config, dim):
    estimator = Transformer(
        config,
        value_dim=dim,
        n_labels=2,
        index_dim=0,
        rngs=rngs
    )
    optimiser = optax.adam(3e-4)

    return estimator, optimiser

@pytest.mark.parametrize(
    "dim,train_size,num_classifiers,builder",
    [
        (1, 1_000, 10, create_transformer),
    ]
)
def test_lc2st_on_learned_distribution(dim, train_size, num_classifiers, builder):
    key = jr.PRNGKey(0)
    nnx_key, key = jr.split(key)
    rngs = nnx.Rngs(nnx_key)
    n_epochs = 100
    config = {
        'latent_dim': 64,
        'label_dim': 1,
        'index_out_dim': 0,
        'n_encoder': 1,
        'n_decoder': 1,
        'n_heads': 1,
        'n_ff': 2,
        'dropout': .1,
        'activation': nnx.relu,
    }

    nn, optimiser = builder(rngs, config, dim)

    estim = TFMPE(nn, rngs=rngs)

    # Create training data
    sample_key, key = jr.split(key)
    theta = jr.normal(sample_key, (train_size, dim))
    n_obs = 10

    sigma = 1e-1
    noise = jr.normal(sample_key, (train_size, dim * n_obs)) * sigma
    y = jnp.tile(theta, (1, n_obs)) + noise
    data = {
        'theta': { 'theta': theta[..., None] },
        'y': { 'y': y[..., None] },
    }

    def prior_fn():
        pass

    def simulator_fn():
        pass


    train_key, key = jr.split(key)

    model, losses = fit_directly(
        estim,
        train,
        val,
        optimizer=optimiser,
        n_iter=n_epochs_train
    )
    print(f'Training losses: {losses[0][-1]}')
    print(f'Validation losses: {losses[1][-1]}')

    # Create calibration data (x, theta, theta_q)
    key_theta, key_x, key = jr.split(key, 3)
    theta_cal = jr.normal(key_theta, (train_size, dim))
    x_cal = jnp.tile(theta_cal, (1, n_obs)) + jr.normal(key_x, (train_size, dim * n_obs)) * sigma
    
    # Generate posterior samples theta_q using the trained estimator (batched with vmap)
    post_cal_tokens, decoder = Tokens.from_pytree_with_decoder(
        {'theta', 'y'}
    )
    theta_q_tokens = estim.sample_posterior(post_cal_tokens)
    theta_q = { 'theta': decoder(theta_q_tokens)['theta'] }

    # Create calibration dataset (x, theta, theta_q)
    d_cal = (x_cal, theta_cal, theta_q)

    # Sample from posterior for a specific observation
    post_temp_tokens = Tokens.from_pytree(
        {'theta', 'y'}
    )

    post_tokens = estim.sample_posterior(
        post_temp_tokens
    )

    posterior_samples = decoder(
        post_tokens
    )['theta'].reshape((100, dim))
    
    # Initialize classifiers for (x, theta) concatenated input
    r = run_lc2st(d_cal, posterior_samples)

    assert r.main_stat < jnp.quantile(r.null_stats, 0.95)
    assert r.p_value > 0.05

@pytest.mark.parametrize(
    "dim,train_size,cal_size,num_classifiers",
    [
        (1, 10_000, 1_000, 10),
    ],
)
def test_lc2st_on_learned_hierarchical_distribution(dim, train_size, cal_size, num_classifiers):
    key = jr.PRNGKey(0)
    nnx_key, key = jr.split(key)
    rngs = nnx.Rngs(nnx_key)
    n_epochs = 100
    n_phi = 2
    n_obs = 5 

    nn = MLPVectorField(
        theta_dim=dim + dim * n_phi,
        context_dim=dim * n_phi * n_obs,
        latent_dim=64,
        n_layers=2,
        dropout=.1,
        activation=nnx.relu
    )
    optimiser = optax.adam(3e-4)

    model = CNF(nn)

    estim = FMPE(model)

    # Create training data
    sample_key, key = jr.split(key)
    mu = jr.normal(sample_key, (train_size, dim))
    phi_sd = 1e-1
    phi_noise = jr.normal(sample_key, (train_size, dim * n_phi)) * phi_sd
    phi = mu.repeat(n_phi, axis=1) + phi_noise

    y_sd = 1e-2
    noise = jr.normal(sample_key, (train_size, dim * n_phi * n_obs)) * y_sd
    y = jnp.tile(phi, (1, n_obs)) + noise
    data = {
        'data': {
            'theta': jnp.concatenate([mu, phi], axis=1),
            'y': y
        }
    }

    batch_size = train_size // 10
    train, val = split_data(
        data,
        train_size,
        .8,
        shuffle_rng=key
    )

    losses = estim.fit(
        train,
        val,
        n_iter=n_epochs_train,
        optimizer = optimiser,
        batch_size=batch_size
    )

    print(f'Training losses: {losses[0][-1]}')
    print(f'Validation losses: {losses[1][-1]}')

    # Create calibration data (x, theta, theta_q)
    key_theta, key_x, key = jr.split(key, 3)
    mu_cal = jr.normal(key_theta, (cal_size, dim))
    phi_cal = mu_cal.repeat(n_phi, axis=1) + \
              jr.normal(key_x, (cal_size, dim * n_phi)) * phi_sd
    x_cal = jnp.tile(phi_cal, (1, n_obs)) + \
            jr.normal(key_x, (cal_size, dim * n_phi * n_obs)) * y_sd
    theta_cal = jnp.concatenate([mu_cal, phi_cal], axis=1)
    
    # Generate posterior samples theta_q using the trained estimator (batched with vmap)
    def sample_single_posterior(x, key):
        theta_0 = jr.normal(key, (dim + dim * n_phi,))
        return estim.sample_posterior(
            x[None, ...],
            theta_shape = (dim + dim * n_phi,),
            n_samples=1,
            theta_0 = theta_0
        ).reshape((dim + dim * n_phi,))
    
    keys = jr.split(key, cal_size)
    theta_q = vmap(sample_single_posterior)(x_cal, keys)

    # Create calibration dataset (x, theta, theta_q)
    d_cal = (x_cal, theta_cal, theta_q)

    # Initialize classifiers for (x, theta) concatenated input
    n_layers = 1
    latent_dim = 16
    main = BinaryMLPClassifier(
        dim=dim * n_phi * n_obs + dim + dim * n_phi,  # x_dim + theta_dim
        latent_dim = latent_dim,
        n_layers=n_layers,
        activation=nnx.relu,
        rngs=rngs,
    )

    null_classifier = MultiBinaryMLPClassifier(
        dim=dim * n_phi * n_obs + dim + dim * n_phi,  # x_dim + theta_dim
        latent_dim=latent_dim,
        n_layers=n_layers,
        activation=nnx.relu,
        n=num_classifiers,
        rngs=rngs,
    )

    # Train both classifiers together
    train_key, key = jr.split(key)
    train_lc2st_classifiers(
        train_key,
        d_cal,
        main,
        null_classifier,
        n_epochs
    )

    # Evaluate Local-Classifier 2 Sample Test using posterior samples
    mu_key, phi_noise_key, obs_noise_key, key = jr.split(key, 4)
    mu_truth = jr.normal(mu_key, (dim,))
    phi_truth = mu_truth.repeat(n_phi) + \
               jr.normal(phi_noise_key, (dim * n_phi,)) * phi_sd
    observation = phi_truth.repeat(n_obs) + \
            jr.normal(obs_noise_key, (dim * n_phi * n_obs,)) * y_sd
    theta_truth = jnp.concatenate([mu_truth, phi_truth], axis=0)
    
    # Sample from posterior  
    posterior_samples = estim.sample_posterior(
        observation[None,...],
        theta_shape=(dim + dim * n_phi,),
        n_samples=100
    ).reshape((100, dim + dim * n_phi))
    print(f'truth: {theta_truth}')
    print(f'observation: {observation}')
    print(f'posterior mean: {jnp.mean(posterior_samples, axis=0)}')
    print(f'posterior std: {jnp.std(posterior_samples, axis=0)}')
    print(f'posterior: {posterior_samples[:10]}')
    
    ev_key, key = jr.split(key)
    null_stats, main_stat, p_value = evaluate_lc2st(
        observation,
        posterior_samples,
        main,
        null_classifier,
    )
    print(f'null_stats: {null_stats}')
    print(f'main_stat: {main_stat}')
    print(f'p_value: {p_value}')
    print(jnp.quantile(null_stats, jnp.array([0.25, .5, 0.95])))
    assert main_stat < jnp.quantile(null_stats, 0.95)
    assert p_value > 0.05
