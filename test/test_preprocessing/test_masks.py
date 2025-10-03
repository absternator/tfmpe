"""Tests for mask generation utilities.

Tests verify attention mask and padding mask generation from independence
specifications for hierarchical parameter structures.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from tfmpe.preprocessing.masks import (
    build_self_attention_mask,
    build_cross_attention_mask,
    build_padding_mask
)


@pytest.fixture
def hierarchical_gaussian_independence():
    """Independence spec from hierarchical_gaussian.py."""
    return {
        'local': ['obs', 'theta'],
        'cross': [('mu', 'obs'), ('obs', 'mu')],
        'cross_local': [('theta', 'obs', (0, 0))]
    }


@pytest.fixture
def simple_slices():
    """Simple slice metadata for testing."""
    return {
        'mu': {
            'offset': 0,
            'event_shape': (1,),
            'batch_shape': (1,)
        },
        'theta': {
            'offset': 1,
            'event_shape': (5,),
            'batch_shape': (1,)
        },
        'obs': {
            'offset': 6,
            'event_shape': (5,),
            'batch_shape': (1,)
        }
    }


def test_self_attention_mask_local_independence(simple_slices):
    """Test self-attention mask with local independence."""
    independence = {
        'local': ['theta', 'obs']
    }

    mask = build_self_attention_mask(simple_slices, independence)

    # Total size: 1 (mu) + 5 (theta) + 5 (obs) = 11
    assert mask.shape == (11, 11)

    # Check that diagonal blocks for 'theta' and 'obs' are zeroed
    # theta block: [1:6, 1:6]
    theta_self = mask[1:6, 1:6]
    assert jnp.allclose(theta_self, 0.0)

    # obs block: [6:11, 6:11]
    obs_self = mask[6:11, 6:11]
    assert jnp.allclose(obs_self, 0.0)

    # mu should still attend to itself (not in local list)
    assert jnp.allclose(mask[0, 0], 1.0)


def test_self_attention_mask_cross_independence(simple_slices):
    """Test self-attention mask with cross independence."""
    independence = {
        'cross': [('mu', 'obs'), ('obs', 'mu')]
    }

    mask = build_self_attention_mask(simple_slices, independence)

    assert mask.shape == (11, 11)

    # Check that mu-obs and obs-mu blocks are zeroed
    # mu-obs: [0:1, 6:11]
    assert jnp.allclose(mask[0:1, 6:11], 0.0)

    # obs-mu: [6:11, 0:1]
    assert jnp.allclose(mask[6:11, 0:1], 0.0)

    # Diagonal blocks should be 1 (no local independence)
    assert jnp.allclose(mask[0, 0], 1.0)
    assert jnp.allclose(jnp.diag(mask[1:6, 1:6]), 1.0)
    assert jnp.allclose(jnp.diag(mask[6:11, 6:11]), 1.0)


def test_self_attention_mask_cross_local_with_functional_inputs(
    simple_slices
):
    """Test cross-local mask with functional input mapping."""
    # theta[i] connects to obs[i] via dimension (0, 0)
    independence = {
        'cross_local': [('theta', 'obs', (0, 0))]
    }

    mask = build_self_attention_mask(simple_slices, independence)

    assert mask.shape == (11, 11)

    # Cross-local zeros entire block then re-enables matching indices
    # theta-obs block: [1:6, 6:11]
    theta_obs = mask[1:6, 6:11]

    # Only diagonal should be 1 (theta[i] -> obs[i])
    expected = np.eye(5, dtype=np.float32)
    assert jnp.allclose(theta_obs, expected)

    # obs-theta block should be symmetric
    obs_theta = mask[6:11, 1:6]
    assert jnp.allclose(obs_theta, expected)


def test_self_attention_mask_cross_local_diagonal(simple_slices):
    """Test cross-local mask with diagonal (None idx_map)."""
    # When idx_map is None, it's diagonal only
    independence = {
        'cross_local': [('theta', 'obs', None)]
    }

    mask = build_self_attention_mask(simple_slices, independence)

    # theta and obs have same size (5), so diagonal should work
    theta_obs = mask[1:6, 6:11]
    expected = np.eye(5, dtype=np.float32)
    assert jnp.allclose(theta_obs, expected)


def test_self_attention_mask_combined_rules(
    simple_slices,
    hierarchical_gaussian_independence
):
    """Test combining multiple independence rules."""
    mask = build_self_attention_mask(
        simple_slices,
        hierarchical_gaussian_independence
    )

    assert mask.shape == (11, 11)

    # Local: obs and theta should have zero self-attention
    assert jnp.allclose(mask[1:6, 1:6], 0.0)  # theta
    assert jnp.allclose(mask[6:11, 6:11], 0.0)  # obs

    # Cross: mu-obs should be zero
    assert jnp.allclose(mask[0:1, 6:11], 0.0)
    assert jnp.allclose(mask[6:11, 0:1], 0.0)

    # Cross-local: theta-obs diagonal enabled
    theta_obs = mask[1:6, 6:11]
    expected = np.eye(5, dtype=np.float32)
    assert jnp.allclose(theta_obs, expected)


def test_cross_local_multidim_event_shapes():
    """Test cross_local with multi-dimensional event shapes."""
    # theta has shape (3, 2) = 6 tokens flattened
    # obs has shape (3, 4) = 12 tokens flattened
    # Connect along dimension 0 (size 3 in both)
    slices = {
        'theta': {
            'offset': 0,
            'event_shape': (3, 2),
            'batch_shape': (1,)
        },
        'obs': {
            'offset': 6,
            'event_shape': (3, 4),
            'batch_shape': (1,)
        }
    }

    # Connect theta[i, :] to obs[i, :] via dimension (0, 0)
    independence = {
        'cross_local': [('theta', 'obs', (0, 0))]
    }

    mask = build_self_attention_mask(slices, independence)

    # Total: 6 + 12 = 18 tokens
    assert mask.shape == (18, 18)

    # theta-obs block: [0:6, 6:18]
    theta_obs = mask[0:6, 6:18]

    # theta is flattened row-major: [0,0], [0,1], [1,0], [1,1], [2,0], [2,1]
    # obs is flattened row-major: [0,0], [0,1], [0,2], [0,3], [1,0], ...
    # theta[0,:] (indices 0,1) should connect to obs[0,:] (indices 0,1,2,3)
    # theta[1,:] (indices 2,3) should connect to obs[1,:] (indices 4,5,6,7)
    # theta[2,:] (indices 4,5) should connect to obs[2,:] (indices 8,9,10,11)

    expected = np.zeros((6, 12), dtype=np.float32)
    # theta[0,:] -> obs[0,:]
    expected[0:2, 0:4] = 1.0
    # theta[1,:] -> obs[1,:]
    expected[2:4, 4:8] = 1.0
    # theta[2,:] -> obs[2,:]
    expected[4:6, 8:12] = 1.0

    assert jnp.allclose(theta_obs, expected)


def test_cross_local_different_dimensions():
    """Test cross_local connecting different dimensions."""
    # theta: (5, 3) - 5 sites, 3 features
    # obs: (2, 5) - 2 timepoints, 5 sites
    # Connect theta site i to obs site i via (0, 1)
    slices = {
        'theta': {
            'offset': 0,
            'event_shape': (5, 3),
            'batch_shape': (1,)
        },
        'obs': {
            'offset': 15,
            'event_shape': (2, 5),
            'batch_shape': (1,)
        }
    }

    independence = {
        'cross_local': [('theta', 'obs', (0, 1))]
    }

    mask = build_self_attention_mask(slices, independence)

    assert mask.shape == (25, 25)

    # theta-obs block
    theta_obs = mask[0:15, 15:25]

    # theta flattened: site 0 features (0,1,2), site 1 (3,4,5), ...
    # obs flattened: time 0 sites (0,1,2,3,4), time 1 sites (5,6,7,8,9)

    # Site 0 in theta: indices 0,1,2
    # Site 0 in obs: indices 0 (time 0), 5 (time 1)
    expected = np.zeros((15, 10), dtype=np.float32)

    for site in range(5):
        theta_start = site * 3
        theta_end = (site + 1) * 3
        # Site appears at index 'site' in each timepoint
        obs_indices = [site, 5 + site]  # time 0 and time 1
        for obs_idx in obs_indices:
            expected[theta_start:theta_end, obs_idx] = 1.0

    assert jnp.allclose(theta_obs, expected)


def test_cross_attention_mask_basic():
    """Test cross-attention mask between query and key sets."""
    query_slices = {
        'theta': {
            'offset': 0,
            'event_shape': (3,),
            'batch_shape': (1,)
        }
    }

    key_slices = {
        'mu': {
            'offset': 0,
            'event_shape': (1,),
            'batch_shape': (1,)
        },
        'obs': {
            'offset': 1,
            'event_shape': (3,),
            'batch_shape': (1,)
        }
    }

    independence = {
        'cross': [('theta', 'mu')]
    }

    mask = build_cross_attention_mask(
        query_slices,
        key_slices,
        independence
    )

    # Query: 3 (theta), Key: 1 (mu) + 3 (obs) = 4
    assert mask.shape == (3, 4)

    # theta-mu should be zeroed: [0:3, 0:1]
    assert jnp.allclose(mask[0:3, 0:1], 0.0)

    # theta-obs should be ones (no restriction)
    assert jnp.allclose(mask[0:3, 1:4], 1.0)


def test_cross_attention_mask_with_cross_local():
    """Test cross-attention mask with cross_local independence."""
    query_slices = {
        'theta': {
            'offset': 0,
            'event_shape': (5,),
            'batch_shape': (1,)
        }
    }

    key_slices = {
        'obs': {
            'offset': 0,
            'event_shape': (5,),
            'batch_shape': (1,)
        }
    }

    independence = {
        'cross_local': [('theta', 'obs', (0, 0))]
    }

    mask = build_cross_attention_mask(
        query_slices,
        key_slices,
        independence
    )

    assert mask.shape == (5, 5)

    # Should be diagonal (theta[i] -> obs[i])
    expected = np.eye(5, dtype=np.float32)
    assert jnp.allclose(mask, expected)


def test_padding_mask_uniform_shapes():
    """Test padding mask with uniform event shapes."""
    slices = {
        'a': {
            'offset': 0,
            'event_shape': (3,),
            'batch_shape': (1,)
        },
        'b': {
            'offset': 3,
            'event_shape': (2,),
            'batch_shape': (1,)
        }
    }

    # All actual shapes match padded shapes
    event_shapes = {
        'a': jnp.array([3]),
        'b': jnp.array([2])
    }

    mask = build_padding_mask(slices, event_shapes)

    # Expected shape: (total_tokens,) = (5,)
    assert mask.shape == (5,)

    # All should be valid (1.0)
    assert jnp.allclose(mask, 1.0)


def test_padding_mask_variable_shapes():
    """Test padding mask with variable event shapes."""
    slices = {
        'a': {
            'offset': 0,
            'event_shape': (5,),  # padded to 5
            'batch_shape': (1,)
        },
        'b': {
            'offset': 5,
            'event_shape': (3,),  # padded to 3
            'batch_shape': (1,)
        }
    }

    # Actual shapes are smaller
    event_shapes = {
        'a': jnp.array([3]),  # actual: 3, padded: 5
        'b': jnp.array([2])   # actual: 2, padded: 3
    }

    mask = build_padding_mask(slices, event_shapes)

    assert mask.shape == (8,)

    # 'a': first 3 valid, last 2 padding
    assert jnp.allclose(mask[0:3], 1.0)
    assert jnp.allclose(mask[3:5], 0.0)

    # 'b': first 2 valid, last 1 padding
    assert jnp.allclose(mask[5:7], 1.0)
    assert jnp.allclose(mask[7:8], 0.0)


def test_padding_mask_with_sample_dims():
    """Test padding mask with sample dimensions."""
    slices = {
        'x': {
            'offset': 0,
            'event_shape': (3,),
            'batch_shape': (1,)
        }
    }

    # Different actual shapes per sample
    event_shapes = {
        'x': jnp.array([
            [2],  # sample 0: actual size 2
            [3],  # sample 1: actual size 3
            [1]   # sample 2: actual size 1
        ])
    }

    mask = build_padding_mask(slices, event_shapes)

    # Expected shape: (n_samples, total_tokens) = (3, 3)
    assert mask.shape == (3, 3)

    # Sample 0: first 2 valid
    assert jnp.allclose(mask[0, 0:2], 1.0)
    assert jnp.allclose(mask[0, 2:3], 0.0)

    # Sample 1: all 3 valid
    assert jnp.allclose(mask[1, :], 1.0)

    # Sample 2: only first valid
    assert jnp.allclose(mask[2, 0:1], 1.0)
    assert jnp.allclose(mask[2, 1:3], 0.0)


