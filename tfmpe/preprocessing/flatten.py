"""PyTree flattening utilities for parameter processing."""

from typing import Any, Dict, Tuple

import jax.numpy as jnp
from jaxtyping import Array


def flatten_pytree(
    pytree: Dict[str, Array],
    sample_ndims: int,
    batch_ndims: Dict[str, int],
    pad_value: float = 0.0
) -> Tuple[Array, Dict[str, Dict[str, Any]]]:
    """Flatten a PyTree into a single array with slice metadata.

    Parameters
    ----------
    pytree : Dict[str, Array]
        Dictionary of parameter arrays
    sample_ndims : int
        Number of leading sample dimensions
    batch_ndims : Dict[str, int]
        Number of trailing batch dimensions per key
    pad_value : float, optional
        Value to use for padding, by default 0.0

    Returns
    -------
    flat_array : Array
        Flattened array with shape (*sample_dims, total_event, max_batch)
    slices_dict : Dict[str, Dict[str, Any]]
        Metadata for reconstructing original structure
    """
    return jnp.array([]), {}


def update_flat_array(
    flat_array: Array,
    slices_dict: Dict[str, Dict[str, Any]],
    key: str,
    new_values: Array
) -> Array:
    """Update values for a specific key in the flat array.

    Parameters
    ----------
    flat_array : Array
        The flat array to update
    slices_dict : Dict[str, Dict[str, Any]]
        Slice metadata from flatten_pytree
    key : str
        Key to update
    new_values : Array
        New values for the key

    Returns
    -------
    Array
        Updated flat array
    """
    return flat_array
