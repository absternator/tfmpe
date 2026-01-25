"""Unified parameter data interface.

Provides the Tokens class for consolidating structured parameter handling,
masking, functional inputs, and metadata into a single coherent interface.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import jax.numpy as jnp
from jax.tree_util import register_pytree_node_class
from jaxtyping import Array

from .flatten import flatten_pytree
from .utils import Independence, SliceInfo, Labeller
from .functional_inputs import flatten_functional_inputs
from .masks import build_self_attention_mask
from .reconstruct import decode_pytree, decode_pytree_keys


@register_pytree_node_class
@dataclass
class Tokens:
    """
    Unified container for structured token data.

    Stores all parameters and observations in a single flattened array,
    with metadata for efficient decoding to structured format.

    Attributes
    ----------
    data : Array
        All flattened tokens, shape (*sample_shape, n_total_tokens,
        max_batch_size)
    labels : Array
        Integer labels per token, shape (*sample_shape, n_total_tokens)
    self_attention_mask : Array
        Self-attention mask for all tokens, shape
        (n_total_tokens, n_total_tokens)
    padding_mask : Optional[Array]
        Padding mask, shape (*sample_shape, n_total_tokens)
    functional_inputs : Optional[Array]
        Functional inputs for tokens, shape (*sample_shape,
        n_total_tokens, max_batch_size)
    slices : Dict[str, SliceInfo]
        Metadata per key mapping name to SliceInfo
    labeller : Labeller
        Labeller instance for generating labels for token keys
    independence : Independence
        Independence specification controlling attention patterns between
        tokens. See Independence class for details.
    """

    data: Array
    labels: Array
    self_attention_mask: Array
    padding_mask: Optional[Array]
    functional_inputs: Optional[Array]
    slices: Dict[str, SliceInfo]
    labeller: Labeller
    independence: Optional[Independence] = None

    def with_data(self, data: Array):
        return Tokens(
            data=data,
            labels=self.labels,
            self_attention_mask=self.self_attention_mask,
            padding_mask=self.padding_mask,
            functional_inputs=self.functional_inputs,
            slices=self.slices,
            labeller=self.labeller,
            independence=self.independence
        )

    @property
    def sample_shape(self) -> Tuple[int, ...]:
        """
        Get sample shape from data array.

        Returns
        -------
        Tuple[int, ...]
            Shape of sample dimensions
        """
        sample_ndims = len(self.data.shape) - 2  # Remove event and batch
        return self.data.shape[:sample_ndims]

    @property
    def key_order(self) -> List[str]:
        """
        Get ordered list of keys from slices.

        Returns
        -------
        List[str]
            Ordered list of key names (matches slice offset order)
        """
        return list(self.slices.keys())

    @classmethod
    def from_pytree(
        cls,
        data: Dict[str, Array],
        labeller: Optional[Labeller] = None,
        independence: Optional[Independence] = None,
        functional_inputs: Optional[Dict[str, Array]] = None,
        sample_ndims: int = 1,
        batch_ndims: Optional[Dict[str, int]] = None,
    ) -> 'Tokens':
        """
        Create Tokens from structured PyTree.

        All keys in data are flattened into a single token array.

        Parameters
        ----------
        data : Dict[str, Array]
            Dictionary of parameter arrays. Each array should have shape
            (*sample_dims, *event_dims, *batch_dims).
        labeller : Optional[Labeller], optional
            Labeller instance for generating consistent labels across tokens.
            If None, creates a default labeller with sequential indices.
        independence : Optional[Independence], optional
            Independence specification controlling attention patterns between
            tokens. If None, creates default Independence().
        functional_inputs : Optional[Dict[str, Array]], optional
            Dictionary of functional input arrays matching data structure
        sample_ndims : int, optional
            Number of leading sample dimensions. Default is 0.
        batch_ndims : Optional[Dict[str, int]], optional
            Number of trailing batch dimensions for each key.
            If None, defaults to 1 for all keys.

        Returns
        -------
        Tokens
            Unified token object with all data and metadata
        """
        # Default batch_ndims to 1 for all keys
        if batch_ndims is None:
            batch_ndims = {key: 1 for key in data.keys()}

        # Create default labeller if not provided
        if labeller is None:
            labeller = Labeller.for_keys(list(data.keys()))

        # Create default independence if not provided
        if independence is None:
            independence = Independence()

        # Flatten the PyTree
        flat_data, slices = flatten_pytree(
            data,
            sample_ndims=sample_ndims,
            batch_ndims=batch_ndims
        )

        # Build labels array
        total_tokens = flat_data.shape[sample_ndims]
        sample_shape = flat_data.shape[:sample_ndims]

        # Generate labels using Labeller
        labels_1d = labeller.label(slices)

        # Broadcast to sample shape if needed
        if sample_ndims > 0:
            # Expand dims and broadcast
            for _ in range(sample_ndims):
                labels_1d = jnp.expand_dims(labels_1d, 0)
            broadcast_shape = sample_shape + (total_tokens,)
            labels = jnp.broadcast_to(labels_1d, broadcast_shape)
        else:
            labels = labels_1d

        # Build self-attention mask
        self_attention_mask = build_self_attention_mask(
            slices,
            independence
        )

        # Flatten functional inputs if provided
        func_inputs_flat = None
        if functional_inputs is not None:
            func_inputs_flat = flatten_functional_inputs(
                functional_inputs,
                slices,
                sample_ndims=sample_ndims
            )

        return cls(
            data=flat_data,
            labels=labels,
            self_attention_mask=self_attention_mask,
            padding_mask=None,
            functional_inputs=func_inputs_flat,
            slices=slices,
            labeller=labeller,
            independence=independence
        )

    def decode(self, flat_array: Optional[Array] = None) -> Dict[str, Array]:
        """
        Reconstruct PyTree from flat array.

        If flat_array is None, uses self.data.

        Parameters
        ----------
        flat_array : Optional[Array], optional
            Flat array to decode. If None, uses self.data.

        Returns
        -------
        Dict[str, Array]
            Dictionary of reconstructed arrays
        """
        if flat_array is None:
            flat_array = self.data

        return decode_pytree(
            flat_array,
            self.slices,
            self.sample_shape,
            is_subset=False
        )

    def decode_keys(
        self,
        flat_array: Array,
        keys: List[str]
    ) -> Dict[str, Array]:
        """
        Reconstruct only specified keys from flat array.

        Useful when target_keys is a subset of all keys.

        Parameters
        ----------
        flat_array : Array
            Flat array to decode
        keys : List[str]
            List of keys to reconstruct

        Returns
        -------
        Dict[str, Array]
            Dictionary containing only the specified keys
        """
        return decode_pytree_keys(
            flat_array,
            self.slices,
            self.sample_shape,
            keys
        )

    def tree_flatten(self) -> Tuple[Tuple, Dict[str, Any]]:
        """
        Flatten Tokens for JAX PyTree operations.

        Returns
        -------
        Tuple[Tuple, Dict[str, Any]]
            (children, aux_data) where children are arrays with sample
            dimension that get transformed by tree.map, and aux_data
            contains static metadata
        """
        children = (
            self.data,
            self.labels,
            self.padding_mask,
            self.functional_inputs
        )
        aux_data = {
            'self_attention_mask': self.self_attention_mask,
            'slices': self.slices,
            'labeller': self.labeller,
            'independence': self.independence
        }
        return (children, aux_data)

    @classmethod
    def tree_unflatten(
        cls,
        aux_data: Dict[str, Any],
        children: Tuple
    ) -> 'Tokens':
        """
        Unflatten Tokens from JAX PyTree operations.

        Parameters
        ----------
        aux_data : Dict[str, Any]
            Static metadata
        children : Tuple
            Arrays with sample dimension

        Returns
        -------
        Tokens
            Reconstructed Tokens object
        """
        return cls(
            data=children[0],
            labels=children[1],
            padding_mask=children[2],
            functional_inputs=children[3],
            **aux_data
        )
