"""Combine multiple Tokens objects for dataset accumulation."""

from typing import Optional

import jax.numpy as jnp
from jaxtyping import Array

from .tokens import Tokens


def combine_tokens(tokens1: Tokens, tokens2: Tokens) -> Tokens:
    """
    Combine two Tokens objects by concatenating samples and padding tokens.

    Parameters
    ----------
    tokens1 : Tokens
        First Tokens object
    tokens2 : Tokens
        Second Tokens object

    Returns
    -------
    Tokens
        Combined Tokens with concatenated samples and padded tokens

    Raises
    ------
    ValueError
        If tokens have different key_order or independence specs
    ValueError
        If one has functional_inputs and the other doesn't
    """
    raise NotImplementedError("combine_tokens not yet implemented")
