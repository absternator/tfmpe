"""Encoder and decoder blocks for transformer architecture."""

from typing import Callable, Optional

import jax
import jax.numpy as jnp
from flax.typing import Sharding
from jaxtyping import Array
from flax import nnx
from flax.nnx.nn.attention import dot_product_attention
from flax.nnx.nn.linear import default_bias_init, default_kernel_init
from .config import ShardingConfig, TransformerConfig, to_spec
from .linear_attention import linear_attention
from functools import partial
from flax.nnx import rnglib
from flax.nnx.module import Module, first_from
from flax.nnx.nn.attention import combine_masks


def cudnn_attention(
    query: Array,
    key: Array,
    value: Array,
    mask: Array | None = None,
    **kwargs,
) -> Array:
    """Flash attention via cuDNN backend.

    Accepts either a 1-D integer array of shape (batch,) as seq lengths
    (varlen path, no dense mask materialized) or a boolean mask
    (batch, 1, q_len, kv_len) for the standard path.
    Discards Flax-specific kwargs (dropout_rng, dropout_rate, etc.).
    """
    if mask is not None:
        # Varlen flash attention: seq_lengths avoids any dense mask
        return jax.nn.dot_product_attention(
            query, key, value,
            query_seq_lengths=mask,
            key_value_seq_lengths=mask,
            implementation="cudnn",
        )
    return jax.nn.dot_product_attention(
        query, key, value, mask=mask, implementation="cudnn"
    )

class FFLayer(nnx.Module):
    """Single feedforward layer with linear, dropout, and activation.

    Attributes
    ----------
    linear : nnx.Linear
        Linear transformation layer
    dropout : nnx.Dropout
        Dropout regularization
    activation : Callable
        Activation function (e.g., nnx.relu)
    """

    activation: Callable

    def __init__(
        self,
        dim: int,
        dropout: float,
        activation: Callable,
        rngs: nnx.Rngs,
        sharding_config: ShardingConfig,
        dtype: jnp.dtype = jnp.float32,
    ) -> None:
        """Initialize feedforward layer.

        Parameters
        ----------
        dim : int
            Feature dimension (input and output)
        dropout : float
            Dropout rate
        activation : Callable
            Activation function
        rngs : nnx.Rngs
            Random number generator state
        dtype : jnp.dtype
            Dtype for linear layer parameters
        """
        self.linear = nnx.Linear(dim, dim, dtype=dtype, rngs=rngs,
                                 kernel_init=partial(default_kernel_init, out_sharding=to_spec(sharding_config.fc1_kernel)),
                                 bias_init=partial(default_bias_init, out_sharding=to_spec(sharding_config.fc1_bias)))
        self.dropout = nnx.Dropout(dropout, rngs=rngs)
        self.activation = activation

    def __call__(self, x: Array, shd: Sharding) -> Array:
        """Apply feedforward transformation.

        Parameters
        ----------
        x : Array
            Input array of shape (..., dim)
        shd : Sharding
            Sharding configuration

        Returns
        -------
        Array
            Output array of shape (..., dim)
        """
        x = self.linear(x, out_sharding=to_spec(shd))
        x = self.dropout(x)
        x = self.activation(x)
        return x


class MLP(nnx.Module):
    """Multi-layer feedforward network.

    Applies sequential feedforward layers with dropout and activation
    functions. Maintains input shape through the network.

    Attributes
    ----------
    n_layers : int
        Number of feedforward layers
    layers : nnx.Module
        Vmapped FFLayer modules
    """

    n_layers: int

    def __init__(
        self,
        config: TransformerConfig,
        rngs: nnx.Rngs,
    ) -> None:
        """Initialize MLP network.

        Parameters
        ----------
        config : TransformerConfig
            Configuration containing latent_dim, n_ff, dropout, activation
        rngs : nnx.Rngs
            Random number generator state
        """
        n_ff = config.n_ff
        dim = config.latent_dim
        dropout = config.dropout
        activation = config.activation
        ops_dtype = config.ops_dtype

        @nnx.split_rngs(splits=n_ff)
        @nnx.vmap(in_axes=(0,), out_axes=0)
        def create_layer(rngs: nnx.Rngs) -> FFLayer:
            """Create a single feedforward layer."""
            return FFLayer(dim, dropout, activation, rngs=rngs, dtype=ops_dtype, sharding_config=config.sharding_config)

        self.layers = create_layer(rngs)
        self.n_layers = n_ff

    def __call__(self, x: Array, shd: Sharding) -> Array:
        """Apply MLP transformation.

        Sequentially applies each feedforward layer, preserving input
        shape.

        Parameters
        ----------
        x : Array
            Input array of shape (..., latent_dim)

        Returns
        -------
        Array
            Output array of shape (..., latent_dim)
        """

        @nnx.scan(in_axes=(nnx.Carry, 0), out_axes=nnx.Carry)
        @nnx.remat(
            policy=jax.checkpoint_policies.dots_with_no_batch_dims_saveable,
        )
        def forward(
            x: Array,
            model: FFLayer,
        ) -> Array:
            """Apply a single layer and return updated state."""
            x = model(x, shd=shd)
            return x

        return forward(x, self.layers)

class ShardedMultiHeadAttention(nnx.MultiHeadAttention):
  def __call__(
    self,
    inputs_q: Array,
    inputs_k: Array | None = None,
    inputs_v: Array | None = None,
    *,
    mask: Array | None = None,
    deterministic: bool | None = None,
    rngs: rnglib.Rngs | rnglib.RngStream | None = None,
    sow_weights: bool = False,
    decode: bool | None = None,
    shard_config: ShardingConfig = ShardingConfig.no_sharding(),
  ):
    """Applies multi-head dot product attention on the input data.

    Projects the inputs into multi-headed query, key, and value vectors,
    applies dot-product attention and project the results to an output vector.

    If both inputs_k and inputs_v are None, they will both copy the value of
    inputs_q (self attention).
    If only inputs_v is None, it will copy the value of inputs_k.

    Args:
      inputs_q: input queries of shape `[batch_sizes..., length, features]`.
      inputs_k: key of shape `[batch_sizes..., length, features]`. If None,
        inputs_k will copy the value of inputs_q.
      inputs_v: values of shape `[batch_sizes..., length, features]`. If None,
        inputs_v will copy the value of inputs_k.
      mask: attention mask of shape `[batch_sizes..., num_heads, query_length,
        key/value_length]`. Attention weights are masked out if their
        corresponding mask value is `False`.
      deterministic: if false, the attention weight is masked randomly using
        dropout, whereas if true, the attention weights are deterministic. The
        ``deterministic`` flag passed into the call method will take precedence
        over the ``deterministic`` flag passed into the constructor.
      rngs: rng key. The rng key passed into the call method will take
        precedence over the rng key passed into the constructor.
      sow_weights: if ``True``, the attention weights are sowed into the
        'intermediates' collection.
      decode: whether to prepare and use an autoregressive cache. The ``decode``
        flag passed into the call method will take precedence over the ``decode``
        flag passed into the constructor.

    Returns:
      output of shape `[batch_sizes..., length, features]`.
    """
    if rngs is None:
      rngs = self.rngs
    elif isinstance(rngs, rnglib.Rngs):
      rngs = rngs.dropout

    if inputs_k is None:
      if inputs_v is not None:
        raise ValueError(
          '`inputs_k` cannot be None if `inputs_v` is not None. '
          'To have both `inputs_k` and `inputs_v` be the same value, pass in the '
          'value to `inputs_k` and leave `inputs_v` as None.'
        )
      inputs_k = inputs_q
    if inputs_v is None:
      inputs_v = inputs_k

    if inputs_q.shape[-1] != self.in_features:
      raise ValueError(
        f'Incompatible input dimension, got {inputs_q.shape[-1]} '
        f'but module expects {self.in_features}.'
      )

    query = self.query(inputs_q, out_sharding=to_spec(shard_config.activation))
    key = self.key(inputs_k, out_sharding=to_spec(shard_config.activation))
    value = self.value(inputs_v, out_sharding=to_spec(shard_config.activation))

    if self.normalize_qk:
      assert self.query_ln is not None and self.key_ln is not None
      # Normalizing query and key projections stabilizes training with higher
      # LR. See ViT-22B paper http://arxiv.org/abs/2302.05442 for analysis.
      query = self.query_ln(query)
      key = self.key_ln(key)

    # During fast autoregressive decoding, we feed one position at a time,
    # and cache the keys and values step by step.
    decode = first_from(
      decode,
      self.decode,
      error_msg="""No `decode` argument was provided to MultiHeadAttention
        as either a __call__ argument, class attribute, or nnx.flag.""",
    )

    if decode:
      if (
        self.cached_key is None
        or self.cached_value is None
        or self.cache_index is None
      ):
        raise ValueError(
          'Autoregressive cache not initialized, call ``init_cache`` first.'
        )
      (
        *batch_dims,
        max_length,
        num_kv_heads,
        depth_per_head,
      ) = self.cached_key.shape
      # shape check of cached keys against key input
      expected_shape = tuple(batch_dims) + (1, num_kv_heads, depth_per_head)
      if expected_shape != key.shape:
        raise ValueError(
          'Autoregressive cache shape error, '
          f'expected key shape {expected_shape} instead got {key.shape}.'
        )
      # update key, value caches with our new 1d spatial slices
      cur_index = self.cache_index[...]
      zero = jnp.array(0, dtype=jax.lax.dtype(cur_index.dtype))
      indices = (zero,) * len(batch_dims) + (cur_index, zero, zero)
      key = jax.lax.dynamic_update_slice(self.cached_key[...], key, indices)
      value = jax.lax.dynamic_update_slice(self.cached_value[...], value, indices)
      self.cached_key[...] = key
      self.cached_value[...] = value
      self.cache_index[...] += 1
      # causal mask for cached decoder self-attention:
      # our single query position should only attend to those key
      # positions that have already been generated and cached,
      # not the remaining zero elements.
      mask = combine_masks(
        mask,
        jnp.broadcast_to(
          jnp.arange(max_length) <= cur_index,
          tuple(batch_dims) + (1, 1, max_length),
        ),
      )

    if (
      self.dropout_rate > 0.0
    ):  # Require `deterministic` only if using dropout.
      deterministic = first_from(
        deterministic,
        self.deterministic,
        error_msg="""No `deterministic` argument was provided to MultiHeadAttention
          as either a __call__ argument, class attribute, or nnx.flag.""",
      )
      if not deterministic:
        if rngs is None:
          raise ValueError(
            "'rngs' must be provided to __call__ method if "
            "MultiHeadAttention instance is defined with keep_rngs=False."
          )
        dropout_rng = rngs()
      else:
        dropout_rng = None
    else:
      deterministic = True
      dropout_rng = None

    # apply attention
    x = self.attention_fn(
      query,
      key,
      value,
      mask=mask,
      dropout_rng=dropout_rng,
      dropout_rate=self.dropout_rate,
      broadcast_dropout=self.broadcast_dropout,
      deterministic=deterministic,
      dtype=self.dtype,
      precision=self.precision,
      module=self if sow_weights else None,
    )

    x = jax.reshard(x, to_spec(shard_config.attn_out))
    out = self.out(x, out_sharding=to_spec(shard_config.activation))
    return out


class EncoderBlock(nnx.Module):
    """Self-attention transformer encoder block.

    Applies multi-head self-attention followed by feedforward network,
    with residual connections and layer normalization after each
    sub-layer.

    Attributes
    ----------
    attention : nnx.MultiHeadAttention
        Multi-head self-attention module
    att_norm : nnx.LayerNorm
        Layer normalization after attention
    mlp : MLP
        Feedforward network
    ff_norm : nnx.LayerNorm
        Layer normalization after feedforward
    """

    def __init__(
        self,
        config: TransformerConfig,
        rngs: nnx.Rngs,
        sharding_config: ShardingConfig,
    ) -> None:
        """Initialize encoder block.

        Parameters
        ----------
        config : TransformerConfig
            Configuration containing latent_dim, n_heads, dropout
        rngs : nnx.Rngs
            Random number generator state
        """
        latent_dim = config.latent_dim
        n_heads = config.n_heads

        if config.attention == 'softmax':
            attention_fn = dot_product_attention
        elif config.attention == 'linear':
            attention_fn = linear_attention
        elif config.attention == 'cudnn':
            attention_fn = cudnn_attention
        else:
            raise ValueError(
                "TransformerConfig specifies unknown attention: {config.attention}"
            )

        self.ops_dtype = config.ops_dtype
        self.sensitive_ops_dtype = config.sensitive_ops_dtype

        self.attention = ShardedMultiHeadAttention(
            num_heads=n_heads,
            in_features=latent_dim,
            qkv_features=latent_dim,
            use_bias=False,
            broadcast_dropout=False,
            dropout_rate=config.dropout,
            decode=False,
            dtype=config.sensitive_ops_dtype,
            attention_fn=attention_fn,
            rngs=rngs,
            kernel_init=partial(default_kernel_init, out_sharding=to_spec(sharding_config.attn_kernel)),
            bias_init=partial(default_bias_init, out_sharding=to_spec(sharding_config.attn_bias)),
        )
        self.att_norm = nnx.LayerNorm(
            num_features=latent_dim,
            dtype=config.sensitive_ops_dtype,
            rngs=rngs,
            scale_init=partial(nnx.initializers.ones_init(), out_sharding=to_spec(sharding_config.norm)),
            bias_init=partial(nnx.initializers.zeros_init(), out_sharding=to_spec(sharding_config.norm)),
        )
        self.mlp = MLP(config=config, rngs=rngs)
        self.ff_norm = nnx.LayerNorm(
            num_features=latent_dim,
            dtype=config.sensitive_ops_dtype,
            rngs=rngs,
            scale_init=partial(nnx.initializers.ones_init(), out_sharding=to_spec(sharding_config.norm)),
            bias_init=partial(nnx.initializers.zeros_init(), out_sharding=to_spec(sharding_config.norm)),
        )

    def __call__(
        self,
        x: Array,
        sharding_config: ShardingConfig,
        mask: Optional[Array] = None,
        deterministic: bool = False,
    ) -> Array:
        """Apply encoder block transformation.

        Applies self-attention with residual connection and layer
        normalization, followed by feedforward with residual connection
        and layer normalization.

        Parameters
        ----------
        x : Array
            Input array of shape (..., latent_dim)
        mask : Optional[Array]
            Unused. Linear attention does not support masking.
        deterministic : bool
            If True, disable dropout for deterministic inference.

        Returns
        -------
        Array
            Output array of shape (..., latent_dim)
        """
        # Self-attention with residual and norm
        x_op = x.astype(self.ops_dtype)
        attn_out = self.attention(
            x_op, x_op, x_op, mask=mask, deterministic=deterministic, shard_config=sharding_config
        )
        x = x.astype(self.sensitive_ops_dtype) + attn_out.astype(self.sensitive_ops_dtype)
        x = self.att_norm(x)

        # Feedforward with residual and norm
        ff_out = self.mlp(x.astype(self.ops_dtype), shd=sharding_config.activation)
        x = x.astype(self.sensitive_ops_dtype) + ff_out.astype(self.sensitive_ops_dtype)
        x = self.ff_norm(x)

        # Cast back to ops_dtype for scan carry compatibility
        return x.astype(self.ops_dtype)
