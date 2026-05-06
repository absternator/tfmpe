"""Configuration for transformer architecture."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable
from typing import Literal

import jax
import jax.numpy as jnp
from flax import nnx
from flax.typing import Sharding


def to_spec(sharding: Sharding):
    """Return None for all-None sharding tuples, P(*sharding) otherwise.

    JAX rejects any PartitionSpec (even P(None, None)) without an active
    mesh context, so callers must pass None when no sharding is desired.
    """
    return None if all(x is None for x in sharding) else jax.P(*sharding)

class ShardMode(Enum):
    FSDP = "data"
    TP = "model"



@dataclass(slots=True, frozen=True)
class ShardingConfig:
    data: Sharding
    attn_kernel: Sharding
    attn_bias: Sharding
    attn_qk_activation: Sharding
    fc1_kernel: Sharding
    fc1_bias: Sharding
    fc2_kernel: Sharding
    fc2_bias: Sharding
    activation: Sharding
    norm: Sharding
    emb_kernel: Sharding
    attn_out: Sharding
    fc_out_kernel: Sharding
    fc_out_bias: Sharding

    @staticmethod
    def no_sharding():
        return ShardingConfig.default(False, False)

    @staticmethod
    def default(use_fsdp: bool, use_tp: bool):
        fsdp = ShardMode.FSDP.value if use_fsdp else None
        tp = ShardMode.TP.value if use_tp else None
        return ShardingConfig(
            data=(fsdp,),
            attn_kernel=(tp, fsdp),
            attn_bias=(tp,),
            attn_qk_activation=(fsdp, tp),
            attn_out=(fsdp, None, tp, None),
            fc1_kernel=(fsdp, tp),
            fc1_bias=(tp,),
            fc2_kernel=(tp, fsdp),
            fc2_bias=(tp,),
            fc_out_kernel=(None, tp),
            fc_out_bias=(None, tp),
            activation=(fsdp, None, tp),
            norm=(tp,),
            emb_kernel=(None, tp),
        )


@dataclass
class TransformerConfig:
    """Configuration container for transformer architecture parameters.

    This dataclass holds all configuration parameters needed to initialize
    a transformer model. It provides sensible defaults and validates that
    the latent dimension is divisible by the number of attention heads.

    Attributes
    ----------
    latent_dim : int
        Hidden dimension size for transformer layers
    n_encoder : int
        Number of encoder transformer blocks
    n_heads : int
        Number of attention heads in multi-head attention
    n_ff : int
        Number of sequential feedforward layers in MLP blocks
    label_dim : int
        Dimension for label embeddings
    label_dim : int
        Dimension for positional embeddings
    index_out_dim : int
        Output dimension for index embeddings
    dropout : float
        Dropout rate for regularization
    activation : Callable
        Activation function for feedforward layers (e.g., nnx.relu)

    Raises
    ------
    ValueError
        If latent_dim is not divisible by n_heads
    """

    latent_dim: int = 128
    n_encoder: int = 2
    n_heads: int = 4
    n_ff: int = 2
    label_dim: int = 32
    index_out_dim: int = 64
    pos_dim: int = 8
    max_positions: int = 128
    group_dim: int = 8
    max_groups: int = 128
    dropout: float = 0.0
    attention: Literal['linear'] | Literal['softmax'] | Literal['cudnn'] = 'cudnn'
    activation: Callable = field(default_factory=lambda: nnx.relu)
    ops_dtype: jnp.dtype = jnp.bfloat16
    sensitive_ops_dtype: jnp.dtype = jnp.bfloat16
    sharding_config: ShardingConfig = field(default_factory=ShardingConfig.no_sharding)

    def __post_init__(self) -> None:
        """Validate configuration after initialization.

        Raises
        ------
        ValueError
            If latent_dim is not divisible by n_heads
        """
        if self.latent_dim % self.n_heads != 0:
            raise ValueError(
                f"latent_dim ({self.latent_dim}) must be divisible by "
                f"n_heads ({self.n_heads})"
            )
