"""Pipelines for processing datasets for use with the estimators."""

from tfmpe.preprocessing.flatten import flatten_pytree, update_flat_array

__all__ = ["flatten_pytree", "update_flat_array"]