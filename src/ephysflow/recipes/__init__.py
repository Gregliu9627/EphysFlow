"""Standard CPU-fast downstream recipes driven strictly by `CanonicalEphysBundle`."""

from .standard_recipes import AVAILABLE_RECIPES, run_standard_recipe

__all__ = ["AVAILABLE_RECIPES", "run_standard_recipe"]
