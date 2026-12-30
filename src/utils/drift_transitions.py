"""Transition handling utilities."""

import numpy as np
import pandas as pd
from scipy.special import expit
from omegaconf import DictConfig
from typing import Optional


class TransitionHandler:
    """Handle transitions between building states."""

    def __init__(self, cfg: DictConfig):
        self.cfg = cfg

    def apply_transition(self, old_series: pd.Series, new_series: pd.Series,
                         change_point: int, transition_days: Optional[int] = None) -> pd.Series:
        """Apply transition between old and new building state."""
        transition_type = self.cfg.drift.transition.type
        if transition_days is None:
            transition_days = self.cfg.drift.transition.get('default_days', 30)

        result = old_series.copy()
        transition_hours = transition_days * 24

        if transition_type == "linear":
            result = self._linear_transition(
                old_series, new_series, change_point, transition_hours
            )
        elif transition_type == "sigmoid":
            result = self._sigmoid_transition(
                old_series, new_series, change_point, transition_hours
            )
        else:
            raise ValueError(f"Unknown transition type: {transition_type}")

        # After transition, use new series
        end_transition = change_point + transition_hours
        if end_transition < len(result):
            result.iloc[end_transition:] = new_series.iloc[end_transition:]

        return result

    def _linear_transition(self, old_series: pd.Series, new_series: pd.Series,
                           change_point: int, transition_hours: int) -> pd.Series:
        """Apply linear interpolation transition."""
        result = old_series.copy()

        for i in range(transition_hours):
            weight = i / transition_hours
            idx = change_point + i
            if idx < len(result):
                result.iloc[idx] = (1 - weight) * old_series.iloc[idx] + weight * new_series.iloc[idx]

        return result

    def _sigmoid_transition(self, old_series: pd.Series, new_series: pd.Series,
                            change_point: int, transition_hours: int) -> pd.Series:
        """Apply sigmoid transition."""
        result = old_series.copy()

        # Create sigmoid weights
        x = np.linspace(-6, 6, transition_hours)
        weights = expit(x)

        for i in range(transition_hours):
            idx = change_point + i
            if idx < len(result):
                result.iloc[idx] = (1 - weights[i]) * old_series.iloc[idx] + weights[i] * new_series.iloc[idx]

        return result