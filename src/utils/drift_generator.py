"""Drift generation utilities."""

import logging
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from omegaconf import DictConfig


class DriftGenerator:
    """Generate concept drift in district heating datasets."""

    def __init__(self, cfg: DictConfig, scenario_cfg: DictConfig):
        self.cfg = cfg
        self.scenario_cfg = scenario_cfg

    @classmethod
    def create_base_scenario(cls, building_data: Dict[str, pd.Series]) -> pd.Series:
        """Create base scenario without concept drift."""
        aggregated = cls._aggregate_timeseries(building_data)
        logging.info(f"Base scenario created with {len(aggregated)} timesteps")
        return aggregated

    @staticmethod
    def _aggregate_timeseries(building_dict: Dict[str, pd.Series]) -> pd.Series:
        """Aggregate all building time series into district heating demand."""
        all_series = list(building_dict.values())

        # Align all series and sum
        if not all_series:
            raise ValueError("No building data to aggregate")

        # Ensure all series have the same index
        aggregated = pd.concat(all_series, axis=1).sum(axis=1)
        return aggregated

    @staticmethod
    def get_building_attribute(metadata: pd.DataFrame, building_id: str, attribute: str) -> Any:
        """Get an attribute of a building from the metadata."""
        numeric_id = int(building_id.split('_')[0])  # e.g., "0_MFH" -> 0
        return metadata.loc[metadata['id'] == numeric_id, attribute].iloc[0]

    def select_buildings_for_refurbishment(self, building_ids: List[str],
                                           metadata: pd.DataFrame,
                                           percentage: float) -> List[str]:
        """Select buildings for refurbishment weighted by age."""
        ages = np.array([
            self.get_building_attribute(metadata, bid, 'age') for bid in building_ids
        ])

        # Weight selection by age (older buildings more likely)
        weights = ages / ages.sum()

        n_refurb = max(1, int(len(building_ids) * percentage))
        selected = np.random.choice(building_ids, size=n_refurb,
                                    replace=False, p=weights)

        return selected.tolist()

    def select_buildings_uniformly(self, building_ids: List[str], percentage: float) -> List[str]:
        """Select buildings for modification with uniform probability."""
        n_select = max(1, int(len(building_ids) * percentage))
        selected = np.random.choice(building_ids, size=n_select, replace=False)
        return selected.tolist()

    def _get_weighted_change_point(self, month_weights: Dict[int, float]) -> int:
        """Select change point based on monthly weights in year 2."""

        # Dynamically calculate hours in the first year to handle leap years
        start_date = pd.to_datetime(self.cfg.start_timestamp)
        first_year = start_date.year
        is_leap = (first_year % 4 == 0 and first_year % 100 != 0) or (first_year % 400 == 0)
        hours_in_first_year = 366 * 24 if is_leap else 365 * 24

        year_start = hours_in_first_year  # Start of year 2

        daily_weights = []
        for day in range(365):
            month = ((day // 30) % 12) + 1
            weight = month_weights.get(month, 1.0)
            daily_weights.append(weight)

        # Normalize weights
        daily_weights = np.array(daily_weights)
        daily_weights = daily_weights / daily_weights.sum()

        # Select day
        selected_day = np.random.choice(365, p=daily_weights)
        return year_start + selected_day * 24  # Convert to hourly timestep

    def apply_refurbishments(self, initial_data: Dict, retrofit_data: Dict,
                             selected_buildings: List[str],
                             metadata_df: pd.DataFrame,
                             transition_handler: Any,
                             month_weights: Dict) -> Tuple[pd.Series, Dict]:
        """Apply refurbishments to selected buildings."""
        result_data = initial_data.copy()
        data_index = next(iter(initial_data.values())).index

        transition_cfg = self.scenario_cfg.transition
        days_map = {item['year']: item['duration'] for item in transition_cfg.get('days_map', [])}
        default_days = transition_cfg.get('default_days', 30)

        metadata = {
            'type': 'refurbishment',
            'affected_buildings': [],
            'change_points': [],
            'change_timestamps': [],
            'transition_type': transition_cfg.type,
            'transition_details': []  # Store per-building transition info
        }

        # Check for simultaneous change flag
        simultaneous = self.scenario_cfg.get('simultaneous_change', False)
        single_change_point = None
        if simultaneous:
            single_change_point = self._get_weighted_change_point(month_weights)
            change_ts = data_index[single_change_point]
            logging.info(f"Applying all refurbishments at single timestep: {change_ts}")

        for building_id in selected_buildings:
            change_point = single_change_point if simultaneous else self._get_weighted_change_point(month_weights)
            change_timestamp = data_index[change_point]

            # Determine transition days based on the building's construction year
            construction_year = self.get_building_attribute(metadata_df, building_id, 'year')
            transition_days = days_map.get(construction_year, default_days)

            # Apply transition with the specific duration for this building
            transitioned = transition_handler.apply_transition(
                initial_data[building_id],
                retrofit_data[building_id],
                change_point,
                transition_days=transition_days
            )
            result_data[building_id] = transitioned

            metadata['affected_buildings'].append(building_id)
            metadata['change_points'].append(int(change_point))
            metadata['change_timestamps'].append(change_timestamp)
            metadata['transition_details'].append({
                'building_id': building_id,
                'construction_year': int(construction_year),
                'transition_days': transition_days
            })

            logging.debug(
                f"Applied refurbishment to {building_id} at {change_timestamp} with a {transition_days}-day transition.")

        aggregated = self._aggregate_timeseries(result_data)
        return aggregated, metadata

    def apply_night_setback(self, initial_data: Dict, nsb_data: Dict,
                            selected_buildings: List[str],
                            month_weights: Dict) -> Tuple[pd.Series, Dict]:
        """Apply instantaneous night setback changes to selected buildings."""
        result_data = initial_data.copy()
        data_index = next(iter(initial_data.values())).index
        metadata = {
            'type': 'night_setback', 'affected_buildings': [], 'change_points': [],
            'change_timestamps': [], 'transition_type': 'instantaneous'
        }

        simultaneous = self.scenario_cfg.get('simultaneous_change', False)
        single_change_point = self._get_weighted_change_point(month_weights) if simultaneous else None
        if simultaneous: logging.info(f"Applying all night setbacks at single timestep: {data_index[single_change_point]}")

        for building_id in selected_buildings:
            change_point = single_change_point if simultaneous else self._get_weighted_change_point(month_weights)
            change_timestamp = data_index[change_point]

            modified_series = initial_data[building_id].copy()
            modified_series.iloc[change_point:] = nsb_data[building_id].iloc[change_point:]
            result_data[building_id] = modified_series

            metadata['affected_buildings'].append(building_id)
            metadata['change_points'].append(int(change_point))
            metadata['change_timestamps'].append(change_timestamp)

        return self._aggregate_timeseries(result_data), metadata

    def apply_grid_expansion(self, initial_data: Dict, expansion_data: Dict,
                             month_weights: Dict) -> Tuple[pd.Series, Dict]:
        """Apply grid expansion by adding new buildings."""
        result_data = initial_data.copy()
        data_index = next(iter(initial_data.values())).index

        metadata = {
            'type': 'expansion',
            'new_buildings': [],
            'connection_points': [],
            'connection_timestamps': []
        }

        # Check for simultaneous change flag
        simultaneous = self.scenario_cfg.get('simultaneous_change', False)

        single_connection_point = None
        if simultaneous:
            single_connection_point = self._get_weighted_change_point(month_weights)
            conn_ts = data_index[single_connection_point]
            logging.info(f"Connecting all new buildings at single timestep: {conn_ts}")

        for building_id, data in expansion_data.items():
            # Get connection point based on the mode (single or per-building)
            if simultaneous:
                connection_point = single_connection_point
            else:
                connection_point = self._get_weighted_change_point(month_weights)

            connection_timestamp = data_index[connection_point]

            # Create series (zero before connection)
            modified_series = data.copy()
            modified_series.iloc[:connection_point] = 0

            result_data[building_id] = modified_series

            metadata['new_buildings'].append(building_id)
            metadata['connection_points'].append(int(connection_point))
            metadata['connection_timestamps'].append(connection_timestamp)

            logging.debug(f"Added building {building_id} at timestep {connection_point} ({connection_timestamp})")

        aggregated = self._aggregate_timeseries(result_data)
        return aggregated, metadata
