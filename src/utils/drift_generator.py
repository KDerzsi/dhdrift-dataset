"""Drift generation utilities."""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
from omegaconf import DictConfig


class DriftGenerator:
    """Generate concept drift in district heating datasets."""

    def __init__(self, cfg: DictConfig):
        self.cfg = cfg
        self.output_dir = Path(cfg.data.output_dir) / cfg.output_subdir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def create_base_scenario(self, building_data: Dict[str, pd.Series]) -> pd.Series:
        """Create base scenario without concept drift."""
        aggregated = self._aggregate_timeseries(building_data)
        logging.info(f"Base scenario created with {len(aggregated)} timesteps")
        return aggregated

    def _aggregate_timeseries(self, building_dict: Dict[str, Any]) -> pd.Series:
        """Aggregate all building time series into district heating demand."""
        all_series = []

        for building_id, data in building_dict.items():
            if isinstance(data, dict):  # If dhw and heating are separate
                series = data['dhw'] + data['heating']
            else:
                series = data

            all_series.append(series)

        # Align all series and sum
        if not all_series:
            raise ValueError("No building data to aggregate")

        # Ensure all series have the same index
        aggregated = pd.concat(all_series, axis=1).sum(axis=1)
        return aggregated

    def select_buildings_for_refurbishment(self, building_ids: List[str],
                                           metadata: pd.DataFrame,
                                           percentage: float) -> List[str]:
        """Select buildings for refurbishment weighted by age."""
        ages = []

        for bid in building_ids:
            # Extract numeric ID from building name (e.g., "0_MFH" -> 0)
            try:
                numeric_id = int(bid.split('_')[0])
                age_info = metadata[metadata['id'] == numeric_id]
                if not age_info.empty:
                    ages.append(age_info['age'].iloc[0])
                else:
                    ages.append(50)  # Default age
            except:
                ages.append(50)

        # Weight selection by age (older buildings more likely)
        ages = np.array(ages)
        weights = ages / ages.sum()

        n_refurb = max(1, int(len(building_ids) * percentage))
        selected = np.random.choice(building_ids, size=n_refurb,
                                    replace=False, p=weights)

        return selected.tolist()

    def select_buildings_uniformly(self, building_ids: List[str], percentage: float) -> List[str]:
        """Select buildings for modification with uniform probability."""
        n_select = max(1, int(len(building_ids) * percentage))

        # Ensure not more buildings are selected than available
        if n_select > len(building_ids):
            n_select = len(building_ids)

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

        transition_cfg = self.cfg.drift.transition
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
        simultaneous = self.cfg.drift.get('simultaneous_change', False)
        single_change_point = None
        if simultaneous:
            single_change_point = self._get_weighted_change_point(month_weights)
            change_ts = data_index[single_change_point]
            logging.info(f"Applying all refurbishments at single timestep: {change_ts}")

        for building_id in selected_buildings:
            if building_id not in retrofit_data:
                logging.warning(f"No retrofit data for building {building_id}")
                continue

            change_point = single_change_point if simultaneous else self._get_weighted_change_point(month_weights)
            change_timestamp = data_index[change_point]

            # Determine transition days based on the building's construction year
            try:
                numeric_id = int(building_id.split('_')[0])
                year_info = metadata_df[metadata_df['id'] == numeric_id]
                construction_year = year_info['year'].iloc[0] if not year_info.empty else None
            except (ValueError, IndexError):
                construction_year = None
                logging.warning(f"Could not determine construction year for {building_id}.")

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
                'construction_year': int(construction_year) if construction_year is not None else None,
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
            'type': 'nightsetbacks', 'affected_buildings': [], 'change_points': [],
            'change_timestamps': [], 'transition_type': 'instantaneous'
        }

        simultaneous = self.cfg.drift.get('simultaneous_change', False)
        single_change_point = self._get_weighted_change_point(month_weights) if simultaneous else None
        if simultaneous: logging.info(f"Applying all night setbacks at single timestep: {data_index[single_change_point]}")

        for building_id in selected_buildings:
            if building_id not in nsb_data:
                logging.warning(f"No night setback data for building {building_id}")
                continue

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
        simultaneous = self.cfg.drift.get('simultaneous_change', False)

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

    def apply_combined_drift(self, initial_data: Dict, retrofit_data: Dict,
                             expansion_data: Dict, nsb_data: Dict,
                             initial_meta: pd.DataFrame, transition_handler: Any,
                             drift_config: DictConfig) -> Tuple[pd.Series, Dict]:
        """Apply a combination of refurbishment, expansion, and night setback drifts."""
        result_data = initial_data.copy()
        data_index = next(iter(initial_data.values())).index
        metadata = {'type': 'combined', 'refurbishments': {}, 'expansions': {}, 'nightsetbacks': {}}

        # --- 1. Apply Night Setbacks (instantaneous) ---
        if drift_config.nightsetback.get('apply', False):
            logging.info("Applying night setbacks in combined mode...")
            nsb_cfg = drift_config.nightsetback
            selected_for_nsb = self.select_buildings_uniformly(
                list(initial_data.keys()), nsb_cfg.percentage)

            simul = nsb_cfg.get('simultaneous_change', False)
            single_point = self._get_weighted_change_point(drift_config.month_weights) if simul else None

            nsb_meta = {'affected_buildings': [], 'change_points': [], 'change_timestamps': []}
            for bid in selected_for_nsb:
                if bid in nsb_data:
                    cp = single_point if simul else self._get_weighted_change_point(drift_config.month_weights)
                    # Apply instantaneous change directly to the (potentially already refurbished) data
                    current_series = result_data[bid].copy()
                    current_series.iloc[cp:] = nsb_data[bid].iloc[cp:]
                    result_data[bid] = current_series

                    nsb_meta['affected_buildings'].append(bid)
                    nsb_meta['change_points'].append(int(cp))
                    nsb_meta['change_timestamps'].append(data_index[cp])
            metadata['nightsetbacks'] = nsb_meta

        # --- 2. Apply Refurbishments (with transition) ---
        if drift_config.refurbishment.get('apply', False):
            logging.info("Applying refurbishments in combined mode...")
            refurb_cfg = drift_config.refurbishment
            selected_for_refurb = self.select_buildings_for_refurbishment(
                list(initial_data.keys()), initial_meta, refurb_cfg.percentage)

            transition_cfg = refurb_cfg.transition
            days_map = {item['year']: item['duration'] for item in transition_cfg.get('days_map', [])}
            default_days = transition_cfg.get('default_days', 30)

            simul = refurb_cfg.get('simultaneous_change', False)
            single_point = self._get_weighted_change_point(drift_config.month_weights) if simul else None

            refurb_meta = {'affected_buildings': [], 'change_points': [], 'change_timestamps': [], 'transition_details': []}
            for bid in selected_for_refurb:
                if bid in retrofit_data:
                    cp = single_point if simul else self._get_weighted_change_point(drift_config.month_weights)

                try:
                    numeric_id = int(bid.split('_')[0])
                    year_info = initial_meta[initial_meta['id'] == numeric_id]
                    construction_year = year_info['year'].iloc[0] if not year_info.empty else None
                except (ValueError, IndexError):
                    construction_year = None

                transition_days = days_map.get(construction_year, default_days)

                result_data[bid] = transition_handler.apply_transition(
                    result_data[bid], retrofit_data[bid], cp, transition_days=transition_days
                )
                refurb_meta['affected_buildings'].append(bid)
                refurb_meta['change_points'].append(int(cp))
                refurb_meta['change_timestamps'].append(data_index[cp])
                refurb_meta['transition_details'].append({
                    'building_id': bid,
                    'construction_year': int(construction_year) if construction_year is not None else None,
                    'transition_days': transition_days
                })

            metadata['refurbishments'] = refurb_meta

        # --- 3. Apply Expansions (instantaneous) ---
        if drift_config.expansion.get('apply', False):
            logging.info("Applying expansions in combined mode...")
            exp_cfg = drift_config.expansion
            n_exp = int(len(expansion_data) * exp_cfg.percentage)
            exp_keys = sorted(list(expansion_data.keys()))
            selected_exp = np.random.choice(exp_keys, size=n_exp, replace=False)

            simul = exp_cfg.get('simultaneous_change', False)
            single_point = self._get_weighted_change_point(drift_config.month_weights) if simul else None

            exp_meta = {'new_buildings': [], 'connection_points': [], 'connection_timestamps': []}
            for bid in selected_exp:
                cp = single_point if simul else self._get_weighted_change_point(drift_config.month_weights)
                mod_series = expansion_data[bid].copy()
                mod_series.iloc[:cp] = 0
                result_data[bid] = mod_series
                exp_meta['new_buildings'].append(bid)
                exp_meta['connection_points'].append(int(cp))
                exp_meta['connection_timestamps'].append(data_index[cp])
            metadata['expansions'] = exp_meta

        return self._aggregate_timeseries(result_data), metadata

    def save_dataset(self, scenario_name: str, data: pd.Series, metadata: Dict):
        """Save dataset and metadata."""
        # Save time series
        output_path = self.output_dir / f"{scenario_name}.csv"

        data.name = "heat load"

        data.to_csv(output_path, index=True, index_label="timestamp")
        logging.info(f"Saved time series to: {output_path}")

        # Save metadata
        if self.cfg.save_metadata:
            metadata_path = self.output_dir / f"{scenario_name}_metadata.json"
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2, default=str)
            logging.debug(f"Saved metadata to: {metadata_path}")