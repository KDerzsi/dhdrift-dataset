"""Data loading utilities."""

import logging
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
from omegaconf import DictConfig


class DataLoader:
    """Handle loading of building data and configurations."""

    def __init__(self, cfg: DictConfig):
        self.cfg = cfg
        self.input_dir = Path(cfg.data.input_dir)
        self.meta_dir = Path(cfg.data.meta_dir)

    def load_metadata(self, subfolder: str) -> pd.DataFrame:
        """Load building metadata for a specific subfolder."""
        meta_path = self.meta_dir / f"{subfolder}.csv"

        logging.debug(f"Loading metadata from: {meta_path}")
        metadata = pd.read_csv(meta_path, sep=';')

        # Calculate building age if year is present
        if 'year' in metadata.columns:
            current_year = 2024
            metadata['age'] = current_year - metadata['year']

        return metadata

    def load_building_data(self, subfolder: str) -> Dict[str, pd.DataFrame]:
        """Load building time series data from a specific subfolder."""
        data_dir = self.input_dir / subfolder

        building_files = list(data_dir.glob("*.xlsx"))
        logging.debug(f"Found {len(building_files)} building files in {data_dir}")

        building_data = {}

        # Create a timestamp index for the data using given start and end dates
        try:
            date_index = pd.date_range(
                start=self.cfg.start_timestamp,
                end=self.cfg.end_timestamp,
                freq=self.cfg.time_resolution,
            )
            total_timesteps = len(date_index)
            logging.info(f"Generated date range with {total_timesteps} timesteps.")
        except AttributeError:
            logging.error("start_timestamp, end_timestamp, or time_resolution not defined in config.")
            return {}

        for file_path in building_files:
            building_id = file_path.stem  # e.g., "0_MFH"

            try:
                # Load sheets
                dhw_data = pd.read_excel(
                    file_path,
                    sheet_name='dhw',
                    header=None,
                    decimal=',',
                    skiprows=1,
                )
                heating_data = pd.read_excel(
                    file_path,
                    sheet_name='heating',
                    header=None,
                    decimal=',',
                    skiprows=1,
                )

                if len(dhw_data) != total_timesteps:
                    logging.warning(f"Data length mismatch for {building_id}. Expected {total_timesteps}, "
                                    f"found {len(dhw_data)}. Skipping file.")
                    continue

                if self.cfg.use_total_demand:
                    total_demand_values = dhw_data.iloc[:, 0] + heating_data.iloc[:, 0]
                    building_data[building_id] = pd.Series(total_demand_values.values, index=date_index)
                else:
                    building_data[building_id] = {
                        'dhw': pd.Series(dhw_data.iloc[:, 0].values, index=date_index),
                        'heating': pd.Series(heating_data.iloc[:, 0].values, index=date_index)
                    }
                logging.debug(f"Loaded data for building {building_id}")

            except Exception as e:
                logging.error(f"Error loading data for building {building_id}: {e}")
                continue

        return building_data

    def get_building_ids_by_age_range(self, metadata: pd.DataFrame,
                                      min_year: Optional[int] = None,
                                      max_year: Optional[int] = None) -> List[str]:
        """Get building IDs filtered by construction year."""
        filtered = metadata

        if min_year is not None:
            filtered = filtered[filtered['year'] >= min_year]
        if max_year is not None:
            filtered = filtered[filtered['year'] <= max_year]

        # Return as "id_building" format
        return [f"{row['id']}_{row['building']}" for _, row in filtered.iterrows()]