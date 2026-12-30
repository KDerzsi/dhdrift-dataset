"""Data loading utilities."""

import logging
from pathlib import Path
from typing import Dict

import pandas as pd
from omegaconf import DictConfig


class DataLoader:
    """Handle loading of building data and configurations."""

    def __init__(self, cfg: DictConfig):
        self.cfg = cfg
        self.input_dir = Path(cfg.data.raw_dir)
        self.meta_dir = Path(cfg.data.meta_dir)

        # Create a timestamp index for the data using given start and end dates
        self.date_index = pd.date_range(
            start=cfg.start_timestamp,
            end=cfg.end_timestamp,
            freq=cfg.time_resolution,
        )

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
        """Load space heating and hot water profiles from a specific subfolder."""
        data_dir = self.input_dir / subfolder

        # The order of the files has an effect on the random selection of buildings.
        # Sorting makes it independent of the operating system.
        building_files = sorted(data_dir.glob("*.xlsx"), key=lambda path: path.name)
        if not building_files:
            raise FileNotFoundError(f"No building files found in {data_dir}")

        building_data = {}
        for file_path in building_files:
            building_id = file_path.stem  # e.g., "0_MFH"
            building_data[building_id] = self._load_building_file(file_path)
            logging.debug(f"Loaded data for building {building_id}")

        logging.info(f"Loaded time series for {len(building_data)} buildings from {data_dir}")
        return building_data

    def _load_building_file(self, file_path: Path) -> pd.DataFrame:
        """Load the profiles of a single building."""
        sheets = pd.read_excel(
            file_path,
            sheet_name=['heating', 'dhw'],
            header=None,
            decimal=',',
            skiprows=1,
        )

        for name, sheet in sheets.items():
            if len(sheet) != len(self.date_index):
                raise ValueError(
                    f"Data length mismatch in sheet '{name}' of {file_path}. "
                    f"Expected {len(self.date_index)}, found {len(sheet)}."
                )

        return pd.DataFrame(
            {
                'space_heating_w': sheets['heating'].iloc[:, 0].values,
                'domestic_hot_water_w': sheets['dhw'].iloc[:, 0].values,
            },
            index=self.date_index,
        )

    @staticmethod
    def get_total_demand(building_data: Dict[str, pd.DataFrame]) -> Dict[str, pd.Series]:
        """Sum up space heating and hot water of each building."""
        return {
            building_id: data['space_heating_w'] + data['domestic_hot_water_w']
            for building_id, data in building_data.items()
        }
