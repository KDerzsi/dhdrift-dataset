"""Dataset formatting and output utilities."""

import json
import logging
import shutil
from io import StringIO
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from omegaconf import DictConfig

LABEL_COLUMNS = ["filename", "scenario", "scenario_severity", "timestamp", "event_type"]


class DatasetFormatter:
    """Convert the generated data to the structure of the published dataset."""

    def __init__(self, cfg: DictConfig, output_dir: Path):
        self.cfg = cfg
        self.output_dir = output_dir
        self.benchmark_dir = self.output_dir / "benchmark_data"
        self.heat_load_dir = self.benchmark_dir / "heat_load"
        self.metadata_dir = self.output_dir / "metadata"
        self.supplementary_dir = self.output_dir / "supplementary_data"

        self.published_end = pd.Timestamp(cfg.published_end_timestamp)
        self.labels: List[Dict[str, Any]] = []

    def save_scenario(self, scenario_id: str, name: str, data: pd.Series,
                      metadata: Dict[str, Any], id_suffix: str):
        """Save the heat load series and the metadata of a single run."""
        # Save time series
        data_path = self.heat_load_dir / scenario_id / f"{name}.csv"
        data_path.parent.mkdir(parents=True, exist_ok=True)
        self._format_heat_load(data).to_csv(data_path, index=False, lineterminator="\n")

        # Save metadata
        metadata_path = self.metadata_dir / scenario_id / f"{name}.json"
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        with open(metadata_path, 'w', encoding="utf-8", newline="\n") as f:
            json.dump(self._format_metadata(metadata, id_suffix), f, indent=2, default=str)

        logging.info(f"Saved time series to: {data_path}")

    def add_labels(self, name: str, scenario: str, severity: str, metadata: Dict[str, Any]):
        """Collect the ground truth labels of a single run."""
        # The key depends on the scenario type
        timestamps = metadata.get('change_timestamps') or metadata.get('connection_timestamps')

        unique_timestamps = sorted(set(timestamps))
        published_timestamps = [ts for ts in unique_timestamps if ts <= self.published_end]

        for i, timestamp in enumerate(published_timestamps):
            self.labels.append({
                "filename": f"{name}.csv",
                "scenario": scenario.upper(),
                "scenario_severity": severity.upper(),
                "timestamp": timestamp,
                # First change is the onset of the drift, others are additional steps
                "event_type": "onset" if i == 0 else "step",
            })

    def save_labels(self):
        """Save the ground truth labels of all runs."""
        labels = pd.DataFrame(self.labels, columns=LABEL_COLUMNS)
        labels = labels.sort_values(by="filename", kind="stable")

        output_path = self.benchmark_dir / "ground_truth_labels.csv"
        labels.to_csv(output_path, index=False, lineterminator="\n")
        logging.info(f"Saved {len(labels)} ground truth labels to: {output_path}")

    def save_weather(self, weather_file: Path):
        """Copy the generated weather data to the dataset."""
        output_path = self.benchmark_dir / "weather.csv"
        shutil.copyfile(weather_file, output_path)
        logging.info(f"Saved weather data to: {output_path}")

    def save_single_building_profiles(self, building_data: Dict[str, pd.DataFrame], id_suffix: str):
        """Save the profiles of all buildings from one building set."""
        output_dir = self.supplementary_dir / "single_building_profiles"
        output_dir.mkdir(parents=True, exist_ok=True)

        for building_id, data in building_data.items():
            output_path = output_dir / f"{self.format_building_id(building_id, id_suffix)}.csv"
            data.to_csv(output_path, index_label="timestamp", lineterminator="\n")

        logging.info(f"Saved {len(building_data)} single building profiles with suffix: {id_suffix}")

    def save_building_attributes(self, building_ids: Dict[str, List[str]],
                                 building_meta: Dict[str, pd.DataFrame]):
        """Save the attributes of all buildings from all building sets."""
        attributes = []
        for building_set, id_suffix in self.cfg.dataset.building_sets.items():
            metadata = building_meta[building_set].set_index('id')

            for building_id in building_ids[building_set]:
                building = metadata.loc[int(building_id.split('_')[0])]
                attributes.append({
                    "building_id": self.format_building_id(building_id, id_suffix),
                    "construction_year": building['year'],
                    "refurbishment": building['retrofit'],
                    "night_setback": building['night_setback'],
                    "reference_floor_area_m2": building['area'],
                })

        output_path = self.supplementary_dir / "building_attributes.csv"
        pd.DataFrame(attributes).to_csv(output_path, index=False, lineterminator="\n")
        logging.info(f"Saved building attributes to: {output_path}")

    @staticmethod
    def format_building_id(building_id: str, id_suffix: str) -> str:
        """Convert a building ID to the dataset format (e.g., "1_MFH" -> "01_mfh_base")."""
        numeric_id, building_type = building_id.split('_')
        return f"{int(numeric_id):02d}_{building_type.lower()}_{id_suffix}"

    def _format_heat_load(self, data: pd.Series) -> pd.DataFrame:
        """Cut the series to the published period and rename the columns."""
        published = data.loc[:self.published_end]

        # Reading the written file can change the last digit of a value. Version 1.0.0 was
        # formatted from saved files, so this step is needed for identical results.
        buffer = StringIO()
        published.to_csv(buffer, header=["heat_load_w"], index_label="timestamp")
        buffer.seek(0)
        return pd.read_csv(buffer)

    def _format_metadata(self, metadata: Dict[str, Any], id_suffix: str) -> Dict[str, Any]:
        """Convert all building IDs in the metadata to the dataset format."""
        def format_id(building_id: str) -> str:
            return self.format_building_id(building_id, id_suffix)

        result = dict(metadata)
        for key in ['affected_buildings', 'new_buildings']:
            if key in result:
                result[key] = [format_id(building_id) for building_id in result[key]]

        for key, id_key in [('building_info', 'id'), ('transition_details', 'building_id')]:
            if key in result:
                result[key] = [{**item, id_key: format_id(item[id_key])} for item in result[key]]

        return result
