"""Generate the DHDrift concept drift dataset for district heating systems."""

import logging
from typing import Dict, Tuple

import hydra
import numpy as np
import pandas as pd
from omegaconf import DictConfig

from utils.data_loader import DataLoader
from utils.dataset_formatter import DatasetFormatter
from utils.drift_generator import DriftGenerator
from utils.drift_transitions import TransitionHandler
from utils.run_directory import create_run_directory, find_weather_file


@hydra.main(config_path="../configs", config_name="main", version_base=None)
def generate_dataset(cfg: DictConfig):
    """Main function to generate the concept drift dataset."""

    logging.info("Starting concept drift dataset generation")

    # Find the weather data first, so that no output directory is created without it
    weather_file = find_weather_file(cfg)
    logging.info(f"Weather data: {weather_file}")

    # Create output directory
    output_dir = create_run_directory(cfg.data.dataset_dir)
    logging.info(f"Output directory: {output_dir}")

    # Initialize components
    data_loader = DataLoader(cfg)
    formatter = DatasetFormatter(cfg, output_dir)

    # Load time series and metadata of all building sets
    logging.info("Loading building data...")
    building_sets = cfg.dataset.building_sets
    building_meta = {name: data_loader.load_metadata(name) for name in building_sets}
    building_data = {name: data_loader.load_building_data(name) for name in building_sets}

    # Generate supplementary data
    logging.info("Creating supplementary data...")
    for name, id_suffix in building_sets.items():
        formatter.save_single_building_profiles(building_data[name], id_suffix)
    formatter.save_building_attributes(
        {name: list(data) for name, data in building_data.items()}, building_meta
    )

    # Sum DHW and heating
    demand_data = {name: data_loader.get_total_demand(data) for name, data in building_data.items()}

    # Generate base scenario (no drift)
    logging.info("Creating base scenario...")
    base_set = cfg.dataset.base_building_set
    base_data = demand_data[base_set]
    base_scenario = DriftGenerator.create_base_scenario(base_data)
    base_metadata = {"type": "no_drift", "n_buildings": len(base_data)}
    formatter.save_scenario(
        "baseline", "baseline", base_scenario, base_metadata, building_sets[base_set]
    )

    # Generate drift scenarios
    for scenario_cfg in cfg.dataset.scenarios.values():
        generate_drift_scenario(
            cfg, scenario_cfg, formatter, base_data, building_meta[base_set],
            demand_data[scenario_cfg.building_set]
        )

    formatter.save_labels()
    formatter.save_weather(weather_file)

    logging.info(f"Dataset generation complete. Results saved to: {output_dir}")


def generate_drift_scenario(cfg: DictConfig, scenario_cfg: DictConfig,
                            formatter: DatasetFormatter,
                            base_data: Dict[str, pd.Series],
                            base_meta: pd.DataFrame,
                            changed_data: Dict[str, pd.Series]):
    """Generate all severities and runs of a drift scenario."""

    drift_generator = DriftGenerator(cfg, scenario_cfg)
    scenario_type = scenario_cfg.scenario_type

    # New buildings keep the suffix of their building set, changed buildings are part of the base
    id_set = scenario_cfg.building_set if scenario_type == "expansion" else cfg.dataset.base_building_set
    id_suffix = cfg.dataset.building_sets[id_set]

    for severity, percentage in cfg.dataset.severities.items():
        scenario_id = f"{scenario_cfg.scenario_id}_{severity}"

        for run in range(cfg.dataset.n_runs):
            logging.info(f"Generating {scenario_id}, run {run + 1}/{cfg.dataset.n_runs}")

            # The same seed is used for a run in all scenarios and severities
            np.random.seed(cfg.random_seed + run)

            if scenario_type == "expansion":
                result_data, metadata = generate_expansion_scenario(
                    drift_generator, base_data, changed_data, percentage
                )
            elif scenario_type == "nightsetback":
                result_data, metadata = generate_nightsetback_scenario(
                    drift_generator, base_data, changed_data, percentage
                )
            elif scenario_type == "refurbishment":
                result_data, metadata = generate_refurbishment_scenario(
                    drift_generator, base_data, changed_data, percentage, base_meta
                )
            else:
                raise ValueError(f"Unknown scenario type: {scenario_type}")

            name = f"{scenario_id}_{run:02d}"
            formatter.save_scenario(scenario_id, name, result_data, metadata, id_suffix)
            formatter.add_labels(name, scenario_cfg.scenario_id, severity, metadata)


def generate_expansion_scenario(drift_generator: DriftGenerator,
                                base_data: Dict[str, pd.Series],
                                expansion_data: Dict[str, pd.Series],
                                percentage: float) -> Tuple[pd.Series, Dict]:
    """Generate grid expansion scenario by adding new buildings."""

    # Select which expansion buildings to add
    n_buildings = int(len(expansion_data) * percentage)
    selected_buildings = np.random.choice(sorted(expansion_data), size=n_buildings, replace=False)
    selected_expansion_data = {bid: expansion_data[bid] for bid in selected_buildings}

    return drift_generator.apply_grid_expansion(
        base_data,
        selected_expansion_data,
        drift_generator.scenario_cfg.month_weights
    )


def generate_nightsetback_scenario(drift_generator: DriftGenerator,
                                   base_data: Dict[str, pd.Series],
                                   nightsetback_data: Dict[str, pd.Series],
                                   percentage: float) -> Tuple[pd.Series, Dict]:
    """Generate night setback scenario with building modifications."""

    # Select buildings for night setback using uniform selection
    selected_buildings = drift_generator.select_buildings_uniformly(list(base_data), percentage)

    return drift_generator.apply_night_setback(
        base_data,
        nightsetback_data,
        selected_buildings,
        drift_generator.scenario_cfg.month_weights
    )


def generate_refurbishment_scenario(drift_generator: DriftGenerator,
                                    base_data: Dict[str, pd.Series],
                                    refurbished_data: Dict[str, pd.Series],
                                    percentage: float,
                                    base_meta: pd.DataFrame) -> Tuple[pd.Series, Dict]:
    """Generate refurbishment scenario with building modifications."""

    # Select buildings for refurbishment based on age weighted selection
    selected_buildings = drift_generator.select_buildings_for_refurbishment(
        list(base_data), base_meta, percentage
    )

    # Apply refurbishments with transitions
    result_data, metadata = drift_generator.apply_refurbishments(
        base_data,
        refurbished_data,
        selected_buildings,
        base_meta,
        TransitionHandler(drift_generator.scenario_cfg),
        drift_generator.scenario_cfg.month_weights
    )

    # Add building info to metadata
    metadata['building_info'] = [
        {'id': bid, 'year': drift_generator.get_building_attribute(base_meta, bid, 'year')}
        for bid in selected_buildings
    ]
    return result_data, metadata


if __name__ == "__main__":
    generate_dataset()
