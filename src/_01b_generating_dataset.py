"""Generate concept drift datasets for district heating systems."""

import logging
from pathlib import Path
from typing import Dict, List
import os
import hydra
from omegaconf import DictConfig, OmegaConf
from hydra.core.hydra_config import HydraConfig
from hydra.types import RunMode
import pandas as pd
import numpy as np

from utils.data_loader import DataLoader
from utils.drift_generator import DriftGenerator
from utils.drift_transitions import TransitionHandler

@hydra.main(config_path="../configs", config_name="main", version_base=None)
def generate_drift_datasets(cfg: DictConfig):
    """Main function to generate concept drift datasets."""

    hydra_cfg = HydraConfig.get()
    experiment_id = Path(hydra_cfg.sweep.dir).name

    if hydra_cfg.mode == RunMode.MULTIRUN:
        job_subdir_name = f"{hydra_cfg.job.num}_{hydra_cfg.job.override_dirname}"
        output_subdir = Path(experiment_id) / job_subdir_name
    else:
        output_subdir = experiment_id

    # Add this unique name to the main configuration object at runtime.
    OmegaConf.update(cfg, "output_subdir", output_subdir)

    # Log configuration
    logging.info("Starting concept drift dataset generation")
    logging.info(f"Drift scenario: {cfg.drift.scenario_type}")
    logging.info(f"Output directory: {cfg.data.output_dir}/{cfg.output_subdir}")

    # Set random seed
    np.random.seed(cfg.random_seed)

    # Initialize components
    data_loader = DataLoader(cfg)
    drift_generator = DriftGenerator(cfg)
    transition_handler = TransitionHandler(cfg)

    # Create output directory
    output_dir = Path(cfg.data.output_dir) / cfg.output_subdir
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load metadata for all building sets
    logging.info("Loading building metadata...")
    initial_meta = data_loader.load_metadata("initial")
    initial_retrofit_meta = data_loader.load_metadata("initial_retrofit")
    expansion_meta = data_loader.load_metadata("expansion")

    logging.info(f"Initial buildings: {len(initial_meta)}")
    logging.info(f"Expansion buildings: {len(expansion_meta)}")

    # Load initial building data
    logging.info("Loading initial building time series...")
    initial_data = data_loader.load_building_data(cfg.data.initial_dir)
    logging.info(f"Loaded time series for {len(initial_data)} initial buildings")

    # Generate base scenario (no drift)
    logging.info("Creating base scenario...")
    base_scenario = drift_generator.create_base_scenario(initial_data)
    drift_generator.save_dataset("base_scenario", base_scenario, {
        "type": "no_drift",
        "n_buildings": len(initial_data)
    })

    # Generate drift scenarios
    for run in range(cfg.n_runs):
        if cfg.n_runs > 1:
            logging.info(f"\nGenerating run {run + 1}/{cfg.n_runs}")
            # Update random seed for this run
            np.random.seed(cfg.random_seed + run)

        if cfg.drift.scenario_type == "refurbishment":
            generate_refurbishment_scenario(
                cfg, run, data_loader, drift_generator,
                transition_handler, initial_data, initial_meta
            )
        elif cfg.drift.scenario_type == "nightsetback":
            generate_nightsetback_scenario(
                cfg, run, data_loader, drift_generator,
                initial_data, initial_meta
            )

        elif cfg.drift.scenario_type == "expansion":
            generate_expansion_scenario(
                cfg, run, data_loader, drift_generator,
                initial_data, expansion_meta
            )
        elif cfg.drift.scenario_type == "combined":
            generate_combined_scenario(
                cfg, run, data_loader, drift_generator,
                transition_handler, initial_data, initial_meta, expansion_meta
            )
        else:
            raise ValueError(f"Unknown scenario type: {cfg.drift.scenario_type}")

    logging.info(f"\nDataset generation complete. Results saved to: {output_dir}")


def generate_refurbishment_scenario(cfg: DictConfig, run: int,
                                    data_loader: DataLoader,
                                    drift_generator: DriftGenerator,
                                    transition_handler: TransitionHandler,
                                    initial_data: Dict,
                                    initial_meta: pd.DataFrame):
    """Generate refurbishment scenario with building modifications."""

    logging.info("Generating refurbishment scenario...")

    # Load retrofitted building data
    retrofit_data = data_loader.load_building_data(cfg.data.initial_retrofit_dir)

    # Select buildings for refurbishment based on age weighted selection
    selected_buildings = drift_generator.select_buildings_for_refurbishment(
        list(initial_data.keys()),
        initial_meta,
        cfg.drift.percentage
    )

    logging.info(f"Selected {len(selected_buildings)} buildings for refurbishment")

    # Apply refurbishments with transitions
    result_data, metadata = drift_generator.apply_refurbishments(
        initial_data,
        retrofit_data,
        selected_buildings,
        initial_meta,
        transition_handler,
        cfg.drift.month_weights
    )

    # Add building info to metadata
    metadata['building_info'] = [
        {
            'id': bid,
            'year': initial_meta[initial_meta['id'] == int(bid.split('_')[0])]['year'].iloc[0]
        }
        for bid in selected_buildings
    ]

    # Save results
    scenario_name = f"refurbishment_run{run}" if cfg.n_runs > 1 else "refurbishment_scenario"
    drift_generator.save_dataset(scenario_name, result_data, metadata)


def generate_nightsetback_scenario(cfg, run, data_loader, drift_generator, initial_data, initial_meta):
    """Generate night setback scenario with building modifications."""

    logging.info("Generating night setback scenario...")

    # Load nightsetback building data
    nsb_data = data_loader.load_building_data(cfg.data.initial_nightsetback_dir)

    # Select buildings for nightsetback using uniform selection
    selected_buildings = drift_generator.select_buildings_uniformly(
        list(initial_data.keys()), cfg.drift.percentage)

    logging.info(f"Selected {len(selected_buildings)} buildings for night setback")

    result_data, metadata = drift_generator.apply_night_setback(
        initial_data,
        nsb_data,
        selected_buildings,
        cfg.drift.month_weights
    )

    # Save results
    scenario_name = f"nightsetback_run{run}" if cfg.n_runs > 1 else "nightsetback_scenario"
    drift_generator.save_dataset(scenario_name, result_data, metadata)

def generate_expansion_scenario(cfg: DictConfig, run: int,
                                data_loader: DataLoader,
                                drift_generator: DriftGenerator,
                                initial_data: Dict,
                                expansion_meta: pd.DataFrame):
    """Generate grid expansion scenario by adding new buildings."""

    logging.info("Generating grid expansion scenario...")

    # Load expansion building data
    expansion_data = data_loader.load_building_data(cfg.data.expansion_dir)

    # Select which expansion buildings to add
    n_buildings = int(len(expansion_data) * cfg.drift.percentage)
    expansion_keys = sorted(list(expansion_data.keys()))
    selected_buildings = np.random.choice(expansion_keys, size=n_buildings, replace=False)
    selected_expansion_data = {k: expansion_data[k] for k in selected_buildings}

    logging.info(f"Adding {len(selected_expansion_data)} new buildings to the grid")

    # Apply grid expansion
    result_data, metadata = drift_generator.apply_grid_expansion(
        initial_data,
        selected_expansion_data,
        cfg.drift.month_weights
    )

    # Save results
    scenario_name = f"expansion_run{run}" if cfg.n_runs > 1 else "expansion_scenario"
    drift_generator.save_dataset(scenario_name, result_data, metadata)


def generate_combined_scenario(cfg: DictConfig, run: int,
                               data_loader: DataLoader,
                               drift_generator: DriftGenerator,
                               transition_handler: TransitionHandler,
                               initial_data: Dict,
                               initial_meta: pd.DataFrame,
                               expansion_meta: pd.DataFrame):
    """Generate combined scenario."""

    logging.info("Generating combined  scenario...")

    # Load retrofit, nightsetback and expansion data
    retrofit_data = data_loader.load_building_data(cfg.data.initial_retrofit_dir)
    expansion_data = data_loader.load_building_data(cfg.data.expansion_dir)
    nsb_data = data_loader.load_building_data(cfg.data.initial_nightsetback_dir)

    # Apply both drift types
    result_data, metadata = drift_generator.apply_combined_drift(
        initial_data,
        retrofit_data,
        expansion_data,
        nsb_data,
        initial_meta,
        transition_handler,
        cfg.drift  # Pass full drift config
    )

    # Save results
    scenario_name = f"combined_run{run}" if cfg.n_runs > 1 else "combined_scenario"
    drift_generator.save_dataset(scenario_name, result_data, metadata)

if __name__ == "__main__":
    generate_drift_datasets()
