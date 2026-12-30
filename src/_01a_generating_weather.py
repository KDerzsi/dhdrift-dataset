"""Generate the weather data for the district heating simulation and the dataset."""

import logging

import hydra
from omegaconf import DictConfig

from utils.run_directory import create_run_directory
from utils.weather_imputation import WeatherImputer
from utils.weather_loader import WeatherLoader
from utils.weather_writer import WeatherWriter


@hydra.main(config_path="../configs", config_name="main", version_base=None)
def generate_weather(cfg: DictConfig):
    """Main function to generate the weather data."""

    station = cfg.weather.station
    logging.info("Starting weather data generation")
    logging.info(f"DWD station: {station.id} ({station.name})")

    # Create output directory
    output_dir = create_run_directory(cfg.data.weather_dir)
    logging.info(f"Output directory: {output_dir}")

    # Initialize components
    weather_loader = WeatherLoader(cfg, output_dir)
    weather_imputer = WeatherImputer(cfg)
    weather_writer = WeatherWriter(cfg, output_dir)

    # Load measured data
    measured_data = weather_loader.load_station_data()

    # Validate the imputation method and fill missing values
    if cfg.weather.holdout_validation.apply:
        logging.info("Validating the imputation with holdout sets...")
        weather_imputer.validate(measured_data)

    logging.info("Imputing missing values...")
    imputed_data = weather_imputer.impute(measured_data)

    # Save results
    imputed_data = weather_writer.save_imputed_data(imputed_data)
    weather_writer.write_csv(imputed_data)
    weather_writer.write_txt(imputed_data)
    weather_writer.compare_with_originals()

    logging.info(f"Weather data generation complete. Results saved to: {output_dir}")


if __name__ == "__main__":
    generate_weather()
