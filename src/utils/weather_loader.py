"""Weather data loading utilities."""

import logging
from pathlib import Path

import pandas as pd
import polars as pl
from omegaconf import DictConfig
from wetterdienst import Settings
from wetterdienst.provider.dwd.observation import DwdObservationRequest


class WeatherLoader:
    """Handle download and loading of DWD station data."""

    def __init__(self, cfg: DictConfig, output_dir: Path):
        self.cfg = cfg
        self.output_dir = output_dir
        self.station_id = cfg.weather.station.id
        self.start = pd.Timestamp(cfg.start_timestamp)
        self.end = pd.Timestamp(cfg.end_timestamp)

    def load_station_data(self) -> pd.DataFrame:
        """Load hourly station data with the column names of the TRY format."""
        if self.cfg.weather.use_stored_download:
            path = Path(self.cfg.data.raw_weather_dir) / self.cfg.weather.stored_download
        else:
            path = self._download_station_data()

        logging.info(f"Loading DWD station data from: {path}")
        data = pd.read_csv(path, parse_dates=["date"])
        return self._convert_to_try_columns(data)

    def _download_station_data(self) -> Path:
        """Download the hourly DWD datasets and save them in wide format."""
        logging.getLogger("wetterdienst").setLevel(logging.WARNING)

        # Without cache, as the data should reflect the current state at DWD
        settings = Settings(cache_disable=True)

        all_data = []
        for dataset in self.cfg.weather.datasets:
            logging.info(f"Downloading DWD dataset: {dataset}")
            request = DwdObservationRequest(
                parameters=[("hourly", dataset)],
                start_date=self.start.to_pydatetime(),
                end_date=self.end.to_pydatetime(),
                settings=settings,
            ).filter_by_station_id(station_id=self.station_id)

            values = request.values.all().df
            if values.is_empty():
                raise ValueError(f"DWD returned no data for dataset '{dataset}'.")
            all_data.append(values.select("station_id", "date", "parameter", "value"))

        # Some parameters are part of several datasets, use the mean value
        wide_data = (
            pl.concat(all_data)
            .group_by("station_id", "date", "parameter")
            .agg(pl.col("value").mean())
            .pivot(on="parameter", index=["station_id", "date"], values="value")
            .sort("date")
            .to_pandas()
        )

        path = (
            self.output_dir
            / f"dwd_{self.station_id}_{self.start:%Y-%m-%d}_{self.end:%Y-%m-%d}.csv"
        )
        wide_data.to_csv(path, index=False, lineterminator="\n")
        logging.info(f"Saved DWD station data to: {path}")
        return path

    def _convert_to_try_columns(self, data: pd.DataFrame) -> pd.DataFrame:
        """Rename and order the columns and add the time columns of the TRY format."""
        columns = dict(self.cfg.weather.columns)

        missing = set(columns) - set(data.columns)
        if missing:
            raise ValueError(f"Missing parameters in the DWD data: {sorted(missing)}")

        data = data.sort_values(by="date").reset_index(drop=True)

        expected_dates = pd.date_range(self.start, self.end, freq=self.cfg.time_resolution)
        if not pd.DatetimeIndex(data["date"]).equals(expected_dates):
            raise ValueError(
                f"The DWD data does not cover all {len(expected_dates)} hours "
                f"from {self.start} to {self.end}."
            )

        time_data = pd.DataFrame(
            {
                "date": data["date"],
                "MM": data["date"].dt.month,
                "DD": data["date"].dt.day,
                "HH": data["date"].dt.hour + 1,  # TRY uses 1-24 hour format
            }
        )
        return time_data.join(data[list(columns)].rename(columns=columns))
