"""Run directory utilities."""

from pathlib import Path

from hydra.core.hydra_config import HydraConfig
from hydra.types import RunMode
from omegaconf import DictConfig


def create_run_directory(parent_dir: str) -> Path:
    """Create an output directory with the same name as the log directory of the run."""
    hydra_cfg = HydraConfig.get()

    # Multiruns have an additional subdirectory for each job
    n_levels = 2 if hydra_cfg.mode == RunMode.MULTIRUN else 1
    log_dir = Path(hydra_cfg.runtime.output_dir)
    run_dir = Path(parent_dir, *log_dir.parts[-n_levels:])

    # Existing directories raise an error, so results of other runs are never overwritten
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def find_weather_file(cfg: DictConfig) -> Path:
    """Find the weather file of the configured run or of the latest run."""
    weather_dir = Path(cfg.data.weather_dir)

    if cfg.weather_run == "latest":
        # The names of the run directories start with the date and time
        weather_files = sorted(
            weather_dir.glob("*/**/weather.csv"),
            key=lambda path: path.relative_to(weather_dir).parts,
        )
    else:
        weather_files = [weather_dir / cfg.weather_run / "weather.csv"]

    if not weather_files or not weather_files[-1].exists():
        raise FileNotFoundError(
            f"No weather data found in {weather_dir} for weather_run={cfg.weather_run}. "
            "Run _01a_generating_weather.py first."
        )
    return weather_files[-1]
