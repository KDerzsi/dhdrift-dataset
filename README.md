# dhdrift-dataset

## Description

This repository contains the code and input data used to generate
[DHDrift](https://doi.org/10.5281/zenodo.18128257), a synthetic benchmark dataset
for concept drift detection in district heating load forecasting.

This release recreates **version 1.0.0** of the dataset, which was used in
[Derzsi et al. (2026)](https://doi.org/10.1016/j.egyai.2026.100788).
It contains 901 hourly heat load series of a residential district from 2020 to 2023:
* 1 baseline series without drift
* 900 series with concept drift: 3 scenarios (grid expansion, refurbishment, night setback) x 3 severities x 100 realizations

Furthermore, it contains weather data, ground truth labels, metadata for each series, and the heat load profiles of all single buildings.

## Getting started

### Prerequisites

To run the scripts you need to install Python (3.11 to 3.13) and Poetry on your machine.

[Poetry](https://python-poetry.org/) is a Python dependency and package management tool. In this project it is used to declare
Python libraries in the `pyproject.toml`, to resolve package dependencies and to install a virtual environment.
To install poetry on your machine follow the instructions in the [Poetry documentation](https://python-poetry.org/docs/).

### Installation

Clone the repository and install the virtual environment in the project's root directory:

```bash
git clone https://github.com/KDerzsi/dhdrift-dataset.git
cd dhdrift-dataset
git checkout v1.0.0
poetry install
```

The package versions in `poetry.lock` are the versions with which version 1.0.0 was created. Other versions can change the results.

### Usage

Run both scripts from the `src` directory in this order:

```bash
cd src
poetry run python _01a_generating_weather.py weather.use_stored_download=true
poetry run python _01b_generating_dataset.py
```

Without setting `weather.use_stored_download=true`, the script downloads the current DWD
data, which can differ from the data used for version 1.0.0.

| Script | Input | Output |
|---|---|---|
| `_01a_generating_weather.py` | Stored or new DWD download | `data/_01a_weather/<experiment_id>` |
| `_01b_generating_dataset.py` | `data/_00_raw`, `weather.csv` of the latest weather run | `data/_01b_dataset/<experiment_id>` |

The `experiment_id` is the start time of the run, for example `2026-12-30_10-46-06`. The logs of the run are saved to `logs/<script>/<experiment_id>`, so outputs and logs have the same name and runs do not overwrite each other.

On a current desktop computer, the weather script takes about 10 minutes and the dataset script about 20 minutes. The dataset needs 2 GB of disk space.

## Project structure

```
 ├─ configs                              <- set of .yaml configuration files used by the python package hydra
 │   │                                      for configuration management
 │   ├── main.yaml                       <- main configuration file: period, random seed and data paths
 │   ├── weather/default.yaml            <- weather station, DWD datasets and imputation
 │   └── dataset                         <- dataset configuration
 │       ├── default.yaml                <- number of realizations, severities and building sets
 │       └── expansion.yaml, ...         <- drift scenarios: expansion, nightsetback, refurbishment
 │
 ├─ data                                 <- data storage, follows the steps of the pipeline
 │   ├── _00_raw                         <- input data
 │   │   ├── base, expansion, ...        <- building profiles generated with the districtgenerator
 │   │   ├── meta                        <- building attributes, one file for each set of profiles
 │   │   └── weather                     <- original weather files of version 1.0.0 and the DWD download
 │   ├── _01a_weather                    <- generated weather data, one directory for each run
 │   └── _01b_dataset                    <- generated dataset, one directory for each run
 │
 ├─ logs                                 <- logging files automatically created by python package hydra
 │
 ├─ src                                  <- python module with main source code
 │   ├── utils                           <- utility class and function storage
 │   ├── _01a_generating_weather.py      <- script to generate the weather data
 │   └── _01b_generating_dataset.py      <- script to generate the dataset
 │
 ├─ poetry.lock                          <- exact versions of all Python packages
 ├─ pyproject.toml                       <- pyproject.toml file for Poetry configuration
 └── README.md                           <- top-level README
```

## Pipeline

### Building profiles (`data/_00_raw`)

The profiles of 64 buildings were generated with the [districtgenerator](https://github.com/RWTH-EBC/districtgenerator) (tag [`dhdrift-v1`](https://github.com/RWTH-EBC/districtgenerator/tree/dhdrift-v1)), each in four variants: original, with night setback, refurbished, and refurbished with night setback. The buildings in `base` (IDs 0–31) form the initial district and the buildings in `expansion` (IDs 32–63) are connected later.

### Weather data (`_01a_generating_weather.py`)

The script downloads hourly data of the DWD station 15000 (Aachen-Orsbach) and fills missing values with Random Forest regression. It writes two files:
* `weather.csv`: temperature and radiation from 2020 to 2023, part of the dataset
* `weather.txt`: weather input in the TRY format from 2020 to 2024 for the districtgenerator

At the end of the script, both files are compared with the originals stored in `data/_00_raw/weather`. 
DWD can revise its data at any time. 
To use the stored download of June 2025 instead of a new one, run:

```bash
poetry run python _01a_generating_weather.py weather.use_stored_download=true
```

### Dataset (`_01b_generating_dataset.py`)

The script sums up the building profiles to the heat load of the district and adds the drifts:
* **Expansion:** New buildings are all connected at the same time.
* **Refurbishment:** Buildings are refurbished one by one, with a gradual transition of 25 or 41 days depending on the construction year. Older buildings are selected more often.
* **Night setback:** Buildings change to a heating schedule with night setback one by one.

The severity sets the share of affected buildings: 25 % (`l`), 50 % (`m`) or 100 % (`h`). All changes start in 2021.
Buildings and change points are drawn at random with a fixed seed for each realization. For expansion and refurbishment, the month of a change is weighted with the hours worked in building construction in Germany (`month_weights` in `configs/dataset`).

The files and columns are described in the README of the published DHDrift dataset.

## Configuration management with Hydra

This project uses the open-source configuration management tool [Hydra](https://hydra.cc/). 
Configurations are set in the `configs` directory. 
Parameters can also be overwritten from the CLI, for example to generate only two realizations for each scenario and severity:

```bash
poetry run python _01b_generating_dataset.py dataset.n_runs=2
```

The dataset script uses the weather data of the latest weather run. 
To use another run, set its `experiment_id`:

```bash
poetry run python _01b_generating_dataset.py weather_run=2026-12-30_10-46-06
```

Logging is automated and configurations are saved on each run to the `logs` directory.

## Known issues of version 1.0.0

This repository recreates the DHDrift dataset version 1.0.0. 
The following issues are known:

* **Radiation:** DWD provides radiation in J/cm², but the values are labeled as W/m². `direct_rad_w_m2` contains global instead of direct radiation. All radiation values from 2020 to 2022 are imputed.
* **Heat load timestamps:** Heat load data, building profiles, drift labels and drift metadata contain CET values (UTC+1) labeled as UTC. Subtract one hour to correct them. The temperature timestamps are correctly aligned as UTC.
* **Solar and internal gains:** The heat demand of all years is calculated with the solar and internal gains carried over from 2020.
* **Thermal mass:** The temperature of the thermal mass is reset at the start of each simulated year.
* **Occupants:** Refurbished buildings can have other occupants than the original buildings, so refurbishment drifts also contain changes in hot water demand and internal gains.
* **Calendar:** Occupancy profiles repeat every 365 days, weekdays shift from year to year influencing hot water profiles. Daylight saving time is not considered.

## Citation

If you use the DHDrift dataset, please cite the dataset:

* Derzsi, K., Klingebiel, J., & Müller, D. (2026). DHDrift: District heating concept drift benchmark (Version 1.0.0) [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.18128257

## License and data sources

The MIT License in `LICENSE` applies to the source code, configurations and documentation of this repository.
It does not apply to the data. 
The following data is subject to its own license and attribution requirements:

* **Building profiles and generated dataset:** The profiles in `data/_00_raw` and the generated DHDrift dataset are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
* **Weather data:** Data basis: Deutscher Wetterdienst (DWD), Climate Data Center, station 15000, retrieved in June 2025, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); missing values imputed and format changed. A new download is subject to the [terms of use of DWD](https://www.dwd.de/copyright) at that time.
* **Construction statistics:** Data source: Statistisches Bundesamt (Destatis), Genesis-Online, table 44111-0004, 2009–2024, retrieved in June 2025; [Data licence by-2-0](https://www.govdata.de/dl-de/by-2-0); own calculation.
