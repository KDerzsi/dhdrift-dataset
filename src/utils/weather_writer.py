"""Weather data output utilities."""

import logging
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from omegaconf import DictConfig
from pyproj import Transformer

# Names of the weather columns in the dataset
CSV_COLUMNS = {
    "date": "timestamp",
    "t": "outdoor_temp_deg_c",
    "B": "direct_rad_w_m2",
    "D": "diffuse_rad_w_m2",
}

TRY_HEADER = """\
Koordinatensystem : Lambert konform konisch
Rechtswert        : {easting} Meter
Hochwert          : {northing} Meter
Hoehenlage        : {height} Meter ueber NN
Erstellung des Datensatzes im {creation_date}

Art des TRY       : -
Bezugszeitraum    : {start} - {end}
Datenbasis        : Beobachtungs- und imputierte Daten

Format: (i7,1x,i7,1x,i2,1x,i2,1x,i2,1x,f5.1,1x,i4,1x,i3,1x,f4.1,1x,i1,1x,f4.1,1x,i3,1x,i4,1x,i4,1x,i4,1x,i4,2x,i1)

Reihenfolge der Parameter:
RW Rechtswert                                                    [m]       {{3670500;3671500..4389500}}
HW Hochwert                                                      [m]       {{2242500;2243500..3179500}}
MM Monat                                                                   {{1..12}}
DD Tag                                                                     {{1..28,30,31}}
HH Stunde (MEZ)                                                            {{1..24}}
t  Lufttemperatur in 2m Hoehe ueber Grund                        [GradC]
p  Luftdruck in Standorthoehe                                    [hPa]
WR Windrichtung in 10 m Hoehe ueber Grund                        [Grad]    {{0..360;999}}
WG Windgeschwindigkeit in 10 m Hoehe ueber Grund                 [m/s]
N  Bedeckungsgrad                                                [Achtel]  {{0..8;9}}
x  Wasserdampfgehalt, Mischungsverhaeltnis                       [g/kg]
RF Relative Feuchte in 2 m Hoehe ueber Grund                     [Prozent] {{1..100}}
B  Direkte Sonnenbestrahlungsstaerke (horiz. Ebene)              [W/m^2]   abwaerts gerichtet: positiv
D  Diffuse Sonnenbetrahlungsstaerke (horiz. Ebene)               [W/m^2]   abwaerts gerichtet: positiv
A  Bestrahlungsstaerke d. atm. Waermestrahlung (horiz. Ebene)    [W/m^2]   abwaerts gerichtet: positiv
E  Bestrahlungsstaerke d. terr. Waermestrahlung                  [W/m^2]   aufwaerts gerichtet: negativ
IL Qualitaetsbit bezueglich der Auswahlkriterien                           {{0;1;2;3;4}}

     RW      HW MM DD HH     t    p  WR   WG N    x  RF    B    D    A    E IL
*******************************************************************************
"""


class WeatherWriter:
    """Write the weather data as CSV file and in the TRY format."""

    def __init__(self, cfg: DictConfig, output_dir: Path):
        self.cfg = cfg
        self.station = cfg.weather.station
        self.output_dir = output_dir

    def save_imputed_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """Save all imputed columns and return the data as read from the file.

        Reading the file can change the last digit of a value. Version 1.0.0 was created
        from the saved file, so this step is needed for identical results.
        """
        output_path = self.output_dir / "weather_imputed.csv"
        data.to_csv(output_path, index=False, lineterminator="\n")
        logging.info(f"Saved imputed data to: {output_path}")
        return pd.read_csv(output_path, parse_dates=["date"])

    def write_csv(self, data: pd.DataFrame):
        """Write the weather data of the published period for the dataset."""
        published = data["date"] <= pd.Timestamp(self.cfg.published_end_timestamp)
        weather = data.loc[published, list(CSV_COLUMNS)].rename(columns=CSV_COLUMNS)

        output_path = self.output_dir / "weather.csv"
        weather.to_csv(output_path, index=False, lineterminator="\n")
        logging.info(f"Saved weather data for the dataset to: {output_path}")

    def write_txt(self, data: pd.DataFrame):
        """Write the weather data in the TRY format for the districtgenerator."""
        easting, northing = self._get_coordinates()
        rows = self._convert_to_try_units(data)

        header = TRY_HEADER.format(
            easting=easting,
            northing=northing,
            height=int(self.station.height),
            creation_date=self.cfg.weather.creation_date,
            start=f"{data['date'].iloc[0]:%Y-%m-%d}",
            end=f"{data['date'].iloc[-1]:%Y-%m-%d}",
        )

        output_path = self.output_dir / "weather.txt"
        with open(output_path, "w", encoding="utf-8", newline="\r\n") as f:
            f.write(header)
            for row in rows.itertuples(index=False):
                f.write(
                    f"{easting:7d} {northing:7d} {row.MM:2d} {row.DD:2d} {row.HH:2d} "
                    f"{row.t:5.1f} {row.p:4d} {row.WR:3d} {row.WG:4.1f} {row.N:1d} "
                    f"{row.x:4.1f} {row.RF:3d} {row.B:4d} {row.D:4d} {row.A:4d} "
                    f"{row.E:4d}  2\n"
                )
        logging.info(f"Saved weather data for the districtgenerator to: {output_path}")

    def compare_with_originals(self):
        """Compare the results with the stored files of version 1.0.0."""
        raw_weather_dir = Path(self.cfg.data.raw_weather_dir)

        original_text = (raw_weather_dir / "weather.txt").read_text(encoding="utf-8")
        text = (self.output_dir / "weather.txt").read_text(encoding="utf-8")
        self._log_comparison("weather.txt", text == original_text)

        # The last digit of imputed values in the original depends on the order in which
        # parallel predictions were summed up, so values are compared with a tolerance
        original = pd.read_csv(raw_weather_dir / "weather.csv", index_col="timestamp")
        weather = pd.read_csv(self.output_dir / "weather.csv", index_col="timestamp")
        is_equal = (
            weather.index.equals(original.index)
            and weather.columns.equals(original.columns)
            and np.allclose(weather, original, rtol=0, atol=1e-9)
        )
        self._log_comparison("weather.csv", is_equal)

    @staticmethod
    def _log_comparison(name: str, is_equal: bool):
        """Log the result of the comparison with an original file."""
        if is_equal:
            logging.info(f"{name} matches the original of version 1.0.0")
        else:
            logging.warning(f"{name} differs from the original of version 1.0.0")

    def _get_coordinates(self) -> Tuple[int, int]:
        """Convert the station coordinates to Gauss-Krüger zone 2."""
        transformer = Transformer.from_crs("EPSG:4326", "EPSG:31466", always_xy=True)
        easting, northing = transformer.transform(self.station.longitude, self.station.latitude)
        return int(easting), int(northing)

    def _convert_to_try_units(self, data: pd.DataFrame) -> pd.DataFrame:
        """Calculate derived values and round to the precision of the TRY format.

        The conversions are kept as in version 1.0.0, including the known issues: DWD
        provides humidity (RF) and cloud cover (N) as fractions instead of percent, and
        radiation (B, D) in J/cm² instead of W/m². B is global instead of direct radiation.
        """
        result = data[["MM", "DD", "HH", "t", "p", "WR", "WG", "RF", "B", "D", "A"]].copy()
        result["N"] = data["N"] / 100 * 8
        result["x"] = self._calculate_mixing_ratio(data["t"], data["RF"])
        result["E"] = self._calculate_terrestrial_radiation(data["t"])

        integer_columns = ["p", "WR", "N", "RF", "B", "D", "A", "E"]
        result[integer_columns] = result[integer_columns].round().astype(int)
        return result

    @staticmethod
    def _calculate_mixing_ratio(temperature: pd.Series, relative_humidity: pd.Series) -> pd.Series:
        """Calculate the mixing ratio in g/kg from °C and percent."""
        saturation_pressure = 6.112 * np.exp((17.67 * temperature) / (temperature + 243.5))
        vapor_pressure = (relative_humidity / 100.0) * saturation_pressure
        standard_pressure = 1013.25
        return np.maximum(0, 621.97 * (vapor_pressure / (standard_pressure - vapor_pressure)))

    @staticmethod
    def _calculate_terrestrial_radiation(temperature: pd.Series) -> pd.Series:
        """Calculate the longwave radiation of the ground in W/m² from °C."""
        stefan_boltzmann = 5.67e-8
        emissivity = 0.95
        return -emissivity * stefan_boltzmann * (temperature + 273.15) ** 4
