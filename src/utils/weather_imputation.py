"""Weather data imputation utilities."""

import logging
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from omegaconf import DictConfig
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import KNNImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error

TIME_FEATURES = ["hour", "day_of_year", "month"]


class WeatherImputer:
    """Fill missing weather data with Random Forest regression."""

    def __init__(self, cfg: DictConfig):
        self.cfg = cfg
        self.imputation_cfg = cfg.weather.imputation
        self.holdout_cfg = cfg.weather.holdout_validation
        self.weather_columns = list(cfg.weather.columns.values())

    def impute(self, data: pd.DataFrame) -> pd.DataFrame:
        """Fill missing values of all weather columns, one column after the other."""
        result = data.copy()
        result["hour"] = result["date"].dt.hour
        result["day_of_year"] = result["date"].dt.dayofyear
        result["month"] = result["date"].dt.month

        # The time features are included twice, as in the creation of version 1.0.0.
        # This has an effect on the Random Forest and has to be kept for equal results.
        feature_columns = ["MM", "DD", "HH"] + self.weather_columns + 2 * TIME_FEATURES

        for target in self.weather_columns:
            missing = result[target].isna()
            if not missing.any():
                continue

            # Columns that were filled before are part of the features
            features = [column for column in feature_columns if column != target]
            result.loc[missing, target] = self._predict_missing_values(
                result, target, features, missing
            )
            logging.info(f"Imputed {missing.sum()} values of {target}")

        return result

    def _predict_missing_values(self, data: pd.DataFrame, target: str,
                                features: list, missing: pd.Series) -> np.ndarray:
        """Train a Random Forest on complete rows and predict the missing values."""
        complete = ~missing & data[features].notna().all(axis=1)
        if complete.sum() <= self.imputation_cfg.min_training_samples:
            raise ValueError(f"Not enough complete rows to impute {target}.")

        x_train = data.loc[complete, features].to_numpy(dtype=float)
        y_train = data.loc[complete, target].to_numpy()
        x_predict = data.loc[missing, features].to_numpy(dtype=float)

        # Fill gaps in the features of the rows to predict
        if np.isnan(x_predict).any():
            knn_imputer = KNNImputer(n_neighbors=self.imputation_cfg.n_neighbors)
            knn_imputer.fit(x_train)
            x_predict = knn_imputer.transform(x_predict)

        model = RandomForestRegressor(
            n_estimators=self.imputation_cfg.n_estimators,
            random_state=self.imputation_cfg.random_state,
            n_jobs=-1,
        )
        model.fit(x_train, y_train)

        # Parallel predictions sum up the trees in random order, which changes the last digit
        model.set_params(n_jobs=1)
        return model.predict(x_predict)

    def validate(self, data: pd.DataFrame):
        """Compare imputed values with measured values that were removed before."""
        data_with_holdouts, holdouts = self._create_holdout_sets(data)
        imputed = self.impute(data_with_holdouts)

        results = {}
        for column, true_values in holdouts.items():
            predicted_values = imputed.loc[true_values.index, column]
            mae = mean_absolute_error(true_values, predicted_values)
            results[column] = {
                "mae": mae,
                "relative_mae": mae / true_values.mean(),
                "rmse": np.sqrt(mean_squared_error(true_values, predicted_values)),
                "correlation": stats.pearsonr(true_values, predicted_values)[0],
                "n_samples": len(true_values),
            }

        results = pd.DataFrame.from_dict(results, orient="index")
        logging.info(f"Holdout validation results:\n{results.round(3).to_string()}")

    def _create_holdout_sets(self, data: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, pd.Series]]:
        """Remove a random sample of the measured values of each weather column."""
        np.random.seed(self.cfg.random_seed)
        data_with_holdouts = data.copy()
        holdouts = {}

        for column in self.weather_columns:
            measured = data[column].dropna()
            n_holdout = min(int(len(measured) * self.holdout_cfg.fraction), self.holdout_cfg.max_samples)
            selected = np.random.choice(measured.index, size=n_holdout, replace=False)
            holdouts[column] = measured.loc[selected]
            data_with_holdouts.loc[selected, column] = np.nan

        return data_with_holdouts, holdouts
