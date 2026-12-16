from __future__ import annotations

import logging
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


# ============================================================
# Custom Exceptions
# ============================================================

class FeatureEngineeringError(Exception):
    """Base exception for feature engineering errors."""


class SchemaMismatchError(FeatureEngineeringError):
    """Raised when required columns are missing."""


# ============================================================
# Fraud Feature Engineering Engine (Production v2)
# ============================================================

class FraudFeatureEngineeringEngine:
    """
    Enterprise-grade leakage-safe feature engineering engine.

    Fit phase (TRAIN ONLY):
        - Learn categorical levels
        - Learn frequency maps
        - Learn UID aggregation statistics
        - Store final feature schema

    Transform phase (Train / Val / Test / API):
        - Create deterministic features
        - Apply frozen statistics
        - Align schema
    """

    REQUIRED_COLUMNS = [
        "TransactionDT",
        "TransactionAmt",
        "card1",
        "card2",
        "card3",
        "card4",
        "addr1",
    ]

    TARGET_COLUMN = "isFraud"
    UNSUPPORTED_UID_TIME_COLUMNS = ("uid_time_to_next", "uid_time_from_prev")

    def __init__(self) -> None:

        # Schema
        self.feature_schema: List[str] = []
        self.categorical_cols: List[str] = []
        self.category_levels: Dict[str, List[str]] = {}

        # Frequency Encoding
        self.freq_cols = ["card1", "card2", "card3", "card4"]
        self.freq_maps: Dict[str, Dict] = {}

        # UID Aggregations
        self.uid_txn_count_map: Dict[str, int] = {}
        self.uid_amt_mean_map: Dict[str, float] = {}
        self.uid_amt_std_map: Dict[str, float] = {}
        self.uid_amt_median_map: Dict[str, float] = {}

        self.global_amt_mean: float = 0.0
        self.global_amt_std: float = 1.0

        logger.info("FraudFeatureEngineeringEngine initialized.")

    # ============================================================
    # Validation
    # ============================================================

    def _validate_input(self, X: pd.DataFrame) -> None:
        missing_cols = [
            col for col in self.REQUIRED_COLUMNS if col not in X.columns
        ]
        if missing_cols:
            raise SchemaMismatchError(
                f"Missing required columns: {missing_cols}"
            )

    def _add_frequency_features(self, X: pd.DataFrame) -> None:
        for col in self.freq_cols:
            values = X[col].map(self.freq_maps.get(col, {})).fillna(0)
            if getattr(self, "_stable_feature_dtypes", False):
                values = values.astype("int64")
            X[f"{col}_freq"] = values

    def _add_uid_aggregates(self, X: pd.DataFrame) -> None:
        uid = X["uid"]
        X["uid_txn_count"] = uid.map(self.uid_txn_count_map).fillna(1)
        X["uid_amt_mean"] = uid.map(self.uid_amt_mean_map).fillna(self.global_amt_mean)
        X["uid_amt_std"] = uid.map(self.uid_amt_std_map).fillna(self.global_amt_std)
        X["uid_amt_median"] = uid.map(self.uid_amt_median_map).fillna(self.global_amt_mean)
        X["uid_amt_deviation"] = (
            (X["TransactionAmt"] - X["uid_amt_mean"]) / (X["uid_amt_std"] + 1e-6)
        )

        # Older serialized transformers lack this flag and keep their original dtypes.
        if getattr(self, "_stable_feature_dtypes", False):
            X["uid_txn_count"] = X["uid_txn_count"].astype("int64")
            for col in ("uid_amt_mean", "uid_amt_std", "uid_amt_median", "uid_amt_deviation"):
                X[col] = X[col].astype("float64")

    # ============================================================
    # FIT (TRAIN ONLY)
    # ============================================================

    def fit(self, X: pd.DataFrame) -> None:
        """
        Learn statistical mappings from TRAIN data only.
        """

        try:
            logger.info("Starting fit phase.")
            self._validate_input(X)

            X = X.copy()

            # ----------------------------------------------------
            # Time Features
            # ----------------------------------------------------
            X["day"] = X["TransactionDT"] // 86400
            X["hour"] = (X["TransactionDT"] // 3600) % 24

            # ----------------------------------------------------
            # UID
            # ----------------------------------------------------
            X["uid"] = (
                X["card1"].astype(str) + "_" + X["addr1"].astype(str)
            )

            # ----------------------------------------------------
            # Frequency Encoding (TRAIN ONLY)
            # ----------------------------------------------------
            for col in self.freq_cols:
                freq = X[col].value_counts(dropna=False)
                self.freq_maps[col] = freq.to_dict()

            self._stable_feature_dtypes = True
            self._add_frequency_features(X)

            # ----------------------------------------------------
            # UID Aggregations (TRAIN ONLY)
            # ----------------------------------------------------
            uid_group = X.groupby("uid")

            self.uid_txn_count_map = (
                 uid_group.size().to_dict()
            )

            self.uid_amt_mean_map = (
                uid_group["TransactionAmt"].mean().to_dict()
            )

            std_series = (
                uid_group["TransactionAmt"].std().fillna(0)
            )
            self.uid_amt_std_map = std_series.to_dict()

            self.uid_amt_median_map = (
                uid_group["TransactionAmt"].median().to_dict()
            )

            self.global_amt_mean = float(X["TransactionAmt"].mean())
            global_amt_std = X["TransactionAmt"].std()
            self.global_amt_std = (
                float(global_amt_std) if pd.notna(global_amt_std) and global_amt_std > 0 else 1.0
            )
            self._add_uid_aggregates(X)

            # ----------------------------------------------------
            # Drop helper columns before freezing schema
            # ----------------------------------------------------
            # Neither a future transaction nor a verified prior-transaction
            # history is available in the current scoring request.
            drop_cols = ["TransactionID", "uid", *self.UNSUPPORTED_UID_TIME_COLUMNS]
            if self.TARGET_COLUMN in X.columns:
                drop_cols.append(self.TARGET_COLUMN)

            X = X.drop(columns=drop_cols, errors="ignore")

            # ----------------------------------------------------
            # Store categorical schema
            # ----------------------------------------------------
            # Reset to prevent duplicate accumulation if fit() is called twice
            self.categorical_cols = []
            self.category_levels = {}

            for col in X.columns:
                if pd.api.types.is_object_dtype(X[col]):
                    self.categorical_cols.append(col)
                    self.category_levels[col] = (
                        X[col]
                        .astype("category")
                        .cat.categories
                        .tolist()
                    )

            self.feature_schema = X.columns.tolist()

            logger.info("Fit phase completed successfully.")

        except Exception as e:
            logger.exception("Error during fit.")
            raise FeatureEngineeringError(str(e)) from e

    # ============================================================
    # TRANSFORM
    # ============================================================

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Apply frozen mappings safely.
        """

        try:
            logger.info("Starting transform phase.")
            self._validate_input(X)

            X = X.copy()

            # Time
            X["day"] = X["TransactionDT"] // 86400
            X["hour"] = (X["TransactionDT"] // 3600) % 24

            # UID
            X["uid"] = (
                X["card1"].astype(str) + "_" + X["addr1"].astype(str)
            )

            # Frequency Encoding
            self._add_frequency_features(X)
            self._add_uid_aggregates(X)

            # Drop helper columns
            drop_cols = ["TransactionID", "uid"]
            if self.TARGET_COLUMN in X.columns:
                drop_cols.append(self.TARGET_COLUMN)

            X = X.drop(columns=drop_cols, errors="ignore")

            # Align schema
            for col in self.feature_schema:
                if col not in X.columns:
                    X[col] = 0

            X = X[self.feature_schema]

            # Freeze categorical
            for col in self.categorical_cols:
                if col in X.columns:
                    X[col] = pd.Categorical(
                        X[col],
                        categories=self.category_levels[col],
                    )

            logger.info("Transform phase completed.")
            return X

        except Exception as e:
            logger.exception("Error during transform.")
            raise FeatureEngineeringError(str(e)) from e

    # ============================================================
    # FIT + TRANSFORM
    # ============================================================

    def fit_transform(
        self,
        X_train: pd.DataFrame,
        X_val: pd.DataFrame,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:

        self.fit(X_train)
        return self.transform(X_train), self.transform(X_val)
