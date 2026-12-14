"""Serializable preprocessing configuration and sklearn pipeline assembly."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer
from sklearn.pipeline import Pipeline

from backend.ml.preprocessing.encoding import create_encoder
from backend.ml.preprocessing.feature_selection import create_feature_selector
from backend.ml.preprocessing.missing_values import create_categorical_imputer, create_numeric_imputer
from backend.ml.preprocessing.outliers import IQRTransformer, ZScoreTransformer
from backend.ml.preprocessing.scaling import create_scaler


@dataclass
class PreprocessingConfig:
	"""User-selected, serializable preprocessing choices."""

	numeric_missing_strategy: str = "None"
	numeric_constant_value: float = 0.0
	categorical_missing_strategy: str = "None"
	categorical_constant_value: str = "Missing"
	outlier_enabled: bool = False
	outlier_method: str = "IQR"
	outlier_action: str = "Clip"
	lower_multiplier: float = 1.5
	upper_multiplier: float = 1.5
	encoding_strategy: str = "One-Hot Encoding"
	scaling_strategy: str = "None"
	feature_selection_enabled: bool = False
	feature_selection_method: str = "SelectKBest"
	feature_selection_k: int = 10
	selected_features: list[str] = field(default_factory=list)
	excluded_features: list[str] = field(default_factory=list)
	target_column: str | None = None
	problem_type: str | None = None
	feature_configs: dict[str, dict[str, Any]] = field(default_factory=dict)

	def to_dict(self) -> dict[str, Any]:
		"""Return a JSON-compatible configuration dictionary."""
		return asdict(self)

	@classmethod
	def from_dict(cls, values: dict[str, Any]) -> "PreprocessingConfig":
		"""Recreate a configuration from its serialized form."""
		return cls(**values)


def validate_preprocessing_config(
	config: PreprocessingConfig,
	available_features: list[str],
	target_column: str | None,
) -> None:
	"""Validate user choices before storing an active configuration."""
	if config.numeric_missing_strategy not in {"None", "Mean", "Median", "Constant", "Drop"}:
		raise ValueError(f"Unsupported numerical missing-value strategy: {config.numeric_missing_strategy}")
	if config.categorical_missing_strategy not in {"None", "Most Frequent", "Constant", "Drop"}:
		raise ValueError(f"Unsupported categorical missing-value strategy: {config.categorical_missing_strategy}")
	if config.encoding_strategy not in {"None", "One-Hot Encoding", "Ordinal Encoding"}:
		raise ValueError(f"Unsupported categorical encoding strategy: {config.encoding_strategy}")
	if config.scaling_strategy not in {"None", "StandardScaler", "MinMaxScaler", "RobustScaler", "MaxAbsScaler"}:
		raise ValueError(f"Unsupported scaling strategy: {config.scaling_strategy}")
	if not config.selected_features:
		raise ValueError("Please select at least one feature.")
	if len(config.selected_features) != len(set(config.selected_features)):
		raise ValueError("Feature columns must be unique.")
	if target_column and target_column in config.selected_features:
		raise ValueError("The target column cannot be included in feature columns.")
	unknown = set(config.selected_features) - set(available_features)
	if unknown:
		raise ValueError(f"Unknown feature columns: {sorted(unknown)}")
	if config.feature_selection_enabled and not 1 <= config.feature_selection_k <= len(config.selected_features):
		raise ValueError("Feature-selection K must be between one and the number of selected features.")
	if config.outlier_enabled and config.outlier_method != "IQR":
		raise ValueError("Only IQR outlier handling is supported in Phase 4.")
	if config.outlier_enabled and config.outlier_action not in {"Clip", "Remove"}:
		raise ValueError("Outlier action must be Clip or Remove.")
	if config.outlier_enabled and (config.lower_multiplier < 0 or config.upper_multiplier < 0):
		raise ValueError("Outlier multipliers must be non-negative.")
	allowed_feature_settings = {
		"missing_strategy",
		"constant_value",
		"outlier_method",
		"scaling_strategy",
		"encoding_strategy",
		"handle_unknown_categories",
	}
	for column, settings in config.feature_configs.items():
		if column not in available_features:
			raise ValueError(f"Unknown feature configuration: {column}")
		if not isinstance(settings, dict) or set(settings) - allowed_feature_settings:
			raise ValueError(f"Invalid preprocessing settings for feature: {column}")
		if settings.get("missing_strategy", "None") not in {"None", "Mean", "Median", "Most Frequent", "Constant"}:
			raise ValueError(f"Unsupported missing-value strategy for feature: {column}")
		if settings.get("outlier_method", "None") not in {"None", "IQR", "Z-score"}:
			raise ValueError(f"Unsupported outlier method for feature: {column}")
		if settings.get("scaling_strategy", "None") not in {"None", "StandardScaler", "MinMaxScaler", "RobustScaler", "MaxAbsScaler"}:
			raise ValueError(f"Unsupported scaling strategy for feature: {column}")
		if settings.get("encoding_strategy", "None") not in {"None", "One-Hot Encoding", "Ordinal Encoding"}:
			raise ValueError(f"Unsupported encoding strategy for feature: {column}")
		if "handle_unknown_categories" in settings and not isinstance(settings["handle_unknown_categories"], bool):
			raise ValueError(f"Unknown-category handling must be a boolean for feature: {column}")
	if config.problem_type not in {"classification", "regression"}:
		raise ValueError("A valid classification or regression problem type is required.")


def build_preprocessing_pipeline(
	config: PreprocessingConfig,
	numeric_columns: list[str],
	categorical_columns: list[str],
	datetime_columns: list[str] | None = None,
) -> Pipeline:
	"""Build an unfitted leakage-safe sklearn preprocessing pipeline.

	The caller must split data first and call ``pipeline.fit(X_train, y_train)``.
	This function never fits on the uploaded dataset.
	"""
	datetime_set = set(datetime_columns or [])
	transformers: list[tuple[str, Any, list[str]]] = []
	for index, column in enumerate(config.selected_features):
		settings = config.feature_configs.get(column, {})
		if column in numeric_columns:
			missing_strategy = settings.get("missing_strategy", config.numeric_missing_strategy)
			constant_value = settings.get("constant_value", config.numeric_constant_value)
			outlier_method = settings.get("outlier_method", "IQR" if config.outlier_enabled else "None")
			scaling_strategy = settings.get("scaling_strategy", config.scaling_strategy)
			steps: list[tuple[str, Any]] = []
			imputer = create_numeric_imputer(missing_strategy, constant_value)
			if imputer is not None:
				steps.append(("imputer", imputer))
			if outlier_method == "IQR" and config.outlier_action == "Clip":
				steps.append(("outliers", IQRTransformer("clip", config.lower_multiplier, config.upper_multiplier)))
			elif outlier_method == "Z-score":
				steps.append(("outliers", ZScoreTransformer()))
			scaler = create_scaler(scaling_strategy)
			if scaler is not None:
				steps.append(("scaler", scaler))
		elif column in categorical_columns or column in datetime_set:
			missing_strategy = settings.get("missing_strategy", config.categorical_missing_strategy)
			constant_value = settings.get("constant_value", config.categorical_constant_value)
			encoding_strategy = settings.get("encoding_strategy", config.encoding_strategy)
			handle_unknown = settings.get("handle_unknown_categories", True)
			steps = []
			imputer = create_categorical_imputer(missing_strategy, str(constant_value))
			if imputer is not None:
				steps.append(("imputer", imputer))
			if column in datetime_set:
				steps.append(("to_string", FunctionTransformer(_datetime_to_string, feature_names_out="one-to-one")))
			encoder = create_encoder(encoding_strategy, handle_unknown)
			if encoder is not None:
				steps.append(("encoder", encoder))
		else:
			continue
		transformers.append((f"feature_{index}", Pipeline(steps) if steps else "passthrough", [column]))
	if not transformers:
		raise ValueError("At least one numerical or categorical feature is required.")

	steps: list[tuple[str, Any]] = [("preprocessor", ColumnTransformer(transformers=transformers, remainder="drop", verbose_feature_names_out=False))]
	if config.feature_selection_enabled:
		steps.append(("feature_selection", create_feature_selector(config.problem_type or "", config.feature_selection_method, config.feature_selection_k)))
	return Pipeline(steps)


def get_processed_feature_names(pipeline: Pipeline) -> list[str]:
	"""Return transformed feature names after a pipeline has been fitted."""
	names = pipeline.named_steps["preprocessor"].get_feature_names_out().tolist()
	if "feature_selection" in pipeline.named_steps:
		selector = pipeline.named_steps["feature_selection"]
		names = [name for name, selected in zip(names, selector.get_support()) if selected]
	return names


def fit_and_transform_training_data(pipeline: Pipeline, X_train: pd.DataFrame, y_train: pd.Series) -> Any:
	"""Fit preprocessing on training data only and return transformed training data."""
	return pipeline.fit_transform(X_train, y_train)


def _datetime_to_string(values: Any) -> pd.DataFrame:
	frame = values if isinstance(values, pd.DataFrame) else pd.DataFrame(values)
	return frame.astype("string").astype(object)
