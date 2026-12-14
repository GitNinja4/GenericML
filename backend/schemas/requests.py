"""Validated API request models."""

from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.core.settings import DEFAULT_RANDOM_STATE, DEFAULT_TEST_SIZE


class TargetSelection(BaseModel):
	column: str
	problem_type_selection: Literal["Automatic", "Classification", "Regression"] = "Automatic"


class SplitConfiguration(BaseModel):
	test_size: float = Field(default=DEFAULT_TEST_SIZE, ge=0.1, le=0.5)
	random_state: int = Field(default=DEFAULT_RANDOM_STATE, ge=0)
	stratified: bool = True


class PreprocessingRequest(BaseModel):
	numeric_missing_strategy: Literal["None", "Mean", "Median", "Constant", "Drop"] = "None"
	numeric_constant_value: float = 0.0
	categorical_missing_strategy: Literal["None", "Most Frequent", "Constant", "Drop"] = "None"
	categorical_constant_value: str = "Missing"
	outlier_enabled: bool = False
	outlier_method: Literal["IQR"] = "IQR"
	outlier_action: Literal["Clip", "Remove"] = "Clip"
	lower_multiplier: float = Field(default=1.5, ge=0)
	upper_multiplier: float = Field(default=1.5, ge=0)
	encoding_strategy: Literal["None", "One-Hot Encoding", "Ordinal Encoding"] = "One-Hot Encoding"
	scaling_strategy: Literal["None", "StandardScaler", "MinMaxScaler", "RobustScaler", "MaxAbsScaler"] = "None"
	feature_selection_enabled: bool = False
	feature_selection_method: Literal["SelectKBest"] = "SelectKBest"
	feature_selection_k: int = Field(default=10, ge=1)
	selected_features: list[str] = Field(default_factory=list)
	feature_configs: dict[str, dict[str, Any]] = Field(default_factory=dict)


class ModelSelection(BaseModel):
	selected_models: list[str]
	model_configs: dict[str, dict[str, Any]] = Field(default_factory=dict)


class TrainingRequest(BaseModel):
	validation_strategy: Literal["None", "K-Fold Cross-Validation"] = "None"
	cv_folds: int = Field(default=5, ge=2, le=20)
	random_state: int = Field(default=DEFAULT_RANDOM_STATE, ge=0)
	shuffle: bool = True
	scoring_metric: str | None = None
	sampling_method: Literal["Disabled", "SMOTE", "SMOTENC"] = "Disabled"


class TuningRequest(BaseModel):
	model_name: str
	method: Literal["Grid Search", "Random Search", "Optuna"] = "Grid Search"
	cv_folds: int = Field(default=3, ge=2, le=20)
	random_state: int = Field(default=DEFAULT_RANDOM_STATE, ge=0)
	budget: int = Field(default=20, ge=1, le=200)


class TuningApplyRequest(BaseModel):
	model_name: str


class EvaluationRequest(BaseModel):
	model_name: str


class MLflowRequest(BaseModel):
	experiment_name: str = "GenericML_Experiment"


class PredictionRequest(BaseModel):
	values: dict[str, Any]
