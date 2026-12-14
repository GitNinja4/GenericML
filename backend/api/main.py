"""HTTP API and static frontend host for GenericML Studio."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from datetime import date, datetime
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from backend.core.settings import APP_TITLE
from backend.ml.data.analyzer import (
	calculate_skewness,
	detect_constant_columns,
	detect_high_cardinality,
	detect_high_correlations,
	detect_outliers,
	get_categorical_summary,
	get_column_metadata,
	get_correlation_matrix,
	get_dataset_quality,
	get_missing_value_summary,
	get_numerical_summary,
	summarize_classification_target,
	summarize_dataset,
	summarize_regression_target,
)
from backend.ml.data.loader import load_csv
from backend.ml.data.validator import validate_dataset, validate_target
from backend.ml.evaluation.evaluator import evaluate_pipeline
from backend.ml.mlflow.tracker import log_model_run
from backend.ml.models.model_factory import create_model
from backend.ml.models.registry import (
	MODEL_REGISTRY,
	get_available_models,
	get_model_families,
	get_model_metadata,
	get_models_by_family,
)
from backend.ml.prediction.predictor import predict_with_pipeline
from backend.ml.prediction.schema import build_prediction_schema
from backend.ml.preprocessing.pipeline_builder import (
	PreprocessingConfig,
	build_preprocessing_pipeline,
	get_processed_feature_names,
	validate_preprocessing_config,
)
from backend.ml.training.splitter import split_dataset
from backend.ml.training.workflow import train_models
from backend.ml.tuning.optuna_optimizer import tune_pipeline
from backend.ml.tuning.search_spaces import build_search_space
from backend.schemas.requests import (
	EvaluationRequest,
	MLflowRequest,
	ModelSelection,
	PredictionRequest,
	PreprocessingRequest,
	SplitConfiguration,
	TargetSelection,
	TrainingRequest,
	TuningApplyRequest,
	TuningRequest,
)
from backend.services.session_store import SessionRecord, session_manager


MAX_UPLOAD_BYTES = 200 * 1024 * 1024
logger = logging.getLogger(__name__)
PAGE_NAMES = (
	"dataset",
	"eda",
	"train_test_split",
	"preprocessing",
	"models",
	"training",
	"tuning",
	"evaluation",
	"mlflow",
	"prediction",
)

app = FastAPI(title=APP_TITLE, version="1.0.0")
app.add_middleware(
	CORSMiddleware,
	allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
	allow_methods=["*"],
	allow_headers=["*"],
)


def _session(session_id: str) -> SessionRecord:
	record = session_manager.get(session_id)
	if record is None:
		raise HTTPException(status_code=404, detail="This workflow session has expired. Start a new session.")
	return record


def _safe(value: Any) -> Any:
	if value is None or value is pd.NA:
		return None
	if isinstance(value, dict):
		return {str(key): _safe(item) for key, item in value.items()}
	if isinstance(value, (list, tuple)):
		return [_safe(item) for item in value]
	if isinstance(value, np.ndarray):
		return _safe(value.tolist())
	if isinstance(value, np.generic):
		return _safe(value.item())
	if isinstance(value, (datetime, date, pd.Timestamp)):
		return value.isoformat()
	if isinstance(value, float) and not math.isfinite(value):
		return None
	if isinstance(value, (str, int, float, bool)):
		return value
	return str(value)


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
	if frame.empty:
		return []
	return json.loads(frame.to_json(orient="records", date_format="iso", default_handler=str))


def _clear_evaluation_state(state: dict[str, Any]) -> None:
	state.update(
		{
			"evaluation_results": {},
			"best_pipeline": None,
			"final_model_name": None,
			"mlflow_run_information": {},
			"prediction_schema": [],
			"prediction_result": None,
		}
	)


def _clear_post_training_state(state: dict[str, Any]) -> None:
	state.update(
		{
			"training_results": {},
			"trained_models": {},
			"training_configuration": {},
			"validation_configuration": None,
			"tuning_results": {},
			"tuned_models": {},
		}
	)
	_clear_evaluation_state(state)


def _clear_split_and_downstream(state: dict[str, Any]) -> None:
	state.update(
		{
			"X_train": None,
			"X_test": None,
			"y_train": None,
			"y_test": None,
			"split_completed": False,
			"split_summary": None,
			"train_test_split_source": None,
			"preprocessing_config": {},
			"preprocessing_pipeline": None,
			"selected_features": [],
			"excluded_features": [],
			"preprocessing_applied": False,
			"selected_models": [],
			"selected_models_by_type": {"classification": [], "regression": []},
			"model_configs": {},
		}
	)
	_clear_post_training_state(state)


def _dataset_or_400(state: dict[str, Any]) -> pd.DataFrame:
	dataset = state.get("dataset")
	if dataset is None or not state.get("dataset_valid"):
		raise HTTPException(status_code=400, detail="Upload and validate a CSV dataset first.")
	return dataset


def _session_summary(state: dict[str, Any]) -> dict[str, Any]:
	dataset = state.get("dataset")
	summary = summarize_dataset(dataset) if dataset is not None else None
	completed = {
		"dataset": bool(state.get("dataset_valid") and state.get("target_column") and state.get("problem_type")),
		"eda": "eda" in state.get("visited_pages", []),
		"train_test_split": bool(state.get("split_completed")),
		"preprocessing": bool(state.get("preprocessing_applied")),
		"models": bool(state.get("selected_models")),
		"training": bool(state.get("trained_models")),
		"tuning": bool(state.get("tuning_results") or state.get("tuned_models")),
		"evaluation": bool(state.get("evaluation_results")),
		"mlflow": bool(state.get("mlflow_run_information")),
		"prediction": state.get("best_pipeline") is not None,
	}
	return {
		"dataset_name": state.get("dataset_name"),
		"dataset_file_size": state.get("dataset_file_size"),
		"dataset_fingerprint": state.get("dataset_fingerprint"),
		"dataset_valid": bool(state.get("dataset_valid")),
		"dataset_summary": _safe(summary),
		"columns": dataset.columns.tolist() if dataset is not None else [],
		"target_column": state.get("target_column"),
		"problem_type": state.get("problem_type"),
		"detected_problem_type": state.get("detected_problem_type"),
		"problem_type_selection": state.get("problem_type_selection"),
		"dataset_warnings": state.get("dataset_warnings", []),
		"split_completed": bool(state.get("split_completed")),
		"split_summary": _safe(state.get("split_summary")),
		"preprocessing_applied": bool(state.get("preprocessing_applied")),
		"preprocessing_config": _safe(state.get("preprocessing_config", {})),
		"selected_features": state.get("selected_features", []),
		"selected_models": state.get("selected_models", []),
		"model_configs": _safe(state.get("model_configs", {})),
		"trained_models": list(state.get("trained_models", {})),
		"train_test_split_config": _safe(state.get("train_test_split_config", {})),
		"final_model_name": state.get("final_model_name"),
		"completed": completed,
	}


def _dataset_payload(state: dict[str, Any], rows: int = 10) -> dict[str, Any]:
	dataset = _dataset_or_400(state)
	return {
		**_session_summary(state),
		"preview": _records(dataset.head(rows)),
		"column_metadata": _records(get_column_metadata(dataset)),
		"target_summary": _target_summary(state),
	}


def _build_preprocessing_from_request(
	dataset: pd.DataFrame,
	state: dict[str, Any],
	request: PreprocessingRequest,
) -> tuple[PreprocessingConfig, Any]:
	target_column = state.get("target_column")
	config_values = request.model_dump()
	config_values.update(
		{
			"excluded_features": [
				column for column in dataset.columns if column != target_column and column not in request.selected_features
			],
			"target_column": target_column,
			"problem_type": state.get("problem_type"),
		}
	)
	config = PreprocessingConfig(**config_values)
	numeric = dataset.select_dtypes(include="number").columns.tolist()
	datetime_columns = dataset.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()
	categorical = dataset.select_dtypes(include=["object", "category", "string", "bool"]).columns.tolist()
	categorical.extend(column for column in datetime_columns if column not in categorical)
	validate_preprocessing_config(
		config,
		[column for column in dataset.columns if column != target_column],
		target_column,
	)
	pipeline = build_preprocessing_pipeline(config, numeric, categorical, datetime_columns)
	return config, pipeline


def _target_summary(state: dict[str, Any]) -> dict[str, Any] | None:
	dataset = state.get("dataset")
	column = state.get("target_column")
	problem_type = state.get("problem_type")
	if dataset is None or column not in dataset.columns or not problem_type:
		return None
	target = dataset[column]
	if problem_type == "classification":
		report = summarize_classification_target(target)
		report["class_counts"] = _records(report["class_counts"])
		return _safe(report)
	return _safe(summarize_regression_target(target))


@app.get("/api/health")
def health() -> dict[str, str]:
	return {"status": "ok"}


@app.post("/api/sessions")
def create_session() -> dict[str, Any]:
	session_id, record = session_manager.create()
	return {"sessionId": session_id, "workflow": _session_summary(record.state)}


@app.get("/api/session")
def get_session(session_id: str = Header(alias="X-Session-Id")) -> dict[str, Any]:
	record = _session(session_id)
	with record.lock:
		return _session_summary(record.state)


@app.delete("/api/session")
def reset_session(session_id: str = Header(alias="X-Session-Id")) -> dict[str, Any]:
	record = _session(session_id)
	with record.lock:
		from backend.services.session_store import new_session_state

		record.state = new_session_state()
		return _session_summary(record.state)


@app.get("/api/dataset")
def get_dataset(rows: int = 10, session_id: str = Header(alias="X-Session-Id")) -> dict[str, Any]:
	if rows not in {10, 25, 50, 100}:
		raise HTTPException(status_code=422, detail="Preview rows must be 10, 25, 50, or 100.")
	record = _session(session_id)
	with record.lock:
		return _dataset_payload(record.state, rows)


@app.post("/api/dataset/upload")
async def upload_dataset(
	file: UploadFile = File(...),
	session_id: str = Header(alias="X-Session-Id"),
) -> dict[str, Any]:
	record = _session(session_id)
	if not file.filename or Path(file.filename).suffix.casefold() != ".csv":
		raise HTTPException(status_code=400, detail="Upload a file with the .csv extension.")
	content = await file.read(MAX_UPLOAD_BYTES + 1)
	if len(content) > MAX_UPLOAD_BYTES:
		raise HTTPException(status_code=413, detail="CSV files must be 200 MB or smaller.")
	with record.lock:
		state = record.state
		fingerprint = hashlib.sha256(content).hexdigest()
		try:
			dataset = load_csv(BytesIO(content))
			validation = validate_dataset(dataset)
		except ValueError as exc:
			from backend.services.session_store import new_session_state

			record.state = new_session_state()
			raise HTTPException(status_code=400, detail=str(exc)) from exc
		if state.get("dataset_fingerprint") != fingerprint:
			from backend.services.session_store import new_session_state

			record.state = new_session_state()
			state = record.state
		state.update(
			{
				"dataset": dataset,
				"dataset_name": Path(file.filename).name,
				"dataset_file_size": len(content),
				"dataset_fingerprint": fingerprint,
				"dataset_valid": True,
				"dataset_warnings": validation["warnings"]["all_missing_columns"],
			}
		)
		return _dataset_payload(state)


@app.post("/api/dataset/target")
def select_target(
	request: TargetSelection,
	session_id: str = Header(alias="X-Session-Id"),
) -> dict[str, Any]:
	record = _session(session_id)
	with record.lock:
		state = record.state
		dataset = _dataset_or_400(state)
		if request.column not in dataset.columns:
			raise HTTPException(status_code=400, detail="Choose a column from the uploaded dataset.")
		from backend.ml.data.analyzer import detect_problem_type

		try:
			detected = detect_problem_type(dataset[request.column])
			problem_type = (
				detected
				if request.problem_type_selection == "Automatic"
				else request.problem_type_selection.casefold()
			)
			target_report = validate_target(dataset[request.column], problem_type=problem_type)
		except ValueError as exc:
			raise HTTPException(status_code=400, detail=str(exc)) from exc
		target_changed = state.get("target_column") != request.column
		problem_changed = state.get("problem_type") not in {None, problem_type}
		if target_changed or problem_changed:
			_clear_split_and_downstream(state)
		state.update(
			{
				"target_column": request.column,
				"problem_type": problem_type,
				"detected_problem_type": detected,
				"problem_type_selection": request.problem_type_selection,
			}
		)
		return {
			**_dataset_payload(state),
			"target_validation": _safe(target_report),
			"problem_type_warning": (
				request.problem_type_selection != "Automatic" and problem_type != detected
			),
		}


@app.get("/api/eda")
def get_eda(session_id: str = Header(alias="X-Session-Id")) -> dict[str, Any]:
	record = _session(session_id)
	with record.lock:
		state = record.state
		dataset = _dataset_or_400(state)
		state["visited_pages"] = list(dict.fromkeys([*state.get("visited_pages", []), "eda"]))
		numeric_columns = dataset.select_dtypes(include="number").columns.tolist()
		categorical_columns = dataset.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
		correlation = get_correlation_matrix(dataset)
		categorical_summaries = {
			column: _records(get_categorical_summary(dataset, column).head(50))
			for column in categorical_columns
		}
		insights = [
			f"Dataset has {len(dataset):,} rows and {len(dataset.columns):,} columns.",
			"No missing values detected."
			if not dataset.isna().any().any()
			else f"{int(dataset.isna().sum().sum()):,} missing value(s) detected.",
		]
		constants = detect_constant_columns(dataset)
		high_cardinality = detect_high_cardinality(dataset)
		strong_correlations = detect_high_correlations(dataset)
		if constants:
			insights.append(f"Constant columns: {', '.join(constants)}.")
		if not high_cardinality.empty:
			insights.append(f"{len(high_cardinality)} high-cardinality categorical feature(s) detected.")
		if not strong_correlations.empty:
			insights.append(f"{len(strong_correlations)} strong numerical correlation(s) detected.")
		skewness = calculate_skewness(dataset)
		if not skewness.empty and skewness["Strong Skewness"].any():
			insights.append("Strong skewness detected in one or more numerical features.")
		target = _target_summary(state)
		if state.get("problem_type") == "classification" and target and target.get("imbalanced"):
			insights.append("Potential class imbalance detected in the selected target.")
		return {
			"summary": _safe(summarize_dataset(dataset)),
			"quality": _records(get_dataset_quality(dataset)),
			"missing": _records(get_missing_value_summary(dataset)),
			"numerical": _records(get_numerical_summary(dataset)),
			"categorical_summaries": categorical_summaries,
			"outliers": _records(detect_outliers(dataset)),
			"high_correlations": _records(strong_correlations),
			"high_cardinality": _records(high_cardinality),
			"skewness": _records(skewness),
			"correlation": {
				"columns": correlation.columns.tolist(),
				"values": _safe(correlation.where(pd.notna(correlation), None).values.tolist()),
			},
			"target": target,
			"insights": insights,
			"numeric_columns": numeric_columns,
			"categorical_columns": categorical_columns,
		}


@app.post("/api/split")
def create_split(
	request: SplitConfiguration,
	session_id: str = Header(alias="X-Session-Id"),
) -> dict[str, Any]:
	record = _session(session_id)
	with record.lock:
		state = record.state
		dataset = _dataset_or_400(state)
		target_column = state.get("target_column")
		problem_type = state.get("problem_type")
		if not target_column or not problem_type:
			raise HTTPException(status_code=400, detail="Select and validate a target before splitting.")
		features = dataset.drop(columns=[target_column])
		try:
			partitions = split_dataset(
				features,
				dataset[target_column],
				problem_type,
				request.test_size,
				request.random_state,
				stratified=request.stratified,
			)
		except ValueError as exc:
			raise HTTPException(status_code=400, detail=str(exc)) from exc
		_clear_split_and_downstream(state)
		state.update(
			{
				"X_train": partitions[0],
				"X_test": partitions[1],
				"y_train": partitions[2],
				"y_test": partitions[3],
				"split_completed": True,
				"train_test_split_config": request.model_dump(),
				"split_summary": {
					"train_rows": len(partitions[0]),
					"test_rows": len(partitions[1]),
					"feature_count": features.shape[1],
					"test_size": request.test_size,
					"stratified": request.stratified and problem_type == "classification",
				},
				"train_test_split_source": {
					"dataset_fingerprint": state.get("dataset_fingerprint"),
					"target_column": target_column,
					"problem_type": problem_type,
				},
			}
		)
		return state["split_summary"]


@app.post("/api/preprocessing")
def apply_preprocessing(
	request: PreprocessingRequest,
	session_id: str = Header(alias="X-Session-Id"),
) -> dict[str, Any]:
	record = _session(session_id)
	with record.lock:
		state = record.state
		dataset = _dataset_or_400(state)
		if not state.get("split_completed"):
			raise HTTPException(status_code=400, detail="Create the train/test split before preprocessing.")
		selected = request.selected_features
		try:
			config, pipeline = _build_preprocessing_from_request(dataset, state, request)
		except ValueError as exc:
			raise HTTPException(status_code=400, detail=str(exc)) from exc
		if state.get("preprocessing_config") != config.to_dict():
			state["selected_models"] = []
			state["selected_models_by_type"] = {"classification": [], "regression": []}
			state["model_configs"] = {}
			_clear_post_training_state(state)
		state.update(
			{
				"preprocessing_config": config.to_dict(),
				"preprocessing_pipeline": pipeline,
				"selected_features": selected,
				"excluded_features": config.excluded_features,
				"preprocessing_applied": True,
			}
		)
		target_column = state.get("target_column")
		return {
			"preprocessing_config": config.to_dict(),
			"selected_features": selected,
			"excluded_features": config.excluded_features,
			"feature_metadata": _records(get_column_metadata(dataset.drop(columns=[target_column]))),
		}


@app.post("/api/preprocessing/preview")
def preview_preprocessing(
	request: PreprocessingRequest,
	session_id: str = Header(alias="X-Session-Id"),
) -> dict[str, Any]:
	record = _session(session_id)
	with record.lock:
		state = record.state
		dataset = _dataset_or_400(state)
		if not state.get("split_completed"):
			raise HTTPException(status_code=400, detail="Create the train/test split before previewing preprocessing.")
		try:
			config, pipeline = _build_preprocessing_from_request(dataset, state, request)
			selected = config.selected_features
			X_train = state["X_train"].loc[:, selected]
			y_train = state["y_train"]
			input_preview = state["X_test"].loc[:, selected].head(10)
			pipeline.fit(X_train, y_train)
			transformed = pipeline.transform(input_preview)
			feature_names = get_processed_feature_names(pipeline)
			transformed_frame = pd.DataFrame(transformed, columns=feature_names)
		except (KeyError, TypeError, ValueError) as exc:
			raise HTTPException(status_code=400, detail=f"Unable to preview these preprocessing settings: {exc}") from exc
		return {
			"input_feature_names": selected,
			"output_feature_names": feature_names,
			"input_feature_count": len(selected),
			"output_feature_count": len(feature_names),
			"input_preview": _records(input_preview.reset_index(drop=True)),
			"transformed_preview": _records(transformed_frame),
			"fit_rows": int(len(X_train)),
			"preview_rows": int(len(transformed_frame)),
			"fit_scope": "Training split only",
		}


@app.get("/api/models")
def list_models(
	problem_type: str,
	family: str = "All Families",
	session_id: str = Header(alias="X-Session-Id"),
) -> dict[str, Any]:
	_session(session_id)
	if problem_type not in {"classification", "regression"}:
		raise HTTPException(status_code=400, detail="Problem type must be classification or regression.")
	try:
		names = get_models_by_family(problem_type, family)
	except ValueError as exc:
		raise HTTPException(status_code=400, detail=str(exc)) from exc
	models = []
	for name in names:
		metadata = get_model_metadata(name)
		models.append(
			{
				"name": metadata.name,
				"problem_type": metadata.problem_type,
				"family": metadata.family,
				"description": metadata.description,
				"default_parameters": _safe(metadata.default_parameters),
				"parameter_schema": [
					{
						"name": parameter.name,
						"label": parameter.label,
						"control": parameter.control,
						"minimum": parameter.minimum,
						"maximum": parameter.maximum,
						"step": parameter.step,
						"options": _safe(parameter.options),
						"format": parameter.format,
					}
					for parameter in metadata.parameter_schema
				],
			}
		)
	return {
		"models": models,
		"families": get_model_families(problem_type),
	}


@app.post("/api/models")
def select_models(
	request: ModelSelection,
	session_id: str = Header(alias="X-Session-Id"),
) -> dict[str, Any]:
	record = _session(session_id)
	with record.lock:
		state = record.state
		if not state.get("preprocessing_applied") or not state.get("selected_features"):
			raise HTTPException(status_code=400, detail="Apply preprocessing before selecting models.")
		problem_type = state.get("problem_type")
		available = set(get_available_models(problem_type))
		if not request.selected_models:
			raise HTTPException(status_code=400, detail="Select at least one model.")
		if len(request.selected_models) != len(set(request.selected_models)):
			raise HTTPException(status_code=400, detail="Model selections must be unique.")
		invalid = sorted(set(request.selected_models) - available)
		if invalid:
			raise HTTPException(status_code=400, detail=f"Models are not available for {problem_type}: {invalid}")
		for name in request.selected_models:
			try:
				create_model(name, problem_type, request.model_configs.get(name))
			except (TypeError, ValueError) as exc:
				raise HTTPException(status_code=400, detail=f"Invalid parameters for {name}: {exc}") from exc
		changed = (
			request.selected_models != state.get("selected_models")
			or request.model_configs != state.get("model_configs")
		)
		if changed:
			_clear_post_training_state(state)
		state["selected_models"] = request.selected_models
		state["selected_models_by_type"][problem_type] = request.selected_models
		state["model_configs"] = request.model_configs
		return {
			"selected_models": state["selected_models"],
			"model_configs": _safe(state["model_configs"]),
		}


@app.post("/api/training")
def run_training(
	request: TrainingRequest,
	session_id: str = Header(alias="X-Session-Id"),
) -> dict[str, Any]:
	record = _session(session_id)
	with record.lock:
		state = record.state
		_dataset_or_400(state)
		if not state.get("split_completed") or state.get("X_train") is None:
			raise HTTPException(status_code=400, detail="Create a train/test split before training.")
		source = state.get("train_test_split_source") or {}
		expected = {
			"dataset_fingerprint": state.get("dataset_fingerprint"),
			"target_column": state.get("target_column"),
			"problem_type": state.get("problem_type"),
		}
		if source != expected:
			raise HTTPException(status_code=400, detail="The dataset target changed. Recreate the train/test split.")
		if not state.get("preprocessing_applied") or state.get("preprocessing_pipeline") is None:
			raise HTTPException(status_code=400, detail="Apply preprocessing before training.")
		if not state.get("selected_models"):
			raise HTTPException(status_code=400, detail="Select at least one model before training.")
		features = state["X_train"].loc[:, state["selected_features"]].copy()
		if len(features) != len(state["y_train"]) or not features.index.equals(state["y_train"].index):
			raise HTTPException(status_code=400, detail="Training features and target are not row-aligned.")
		try:
			result = train_models(
				features,
				state["y_train"],
				state["preprocessing_pipeline"],
				state["selected_models"],
				state["problem_type"],
				model_configs=state["model_configs"],
				preprocessing_config=state["preprocessing_config"],
				cv_folds=request.cv_folds,
				random_state=request.random_state,
				shuffle=request.shuffle,
				scoring_metric=request.scoring_metric,
				validation_strategy=request.validation_strategy,
				sampling_method=request.sampling_method,
			)
		except ValueError as exc:
			raise HTTPException(status_code=400, detail=str(exc)) from exc
		state["trained_models"] = result["trained_models"]
		state["training_results"] = result["training_results"]
		state["training_configuration"] = request.model_dump()
		state["validation_configuration"] = result["validation_configuration"]
		state["tuning_results"] = {}
		state["tuned_models"] = {}
		_clear_evaluation_state(state)
		return {
			"training_results": _safe(result["training_results"]),
			"successful": sum(item["status"] == "trained" for item in result["training_results"].values()),
			"failed": sum(item["status"] != "trained" for item in result["training_results"].values()),
			"training_rows": len(features),
			"protected_test_rows": len(state["X_test"]),
			"dataset_name": state["dataset_name"],
		}


@app.get("/api/training/results")
def training_results(session_id: str = Header(alias="X-Session-Id")) -> dict[str, Any]:
	record = _session(session_id)
	with record.lock:
		return {"training_results": _safe(record.state.get("training_results", {}))}


@app.get("/api/tuning/search-space")
def tuning_search_space(
	model_name: str,
	session_id: str = Header(alias="X-Session-Id"),
) -> dict[str, Any]:
	record = _session(session_id)
	with record.lock:
		state = record.state
		if model_name not in state.get("trained_models", {}):
			raise HTTPException(status_code=400, detail="Train this model before tuning it.")
		try:
			search_space = build_search_space(model_name, state["problem_type"])
		except ValueError as exc:
			raise HTTPException(status_code=400, detail=str(exc)) from exc
		return {"search_space": _safe(search_space)}


@app.post("/api/tuning")
def run_tuning(
	request: TuningRequest,
	session_id: str = Header(alias="X-Session-Id"),
) -> dict[str, Any]:
	record = _session(session_id)
	with record.lock:
		state = record.state
		model = state.get("trained_models", {}).get(request.model_name)
		if model is None:
			raise HTTPException(status_code=400, detail="Train the selected model before tuning it.")
		if state.get("X_train") is None or state.get("y_train") is None:
			raise HTTPException(status_code=400, detail="The training partition is unavailable.")
		try:
			search_space = build_search_space(request.model_name, state["problem_type"])
			if not search_space:
				raise ValueError("This model has no registry-configured parameters to tune.")
			valid_metrics = {
				"classification": {"accuracy", "precision", "recall", "f1"},
				"regression": {"mae", "mse", "rmse", "r2"},
			}[state["problem_type"]]
			default_metric = "accuracy" if state["problem_type"] == "classification" else "r2"
			metric = state.get("training_results", {}).get(request.model_name, {}).get("scoring_metric")
			if metric is None:
				metric = default_metric
			elif not isinstance(metric, str) or metric not in valid_metrics:
				logger.warning(
					"Ignoring invalid saved tuning metric for %s; using %s",
					request.model_name,
					default_metric,
				)
				metric = default_metric
			scoring = {
				"mae": "neg_mean_absolute_error",
				"mse": "neg_mean_squared_error",
				"rmse": "neg_root_mean_squared_error",
			}.get(metric, metric)
			result = tune_pipeline(
				model["pipeline"],
				state["X_train"].loc[:, state["selected_features"]],
				state["y_train"],
				search_space,
				request.method,
				request.cv_folds,
				scoring,
				request.random_state,
				n_iter=request.budget if request.method == "Random Search" else 20,
				trials=request.budget if request.method == "Optuna" else 20,
			)
		except (ValueError, RuntimeError) as exc:
			raise HTTPException(status_code=400, detail=str(exc)) from exc
		state.setdefault("tuning_results", {})[request.model_name] = result
		return {
			"model_name": request.model_name,
			"best_params": _safe(result["best_params"]),
			"best_score": result["best_score"],
			"candidate_count": result["candidate_count"],
			"tuning_time_seconds": result["tuning_time_seconds"],
			"method": result["method"],
			"cv_folds": result["cv_folds"],
			"scoring": result["scoring"],
		}


@app.get("/api/tuning/result")
def tuning_result(
	model_name: str,
	session_id: str = Header(alias="X-Session-Id"),
) -> dict[str, Any] | None:
	record = _session(session_id)
	with record.lock:
		result = record.state.get("tuning_results", {}).get(model_name)
		if result is None:
			return None
		return {
			"model_name": model_name,
			"best_params": _safe(result["best_params"]),
			"best_score": result["best_score"],
			"candidate_count": result["candidate_count"],
			"tuning_time_seconds": result["tuning_time_seconds"],
			"method": result["method"],
			"cv_folds": result["cv_folds"],
			"scoring": result["scoring"],
		}


@app.post("/api/tuning/apply")
def apply_tuned_model(
	request: TuningApplyRequest,
	session_id: str = Header(alias="X-Session-Id"),
) -> dict[str, Any]:
	record = _session(session_id)
	with record.lock:
		state = record.state
		result = state.get("tuning_results", {}).get(request.model_name)
		model = state.get("trained_models", {}).get(request.model_name)
		if result is None or model is None:
			raise HTTPException(status_code=400, detail="Run tuning for this model before applying its parameters.")
		_clear_evaluation_state(state)
		state.setdefault("tuned_models", {})[request.model_name] = result
		model["pipeline"] = result["best_estimator"]
		model["parameters"].update(result["best_params"])
		state["model_configs"].setdefault(request.model_name, {}).update(result["best_params"])
		state["best_pipeline"] = result["best_estimator"]
		state["final_model_name"] = request.model_name
		return {
			"model_name": request.model_name,
			"best_params": _safe(result["best_params"]),
			"best_score": result["best_score"],
		}


@app.post("/api/evaluation")
def evaluate_model(
	request: EvaluationRequest,
	session_id: str = Header(alias="X-Session-Id"),
) -> dict[str, Any]:
	record = _session(session_id)
	with record.lock:
		state = record.state
		if not state.get("split_completed") or state.get("X_test") is None or state.get("y_test") is None:
			raise HTTPException(status_code=400, detail="The protected test set is unavailable.")
		model = state.get("trained_models", {}).get(request.model_name)
		if model is None:
			raise HTTPException(status_code=400, detail="Train a model before evaluation.")
		pipeline = model["pipeline"]
		model_state = "Tuned" if request.model_name in state.get("tuned_models", {}) else "Original"
		try:
			result = evaluate_pipeline(pipeline, state["X_test"].loc[:, state["selected_features"]], state["y_test"], state["problem_type"])
		except (ValueError, TypeError) as exc:
			raise HTTPException(status_code=400, detail=str(exc)) from exc
		result.update({"model_name": request.model_name, "model_state": model_state})
		state["best_pipeline"] = pipeline
		state["final_model_name"] = request.model_name
		state["evaluation_results"] = result
		state["prediction_schema"] = []
		state["prediction_result"] = None
		state["mlflow_run_information"] = {}
		return _safe(result)


@app.get("/api/evaluation/result")
def evaluation_result(session_id: str = Header(alias="X-Session-Id")) -> dict[str, Any] | None:
	record = _session(session_id)
	with record.lock:
		result = record.state.get("evaluation_results") or None
		return _safe(result)


@app.post("/api/mlflow")
def log_mlflow_run(
	request: MLflowRequest,
	session_id: str = Header(alias="X-Session-Id"),
) -> dict[str, Any]:
	record = _session(session_id)
	with record.lock:
		state = record.state
		model_name = state.get("final_model_name")
		model = state.get("trained_models", {}).get(model_name)
		evaluation = state.get("evaluation_results") or {}
		if model is None or not evaluation or evaluation.get("model_name") != model_name:
			raise HTTPException(status_code=400, detail="Evaluate the selected final model before logging it.")
		pipeline = state.get("best_pipeline") or model.get("pipeline")
		parameters: dict[str, Any] = {f"model.{key}": value for key, value in model.get("parameters", {}).items()}
		parameters.update(
			{
				"model_name": model_name,
				"sampling_method": model.get("sampling_method", "Disabled"),
				"validation_strategy": model.get("validation_configuration", {}).get("validation_strategy", "None"),
				"preprocessing": model.get("preprocessing_config", {}),
			}
		)
		metrics: dict[str, float] = {}
		for name, value in model.get("training_metrics", {}).items():
			metrics[f"train_{name}"] = float(value)
		for name, value in evaluation.items():
			if isinstance(value, (int, float, np.number)) and name != "sample_count":
				metrics[f"test_{name}"] = float(value)
		tuning = state.get("tuning_results", {}).get(model_name, {})
		if tuning.get("best_score") is not None:
			metrics["tuning_best_cv_score"] = float(tuning["best_score"])
		try:
			run = log_model_run(
				request.experiment_name,
				model_name,
				pipeline,
				parameters,
				metrics,
				tags={
					"problem_type": str(state.get("problem_type")),
					"model_state": str(evaluation.get("model_state", "Original")),
				},
			)
		except Exception as exc:
			raise HTTPException(status_code=500, detail=f"MLflow logging failed: {exc}") from exc
		state["mlflow_run_information"] = run
		return _safe(run)


@app.get("/api/mlflow/run")
def mlflow_run(session_id: str = Header(alias="X-Session-Id")) -> dict[str, Any] | None:
	record = _session(session_id)
	with record.lock:
		run = record.state.get("mlflow_run_information") or None
		return _safe(run)


@app.get("/api/prediction/schema")
def prediction_schema(session_id: str = Header(alias="X-Session-Id")) -> dict[str, Any]:
	record = _session(session_id)
	with record.lock:
		state = record.state
		dataset = _dataset_or_400(state)
		if state.get("best_pipeline") is None or not state.get("target_column"):
			raise HTTPException(status_code=400, detail="Select and evaluate a final pipeline before prediction.")
		try:
			schema = build_prediction_schema(dataset, state["target_column"], state.get("selected_features") or None)
		except ValueError as exc:
			raise HTTPException(status_code=400, detail=str(exc)) from exc
		state["prediction_schema"] = schema
		return {"schema": _safe(schema), "model_name": state.get("final_model_name")}


@app.post("/api/prediction")
def predict(
	request: PredictionRequest,
	session_id: str = Header(alias="X-Session-Id"),
) -> dict[str, Any]:
	record = _session(session_id)
	with record.lock:
		state = record.state
		if state.get("best_pipeline") is None:
			raise HTTPException(status_code=400, detail="Select and evaluate a final pipeline before prediction.")
		schema = state.get("prediction_schema")
		if not schema:
			raise HTTPException(status_code=400, detail="Load the prediction schema before submitting inputs.")
		try:
			result = predict_with_pipeline(
				state["best_pipeline"],
				request.values,
				schema,
				state["problem_type"],
			)
		except (ValueError, TypeError) as exc:
			raise HTTPException(status_code=400, detail=str(exc)) from exc
		state["prediction_result"] = result
		return _safe(result)


@app.get("/api/prediction/result")
def prediction_result(session_id: str = Header(alias="X-Session-Id")) -> dict[str, Any] | None:
	record = _session(session_id)
	with record.lock:
		result = record.state.get("prediction_result") or None
		return _safe(result)


frontend_dist = Path(__file__).resolve().parents[2] / "frontend" / "dist"
if frontend_dist.is_dir():
	app.mount("/", StaticFiles(directory=frontend_dist, html=True), name="frontend")


if __name__ == "__main__":
	uvicorn.run(
		"backend.api.main:app",
		host=os.environ.get("HOST", "127.0.0.1"),
		port=int(os.environ.get("APP_PORT", "8000")),
		reload=True,
	)
