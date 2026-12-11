"""In-memory, per-browser workflow sessions for the API."""

from __future__ import annotations

from dataclasses import dataclass, field
from threading import RLock
from typing import Any
from uuid import uuid4

from backend.core.settings import DEFAULT_RANDOM_STATE, DEFAULT_STRATIFIED_SPLIT, DEFAULT_TEST_SIZE


def new_session_state() -> dict[str, Any]:
	"""Return a fresh state container for one workflow session."""
	return {
		"current_page": "dataset",
		"visited_pages": ["dataset"],
		"dataset": None,
		"dataset_name": None,
		"dataset_file_size": None,
		"dataset_fingerprint": None,
		"dataset_valid": False,
		"dataset_warnings": [],
		"target_column": None,
		"problem_type": None,
		"detected_problem_type": None,
		"problem_type_selection": "Automatic",
		"preprocessing_config": {},
		"preprocessing_pipeline": None,
		"selected_features": [],
		"excluded_features": [],
		"preprocessing_applied": False,
		"selected_models": [],
		"selected_models_by_type": {"classification": [], "regression": []},
		"model_configs": {},
		"train_test_split_config": {
			"test_size": DEFAULT_TEST_SIZE,
			"random_state": DEFAULT_RANDOM_STATE,
			"stratified": DEFAULT_STRATIFIED_SPLIT,
		},
		"train_test_split_source": None,
		"X_train": None,
		"X_test": None,
		"y_train": None,
		"y_test": None,
		"split_completed": False,
		"split_summary": None,
		"training_results": {},
		"trained_models": {},
		"training_configuration": {},
		"validation_configuration": None,
		"tuning_results": {},
		"tuned_models": {},
		"evaluation_results": {},
		"best_pipeline": None,
		"final_model_name": None,
		"mlflow_run_information": {},
		"prediction_schema": [],
		"prediction_result": None,
	}


@dataclass
class SessionRecord:
	state: dict[str, Any] = field(default_factory=new_session_state)
	lock: RLock = field(default_factory=RLock)


class SessionManager:
	"""Store isolated workflow state by an opaque browser session identifier."""

	def __init__(self) -> None:
		self._sessions: dict[str, SessionRecord] = {}
		self._lock = RLock()

	def create(self) -> tuple[str, SessionRecord]:
		session_id = uuid4().hex
		record = SessionRecord()
		with self._lock:
			self._sessions[session_id] = record
		return session_id, record

	def get(self, session_id: str) -> SessionRecord | None:
		with self._lock:
			return self._sessions.get(session_id)

	def reset(self, session_id: str) -> SessionRecord:
		with self._lock:
			record = self._sessions[session_id]
		with record.lock:
			record.state = new_session_state()
		return record

	def discard(self, session_id: str) -> None:
		with self._lock:
			self._sessions.pop(session_id, None)


session_manager = SessionManager()
