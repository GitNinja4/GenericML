"""Categorical encoder factories."""

from __future__ import annotations

from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder


def create_encoder(strategy: str, handle_unknown: bool = True) -> OneHotEncoder | OrdinalEncoder | None:
	"""Create a safe categorical encoder for the selected strategy."""
	if strategy == "None":
		return None
	if strategy == "One-Hot Encoding":
		try:
			return OneHotEncoder(handle_unknown="ignore" if handle_unknown else "error", sparse_output=False)
		except TypeError:  # pragma: no cover - compatibility with older sklearn
			return OneHotEncoder(handle_unknown="ignore" if handle_unknown else "error", sparse=False)
	if strategy == "Ordinal Encoding":
		if handle_unknown:
			return OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
		return OrdinalEncoder(handle_unknown="error")
	raise ValueError(f"Unsupported categorical encoding strategy: {strategy}")
