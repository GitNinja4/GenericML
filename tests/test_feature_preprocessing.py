import unittest

import numpy as np
import pandas as pd

from backend.ml.preprocessing.pipeline_builder import (
	PreprocessingConfig,
	build_preprocessing_pipeline,
	get_processed_feature_names,
	validate_preprocessing_config,
)


class FeaturePreprocessingTests(unittest.TestCase):
	def setUp(self) -> None:
		self.config = PreprocessingConfig(
			selected_features=["income", "region"],
			problem_type="regression",
			feature_configs={
				"income": {
					"missing_strategy": "Median",
					"constant_value": 0,
					"outlier_method": "None",
					"scaling_strategy": "MaxAbsScaler",
					"encoding_strategy": "None",
					"handle_unknown_categories": True,
				},
				"region": {
					"missing_strategy": "Most Frequent",
					"constant_value": "unknown",
					"outlier_method": "None",
					"scaling_strategy": "None",
					"encoding_strategy": "One-Hot Encoding",
					"handle_unknown_categories": True,
				},
			},
		)
		self.training = pd.DataFrame(
			{
				"income": [10.0, 20.0, np.nan, 40.0],
				"region": ["north", "south", "north", None],
			}
		)

	def test_pipeline_applies_distinct_feature_settings_and_handles_new_category(self) -> None:
		validate_preprocessing_config(self.config, ["income", "region"], None)
		pipeline = build_preprocessing_pipeline(self.config, ["income"], ["region"])
		transformed = pipeline.fit_transform(self.training, pd.Series([1, 2, 3, 4]))

		self.assertEqual(
			get_processed_feature_names(pipeline),
			["income", "region_north", "region_south"],
		)
		self.assertEqual(transformed.shape, (4, 3))
		self.assertTrue(np.isfinite(transformed).all())
		self.assertEqual(
			pipeline.transform(pd.DataFrame({"income": [50.0], "region": ["west"]})).shape,
			(1, 3),
		)

	def test_invalid_feature_setting_is_rejected(self) -> None:
		self.config.feature_configs["income"]["scaling_strategy"] = "UnknownScaler"
		with self.assertRaisesRegex(ValueError, "Unsupported scaling strategy"):
			validate_preprocessing_config(self.config, ["income", "region"], None)

	def test_unknown_category_can_be_rejected_when_configured(self) -> None:
		self.config.feature_configs["region"]["handle_unknown_categories"] = False
		pipeline = build_preprocessing_pipeline(self.config, ["income"], ["region"])
		pipeline.fit(self.training, pd.Series([1, 2, 3, 4]))

		with self.assertRaises(ValueError):
			pipeline.transform(pd.DataFrame({"income": [50.0], "region": ["west"]}))


if __name__ == "__main__":
	unittest.main()
