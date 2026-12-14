export type PageId =
  | "dataset"
  | "eda"
  | "train_test_split"
  | "preprocessing"
  | "models"
  | "training"
  | "tuning"
  | "evaluation"
  | "mlflow"
  | "prediction";

export type Row = Record<string, unknown>;

export interface DatasetSummary {
  rows: number;
  columns: number;
  numerical_columns: number;
  categorical_columns: number;
  boolean_columns: number;
  missing_values: number;
  duplicate_rows: number;
  shape: [number, number];
}

export interface Workflow {
  dataset_name: string | null;
  dataset_file_size: number | null;
  dataset_fingerprint: string | null;
  dataset_valid: boolean;
  dataset_summary: DatasetSummary | null;
  columns: string[];
  target_column: string | null;
  problem_type: "classification" | "regression" | null;
  detected_problem_type: "classification" | "regression" | null;
  problem_type_selection: "Automatic" | "Classification" | "Regression";
  dataset_warnings: string[];
  split_completed: boolean;
  split_summary: SplitSummary | null;
  train_test_split_config: SplitConfig;
  preprocessing_applied: boolean;
  preprocessing_config: PreprocessingConfig;
  selected_features: string[];
  selected_models: string[];
  model_configs: Record<string, Record<string, unknown>>;
  trained_models: string[];
  final_model_name: string | null;
  completed: Record<PageId, boolean>;
}

export interface DatasetPayload extends Workflow {
  preview: Row[];
  column_metadata: Row[];
  target_summary: Row | null;
  target_validation?: {
    missing_count: number;
    n_unique: number;
    warnings: string[];
  };
  problem_type_warning?: boolean;
}

export interface SplitConfig {
  test_size: number;
  random_state: number;
  stratified: boolean;
}

export interface SplitSummary {
  train_rows: number;
  test_rows: number;
  feature_count: number;
  test_size: number;
  stratified: boolean;
}

export interface PreprocessingConfig {
  numeric_missing_strategy: string;
  numeric_constant_value: number;
  categorical_missing_strategy: string;
  categorical_constant_value: string;
  outlier_enabled: boolean;
  outlier_method: string;
  outlier_action: string;
  lower_multiplier: number;
  upper_multiplier: number;
  encoding_strategy: string;
  scaling_strategy: string;
  feature_selection_enabled: boolean;
  feature_selection_method: string;
  feature_selection_k: number;
  selected_features: string[];
  feature_configs?: Record<string, FeaturePreprocessingConfig>;
}

export interface FeaturePreprocessingConfig {
  missing_strategy: string;
  constant_value: number | string;
  outlier_method: "None" | "IQR" | "Z-score";
  scaling_strategy: string;
  encoding_strategy: string;
  handle_unknown_categories: boolean;
}

export interface PreprocessingPreview {
  input_feature_names: string[];
  output_feature_names: string[];
  input_feature_count: number;
  output_feature_count: number;
  input_preview: Row[];
  transformed_preview: Row[];
  fit_rows: number;
  preview_rows: number;
  fit_scope: string;
}

export interface ModelParameter {
  name: string;
  label: string;
  control: "float" | "int" | "optional_int" | "select" | "bool";
  minimum: number | null;
  maximum: number | null;
  step: number | null;
  options: unknown[];
  format: string | null;
}

export interface ModelMetadata {
  name: string;
  problem_type: string;
  family: string;
  description: string;
  default_parameters: Record<string, unknown>;
  parameter_schema: ModelParameter[];
}

export interface EdaPayload {
  summary: DatasetSummary;
  quality: Row[];
  missing: Row[];
  numerical: Row[];
  categorical_summaries: Record<string, Row[]>;
  outliers: Row[];
  high_correlations: Row[];
  high_cardinality: Row[];
  skewness: Row[];
  correlation: { columns: string[]; values: (number | null)[][] };
  target: Row | null;
  insights: string[];
  numeric_columns: string[];
  categorical_columns: string[];
}

export interface TrainingResult {
  status: "trained" | "failed";
  training_time_seconds: number;
  training_metrics?: Record<string, number>;
  cv_metrics?: Record<string, { mean: number; std: number; fold_scores: number[] }> | null;
  validation_metrics_available?: boolean;
  cv_folds?: number | null;
  diagnostic?: { status: string; message: string };
  parameters?: Record<string, unknown>;
  error?: string;
  sampling_method?: string;
  warnings?: string[];
}

export interface TuningResult {
  model_name: string;
  best_params: Record<string, unknown>;
  best_score: number;
  candidate_count: number;
  tuning_time_seconds: number;
  method: string;
  cv_folds: number;
  scoring: string;
}

export interface PredictionField {
  name: string;
  dtype: string;
  kind: "numeric" | "boolean" | "categorical";
  categories: string[];
  default: string | number | boolean;
}

export interface PredictionResult {
  prediction: string | number | boolean;
  probabilities?: Record<string, number>;
}
