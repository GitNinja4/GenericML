import { useEffect, useMemo, useState } from "react";

import { jsonBody } from "../../lib/api";
import type { PageProps } from "../../shared/page-types";
import type {
  DatasetPayload,
  FeaturePreprocessingConfig,
  PreprocessingConfig,
  PreprocessingPreview,
  Row,
} from "../../shared/types";

type WorkspaceTab = "features" | "bulk" | "pipeline" | "preview";
type FeatureType = "numeric" | "categorical" | "datetime" | "boolean" | "identifier";
type FeatureMetadata = {
  dtype: string;
  unique: number;
  missing: number;
  missingPercent: number;
};

const tabs: Array<{ id: WorkspaceTab; icon: string; label: string }> = [
  { id: "features", icon: "▦", label: "Feature Configuration" },
  { id: "bulk", icon: "☷", label: "Bulk Actions" },
  { id: "pipeline", icon: "⌘", label: "Pipeline Preview" },
  { id: "preview", icon: "▤", label: "Data Preview" },
];

function isNumericDtype(dtype: string): boolean {
  return /^(u?int|float|double|decimal)/i.test(dtype);
}

function isDateLike(value: unknown): boolean {
  if (typeof value !== "string" || !/[-/T:]/.test(value)) return false;
  return Number.isFinite(Date.parse(value));
}

function baseFeatureType(
  column: string,
  metadata: FeatureMetadata | undefined,
  previewRows: Row[],
): FeatureType {
  const dtype = metadata?.dtype.toLowerCase() ?? "";
  if (dtype.includes("datetime") || dtype.startsWith("date")) return "datetime";
  if (dtype === "bool" || dtype === "boolean") return "boolean";
  if (isNumericDtype(dtype)) return "numeric";
  if (previewRows.length) {
    const values = previewRows.map((row) => row[column]).filter((value) => value !== null && value !== undefined);
    if (values.length > 0 && values.filter(isDateLike).length / values.length >= 0.8) return "datetime";
  }
  return "categorical";
}

function featureType(
  column: string,
  metadata: FeatureMetadata | undefined,
  previewRows: Row[],
  rowCount: number,
): FeatureType {
  if (/(^|[_\s-])(id|key|uuid|identifier)$/i.test(column)) return "identifier";
  if (metadata && rowCount >= 20 && metadata.unique / rowCount >= 0.98) return "identifier";
  return baseFeatureType(column, metadata, previewRows);
}

function readMetadata(rows: Row[]): Map<string, FeatureMetadata> {
  return new Map(rows.map((row) => [
    String(row.Column ?? ""),
    {
      dtype: String(row["Data Type"] ?? ""),
      unique: Number(row["Unique Count"] ?? 0),
      missing: Number(row["Missing Count"] ?? 0),
      missingPercent: Number(row["Missing %"] ?? 0),
    },
  ]));
}

function defaultFeatureSettings(
  column: string,
  metadata: FeatureMetadata | undefined,
  previewRows: Row[],
  workflow: PageProps["workflow"],
  current: PreprocessingConfig,
): FeaturePreprocessingConfig {
  const type = baseFeatureType(column, metadata, previewRows);
  const categorical = type === "categorical" || type === "datetime" || type === "boolean";
  const hasMissing = (metadata?.missing ?? 0) > 0;
  const legacy = workflow.preprocessing_applied;
  return {
    missing_strategy: legacy
      ? (categorical ? current.categorical_missing_strategy : current.numeric_missing_strategy)
      : hasMissing ? (categorical ? "Most Frequent" : "Median") : "None",
    constant_value: categorical ? current.categorical_constant_value : current.numeric_constant_value,
    outlier_method: legacy && current.outlier_enabled ? "IQR" : "None",
    scaling_strategy: categorical ? "None" : current.scaling_strategy,
    encoding_strategy: categorical
      ? (legacy ? current.encoding_strategy : "One-Hot Encoding")
      : "None",
    handle_unknown_categories: true,
  };
}

function initialConfig(workflow: PageProps["workflow"]): PreprocessingConfig {
  const saved = workflow.preprocessing_config ?? ({} as PreprocessingConfig);
  const defaults: PreprocessingConfig = {
    numeric_missing_strategy: saved.numeric_missing_strategy ?? "None",
    numeric_constant_value: saved.numeric_constant_value ?? 0,
    categorical_missing_strategy: saved.categorical_missing_strategy ?? "None",
    categorical_constant_value: saved.categorical_constant_value ?? "Missing",
    outlier_enabled: saved.outlier_enabled ?? false,
    outlier_method: saved.outlier_method ?? "IQR",
    outlier_action: saved.outlier_action ?? "Clip",
    lower_multiplier: saved.lower_multiplier ?? 1.5,
    upper_multiplier: saved.upper_multiplier ?? 1.5,
    encoding_strategy: saved.encoding_strategy ?? "One-Hot Encoding",
    scaling_strategy: saved.scaling_strategy ?? "None",
    feature_selection_enabled: saved.feature_selection_enabled ?? false,
    feature_selection_method: saved.feature_selection_method ?? "SelectKBest",
    feature_selection_k: saved.feature_selection_k ?? Math.max(1, Math.min(10, workflow.columns.length - 1)),
    selected_features: saved.selected_features ?? workflow.columns.filter((column) => column !== workflow.target_column),
    feature_configs: saved.feature_configs ?? {},
  };
  return defaults;
}

function normalizeConfig(config: PreprocessingConfig): PreprocessingConfig {
  return {
    numeric_missing_strategy: config.numeric_missing_strategy,
    numeric_constant_value: config.numeric_constant_value,
    categorical_missing_strategy: config.categorical_missing_strategy,
    categorical_constant_value: config.categorical_constant_value,
    outlier_enabled: config.outlier_enabled,
    outlier_method: config.outlier_method,
    outlier_action: config.outlier_action,
    lower_multiplier: config.lower_multiplier,
    upper_multiplier: config.upper_multiplier,
    encoding_strategy: config.encoding_strategy,
    scaling_strategy: config.scaling_strategy,
    feature_selection_enabled: config.feature_selection_enabled,
    feature_selection_method: config.feature_selection_method,
    feature_selection_k: config.feature_selection_k,
    selected_features: [...config.selected_features],
    feature_configs: config.feature_configs ?? {},
  };
}

function formatNumber(value: number): string {
  return value.toLocaleString(undefined, { maximumFractionDigits: 2 });
}

function formatCell(value: unknown): string {
  if (value === null || value === undefined || value === "") return "—";
  if (typeof value === "number") return formatNumber(value);
  if (typeof value === "object") return JSON.stringify(value);
  return String(value);
}

function featureTypeLabel(type: FeatureType): string {
  return ({
    numeric: "Num",
    categorical: "Cat",
    datetime: "Date",
    boolean: "Bool",
    identifier: "ID",
  })[type];
}

function PreviewTable({ rows, emptyText }: { rows: Row[]; emptyText: string }) {
  if (!rows.length) return <div className="prep-empty">{emptyText}</div>;
  const columns = Object.keys(rows[0]);
  return (
    <div className="prep-table-scroll">
      <table className="prep-data-table">
        <thead><tr>{columns.map((column) => <th key={column}>{column}</th>)}</tr></thead>
        <tbody>
          {rows.map((row, index) => (
            <tr key={index}>{columns.map((column) => <td key={column}>{formatCell(row[column])}</td>)}</tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function PreprocessingPage({ workflow, request, action, navigate, busy }: PageProps) {
  const [config, setConfig] = useState<PreprocessingConfig>(() => initialConfig(workflow));
  const [dataset, setDataset] = useState<DatasetPayload | null>(null);
  const [loadError, setLoadError] = useState("");
  const [activeTab, setActiveTab] = useState<WorkspaceTab>("features");
  const [activeFeature, setActiveFeature] = useState("");
  const [search, setSearch] = useState("");
  const [bulkKind, setBulkKind] = useState<"numeric" | "categorical">("numeric");
  const [bulkSelected, setBulkSelected] = useState<string[]>([]);
  const [bulkMissing, setBulkMissing] = useState("Median");
  const [bulkScaling, setBulkScaling] = useState("StandardScaler");
  const [bulkEncoding, setBulkEncoding] = useState("One-Hot Encoding");
  const [bulkOutlier, setBulkOutlier] = useState<"None" | "IQR" | "Z-score">("None");
  const [bulkConstant, setBulkConstant] = useState("Missing");
  const [previewMode, setPreviewMode] = useState<"original" | "transformed">("original");
  const [preview, setPreview] = useState<PreprocessingPreview | null>(null);
  const [previewBusy, setPreviewBusy] = useState(false);
  const [previewError, setPreviewError] = useState("");
  const [notice, setNotice] = useState("");

  useEffect(() => {
    let active = true;
    request<DatasetPayload>("/dataset?rows=10")
      .then((result) => {
        if (active) {
          setDataset(result);
          setLoadError("");
        }
      })
      .catch((reason: unknown) => {
        if (active) setLoadError(reason instanceof Error ? reason.message : "Could not load feature metadata.");
      });
    return () => { active = false; };
  }, [request, workflow.dataset_fingerprint, workflow.target_column]);

  useEffect(() => {
    setConfig(initialConfig(workflow));
    setPreview(null);
    setActiveFeature("");
    setActiveTab("features");
  }, [workflow.dataset_fingerprint, workflow.target_column]);

  const featureColumns = useMemo(
    () => workflow.columns.filter((column) => column !== workflow.target_column),
    [workflow.columns, workflow.target_column],
  );
  const metadata = useMemo(() => readMetadata(dataset?.column_metadata ?? []), [dataset]);
  const sampleRows = dataset?.preview ?? [];
  const rowCount = workflow.dataset_summary?.rows ?? 0;
  const selected = useMemo(() => new Set(config.selected_features), [config.selected_features]);
  const featureTypes = useMemo(() => new Map(featureColumns.map((column) => [
    column,
    featureType(column, metadata.get(column), sampleRows, rowCount),
  ])), [featureColumns, metadata, sampleRows, rowCount]);

  useEffect(() => {
    if (!dataset || !featureColumns.length) return;
    setConfig((current) => {
      const featureConfigs = { ...(current.feature_configs ?? {}) };
      for (const column of featureColumns) {
        if (!featureConfigs[column]) {
          featureConfigs[column] = defaultFeatureSettings(column, metadata.get(column), sampleRows, workflow, current);
        }
      }
      return { ...current, feature_configs: featureConfigs };
    });
  }, [dataset, featureColumns, metadata, sampleRows, workflow]);

  useEffect(() => {
    if (!dataset) return;
    if (!activeFeature || !featureColumns.includes(activeFeature)) {
      const firstCategorical = featureColumns.find((column) =>
        ["categorical", "boolean"].includes(featureTypes.get(column) ?? ""),
      );
      setActiveFeature(firstCategorical ?? featureColumns[0] ?? "");
    }
  }, [activeFeature, dataset, featureColumns, featureTypes]);

  const filteredFeatures = useMemo(() => {
    const query = search.trim().toLowerCase();
    return featureColumns.filter((column) => !query || column.toLowerCase().includes(query));
  }, [featureColumns, search]);
  const includedCount = config.selected_features.length;
  const excludedCount = featureColumns.length - includedCount;
  const counts = useMemo(() => {
    let numeric = 0;
    let categorical = 0;
    let datetime = 0;
    for (const column of featureColumns) {
      const type = featureTypes.get(column);
      if (type === "numeric") numeric += 1;
      else if (type === "datetime") datetime += 1;
      else if (type !== "identifier") categorical += 1;
    }
    return { numeric, categorical, datetime };
  }, [featureColumns, featureTypes]);
  const activeType = activeFeature ? featureTypes.get(activeFeature) ?? "categorical" : "categorical";
  const activeConfig = activeFeature
    ? config.feature_configs?.[activeFeature] ?? defaultFeatureSettings(activeFeature, metadata.get(activeFeature), sampleRows, workflow, config)
    : null;
  const normalizedSaved = normalizeConfig(initialConfig(workflow));
  const configMatches = workflow.preprocessing_applied
    && JSON.stringify(normalizeConfig(config)) === JSON.stringify(normalizedSaved);
  const isDirty = !configMatches;

  function updateConfigValue<K extends keyof PreprocessingConfig>(key: K, value: PreprocessingConfig[K]) {
    setConfig((current) => ({ ...current, [key]: value }));
    setPreview(null);
  }

  function updateFeature(feature: string, patch: Partial<FeaturePreprocessingConfig>) {
    setConfig((current) => {
      const base = current.feature_configs?.[feature]
        ?? defaultFeatureSettings(feature, metadata.get(feature), sampleRows, workflow, current);
      return {
        ...current,
        feature_configs: {
          ...(current.feature_configs ?? {}),
          [feature]: { ...base, ...patch },
        },
      };
    });
    setPreview(null);
  }

  function toggleFeature(feature: string, include: boolean) {
    const next = new Set(config.selected_features);
    if (include) next.add(feature);
    else next.delete(feature);
    setConfig((current) => ({
      ...current,
      selected_features: featureColumns.filter((column) => next.has(column)),
      feature_selection_k: Math.min(current.feature_selection_k, Math.max(1, next.size)),
    }));
    setPreview(null);
    setActiveFeature(feature);
  }

  function resetFeature(feature: string) {
    setConfig((current) => ({
      ...current,
      feature_configs: {
        ...(current.feature_configs ?? {}),
        [feature]: defaultFeatureSettings(feature, metadata.get(feature), sampleRows, workflow, current),
      },
    }));
    setPreview(null);
    setNotice(`${feature} settings reset to their detected defaults.`);
  }

  async function apply() {
    const result = await action<{ selected_features: string[] }>(
      "/preprocessing",
      normalizeConfig(config),
      "Preprocessing configuration applied to the training pipeline.",
    );
    if (result) {
      setConfig((current) => ({ ...current, selected_features: result.selected_features }));
      setPreview(null);
      setNotice("Settings saved. The model pipeline will fit transformations on training rows only.");
    }
  }

  async function generatePreview() {
    setPreviewBusy(true);
    setPreviewError("");
    setPreview(null);
    try {
      const result = await request<PreprocessingPreview>("/preprocessing/preview", jsonBody(normalizeConfig(config)));
      setPreview(result);
      setPreviewMode("transformed");
    } catch (reason) {
      setPreviewError(reason instanceof Error ? reason.message : "Could not generate the transformed preview.");
    } finally {
      setPreviewBusy(false);
    }
  }

  function applyBulk() {
    if (!bulkSelected.length) return;
    setConfig((current) => {
      const featureConfigs = { ...(current.feature_configs ?? {}) };
      for (const column of bulkSelected) {
        const base = featureConfigs[column]
          ?? defaultFeatureSettings(column, metadata.get(column), sampleRows, workflow, current);
        featureConfigs[column] = bulkKind === "numeric"
          ? {
            ...base,
            missing_strategy: bulkMissing,
            constant_value: Number.isFinite(Number(bulkConstant)) ? Number(bulkConstant) : 0,
            scaling_strategy: bulkScaling,
            outlier_method: bulkOutlier,
          }
          : {
            ...base,
            missing_strategy: bulkMissing,
            constant_value: bulkConstant,
            encoding_strategy: bulkEncoding,
          };
      }
      return { ...current, feature_configs: featureConfigs };
    });
    setPreview(null);
    setNotice(`Bulk settings applied to ${bulkSelected.length} selected ${bulkKind === "numeric" ? "numerical" : "categorical"} features. Apply preprocessing to save them to the workflow.`);
  }

  const compatibleBulkFeatures = featureColumns.filter((column) =>
    selected.has(column)
    && (bulkKind === "numeric"
      ? featureTypes.get(column) === "numeric"
      : ["categorical", "datetime", "boolean"].includes(featureTypes.get(column) ?? "")),
  );

  const pipelineSteps = [
    {
      icon: "▦",
      title: "Feature Selection / Inclusion",
      detail: `${includedCount} of ${featureColumns.length} input features included`,
      enabled: includedCount > 0,
    },
    {
      icon: "◉",
      title: "Missing Values",
      detail: `${new Set(Object.values(config.feature_configs ?? {}).map((item) => item.missing_strategy)).size} configured strategies`,
      enabled: Object.values(config.feature_configs ?? {}).some((item) => item.missing_strategy !== "None"),
    },
    {
      icon: "⌁",
      title: "Outlier Handling",
      detail: `${Object.values(config.feature_configs ?? {}).filter((item) => item.outlier_method !== "None").length} features configured`,
      enabled: Object.values(config.feature_configs ?? {}).some((item) => item.outlier_method !== "None"),
    },
    {
      icon: "⌘",
      title: "Encoding",
      detail: `${Object.values(config.feature_configs ?? {}).filter((item) => item.encoding_strategy !== "None").length} features configured`,
      enabled: Object.values(config.feature_configs ?? {}).some((item) => item.encoding_strategy !== "None"),
    },
    {
      icon: "▥",
      title: "Scaling",
      detail: `${Object.values(config.feature_configs ?? {}).filter((item) => item.scaling_strategy !== "None").length} features configured`,
      enabled: Object.values(config.feature_configs ?? {}).some((item) => item.scaling_strategy !== "None"),
    },
    {
      icon: "✦",
      title: "Optional Feature Selection",
      detail: config.feature_selection_enabled
        ? `SelectKBest · ${config.feature_selection_k} output features`
        : "Not enabled",
      enabled: config.feature_selection_enabled,
    },
  ];

  return (
    <div className="page-stack preprocessing-page">
      <section className="prep-intro">
        <div className="prep-title-icon" aria-hidden="true">⚙</div>
        <div className="prep-title-copy">
          <span className="prep-eyebrow">04 · WORKFLOW CONFIGURATION</span>
          <h1>Preprocessing Configuration</h1>
          <p>Configure feature-wise transformations, handle missing values, outliers, encoding and scaling.</p>
        </div>
        <div className="prep-dataset-banner">
          <span className="prep-dataset-icon" aria-hidden="true">▱</span>
          <div>
            <strong title={workflow.dataset_name ?? ""}>Dataset: {workflow.dataset_name ?? "No dataset loaded"}</strong>
            <small>Target: {workflow.target_column ?? "Not selected"} <span>·</span> Problem: {workflow.problem_type ?? "Not selected"}</small>
          </div>
        </div>
      </section>

      <section className="prep-summary-grid" aria-label="Feature summary">
        {[
          { label: "Total Features", value: featureColumns.length, icon: "▦", tone: "blue" },
          { label: "Numerical", value: counts.numeric, icon: "▥", tone: "cyan" },
          { label: "Categorical", value: counts.categorical, icon: "◆", tone: "purple" },
          { label: "Datetime", value: counts.datetime, icon: "▣", tone: "pink" },
          { label: "Excluded", value: excludedCount, icon: "⊖", tone: "blue" },
          { label: "Input Features", value: includedCount, icon: "⌘", tone: "green" },
        ].map((item) => (
          <div className={`prep-summary-card tone-${item.tone}`} key={item.label}>
            <span className="prep-summary-icon" aria-hidden="true">{item.icon}</span>
            <span className="prep-summary-copy"><small>{item.label}</small><strong>{item.value.toLocaleString()}</strong></span>
          </div>
        ))}
      </section>

      <nav className="prep-tabs" aria-label="Preprocessing workspace">
        {tabs.map((tab) => (
          <button
            type="button"
            className={`prep-tab ${activeTab === tab.id ? "is-active" : ""}`}
            aria-current={activeTab === tab.id ? "page" : undefined}
            key={tab.id}
            onClick={() => setActiveTab(tab.id)}
          >
            <span aria-hidden="true">{tab.icon}</span>{tab.label}
          </button>
        ))}
      </nav>

      {loadError && <div className="prep-message prep-message-error" role="alert">{loadError}</div>}
      {notice && <div className="prep-message prep-message-info" role="status">{notice}<button onClick={() => setNotice("")} aria-label="Dismiss message">×</button></div>}
      {!workflow.split_completed && <div className="prep-message prep-message-warning">Create a train/test split before applying preprocessing.</div>}

      {activeTab === "features" && (
        <>
        <section className="prep-feature-layout">
          <div className="prep-table-card">
            <header className="prep-section-heading">
              <div><h2>Feature-wise Configuration</h2><p>Review each feature and configure its transformations.</p></div>
              <label className="prep-search"><span aria-hidden="true">⌕</span><input value={search} onChange={(event) => setSearch(event.target.value)} placeholder="Search feature…" aria-label="Search features" /></label>
            </header>
            <div className="prep-feature-scroll" role="region" aria-label="Feature preprocessing table" tabIndex={0}>
              <table className="prep-feature-table">
                <thead>
                  <tr>
                    <th aria-label="Include"></th><th>#</th><th>Feature</th><th>Type</th><th>Unique</th>
                    <th>Missing</th><th>Missing %</th><th>Imputation</th><th>Outlier</th><th>Encoding</th>
                    <th>Scaling</th><th>Status</th><th>Action</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredFeatures.map((column) => {
                    const info = metadata.get(column);
                    const type = featureTypes.get(column) ?? "categorical";
                    const setting = config.feature_configs?.[column]
                      ?? defaultFeatureSettings(column, info, sampleRows, workflow, config);
                    const included = selected.has(column);
                    return (
                      <tr className={`${activeFeature === column ? "is-selected" : ""} ${!included ? "is-excluded" : ""}`} key={column}>
                        <td><input type="checkbox" checked={included} onChange={(event) => toggleFeature(column, event.target.checked)} aria-label={`${included ? "Include" : "Exclude"} ${column}`} /></td>
                        <td className="prep-row-number">{featureColumns.indexOf(column) + 1}</td>
                        <td className="prep-feature-name" title={column}>{column}</td>
                        <td><span className={`prep-type-badge type-${type}`}>{featureTypeLabel(type)}</span></td>
                        <td>{formatNumber(info?.unique ?? 0)}</td>
                        <td>{formatNumber(info?.missing ?? 0)}</td>
                        <td>{formatNumber(info?.missingPercent ?? 0)}%</td>
                        <td>{setting.missing_strategy === "None" ? "—" : setting.missing_strategy}</td>
                        <td>{setting.outlier_method}</td>
                        <td>{setting.encoding_strategy === "None" ? "—" : setting.encoding_strategy.replace(" Encoding", "")}</td>
                        <td>{setting.scaling_strategy === "None" ? "—" : setting.scaling_strategy.replace("Scaler", "")}</td>
                        <td><span className={`prep-status ${included ? "status-ready" : "status-excluded"}`}><i />{included ? "Ready" : "Excluded"}</span></td>
                        <td><button className="prep-edit-button" type="button" onClick={() => setActiveFeature(column)} aria-label={`Configure ${column}`}>✎</button></td>
                      </tr>
                    );
                  })}
                  {!filteredFeatures.length && <tr><td className="prep-no-results" colSpan={13}>No features match your search.</td></tr>}
                </tbody>
              </table>
            </div>
            <footer className="prep-table-foot"><span>{filteredFeatures.length} features</span><span>{includedCount} included <i /> {excludedCount} excluded</span></footer>
          </div>

          <aside className="prep-config-card" aria-label="Feature configuration">
            <header className="prep-config-heading">
              <div className="prep-config-symbol">◉</div>
              <div><h2>Feature Configuration</h2><p>Set transformations for the selected feature.</p></div>
              <span className="prep-config-pill">{activeFeature ? featureTypeLabel(activeType) : "—"}</span>
            </header>
            {activeFeature && activeConfig ? (
              <>
                <div className="prep-feature-meta">
                  <strong title={activeFeature}>{activeFeature}</strong>
                  <span><b>Type:</b> {activeType === "identifier" ? "Identifier-like" : activeType} <i /> <b>Unique:</b> {formatNumber(metadata.get(activeFeature)?.unique ?? 0)} <i /> <b>Missing:</b> {formatNumber(metadata.get(activeFeature)?.missing ?? 0)} ({formatNumber(metadata.get(activeFeature)?.missingPercent ?? 0)}%)</span>
                </div>
                <label className="prep-include-toggle">
                  <input type="checkbox" checked={selected.has(activeFeature)} onChange={(event) => toggleFeature(activeFeature, event.target.checked)} />
                  <span>Include this feature in model input</span>
                </label>
                {activeType === "identifier" ? (
                  <div className="prep-identifier-note">This feature looks identifier-like. Keep it only if its values carry useful predictive information; otherwise exclude it from the model input.</div>
                ) : (
                  <div className="prep-config-fields">
                    <label className="prep-field">
                      <span>1 <b>Missing-value handling</b></span>
                      <select value={activeConfig.missing_strategy} onChange={(event) => updateFeature(activeFeature, { missing_strategy: event.target.value })}>
                        {(activeType === "numeric"
                          ? ["None", "Mean", "Median", "Most Frequent", "Constant"]
                          : ["None", "Most Frequent", "Constant"]
                        ).map((value) => <option key={value}>{value}</option>)}
                      </select>
                    </label>
                    {activeConfig.missing_strategy === "Constant" && (
                      <label className="prep-field">
                        <span>Constant fill value</span>
                        <input
                          type={activeType === "numeric" ? "number" : "text"}
                          value={activeConfig.constant_value}
                          onChange={(event) => updateFeature(activeFeature, {
                            constant_value: activeType === "numeric" ? Number(event.target.value) : event.target.value,
                          })}
                        />
                      </label>
                    )}
                    {activeType === "numeric" && (
                      <>
                        <label className="prep-field">
                          <span>2 <b>Outlier handling</b></span>
                          <select value={activeConfig.outlier_method} onChange={(event) => updateFeature(activeFeature, { outlier_method: event.target.value as FeaturePreprocessingConfig["outlier_method"] })}>
                            {["None", "IQR", "Z-score"].map((value) => <option key={value}>{value}</option>)}
                          </select>
                        </label>
                        <label className="prep-field">
                          <span>3 <b>Scaling</b></span>
                          <select value={activeConfig.scaling_strategy} onChange={(event) => updateFeature(activeFeature, { scaling_strategy: event.target.value })}>
                            {["None", "StandardScaler", "MinMaxScaler", "RobustScaler", "MaxAbsScaler"].map((value) => <option key={value}>{value}</option>)}
                          </select>
                        </label>
                      </>
                    )}
                    {["categorical", "boolean", "datetime"].includes(activeType) && (
                      <>
                        <label className="prep-field">
                          <span>2 <b>Encoding</b></span>
                          <select value={activeConfig.encoding_strategy} onChange={(event) => updateFeature(activeFeature, { encoding_strategy: event.target.value })}>
                            {["None", "One-Hot Encoding", "Ordinal Encoding"].map((value) => <option key={value}>{value}</option>)}
                          </select>
                        </label>
                        {activeConfig.encoding_strategy !== "None" && (
                          <label className="prep-check">
                            <input type="checkbox" checked={activeConfig.handle_unknown_categories} onChange={(event) => updateFeature(activeFeature, { handle_unknown_categories: event.target.checked })} />
                            <span>Handle categories not seen during training</span>
                          </label>
                        )}
                      </>
                    )}
                  </div>
                )}
                <div className="prep-current-config">
                  <strong><i /> Current configuration</strong>
                  <span>Imputation: {activeConfig.missing_strategy}</span>
                  {activeType === "numeric" && <span>Outlier: {activeConfig.outlier_method} <i /> Scaling: {activeConfig.scaling_strategy}</span>}
                  {["categorical", "boolean", "datetime"].includes(activeType) && <span>Encoding: {activeConfig.encoding_strategy}</span>}
                  <small>{isDirty ? "Draft changes are not saved to the workflow yet." : "Saved to the current workflow."}</small>
                </div>
                <footer className="prep-config-actions">
                  <button type="button" className="prep-button prep-button-quiet" onClick={() => resetFeature(activeFeature)}>Reset feature</button>
                  <button type="button" className="prep-button prep-button-primary" onClick={() => void apply()} disabled={busy || !workflow.split_completed || !includedCount}>Apply settings</button>
                </footer>
              </>
            ) : <div className="prep-empty">Choose a feature to configure it.</div>}
          </aside>
        </section>
        
        <section className="prep-bottom-overview">
          <div className="prep-bottom-pipeline">
            <header><h2>Preprocessing Pipeline (Execution Order)</h2><span>{configMatches ? "Applied" : "Draft configuration"}</span></header>
            <ol>
              {pipelineSteps.map((step, index) => (
                <li className={step.enabled ? "step-enabled" : "step-disabled"} key={step.title}>
                  <span>{step.icon}</span><strong>{step.title}</strong>
                  {index < pipelineSteps.length - 1 && <i aria-hidden="true">→</i>}
                </li>
              ))}
            </ol>
          </div>
          <div className="prep-bottom-output">
            <h2>Output Summary</h2>
            <div><span>Input features</span><strong>{includedCount}</strong><i>→</i><span>Output features</span><strong>{preview?.output_feature_count ?? "—"}</strong></div>
            <small>{preview ? "Calculated from the transformed training-fitted preview." : "Generate a data preview to calculate output features."}</small>
          </div>
        </section>
        </>
      )}

      {activeTab === "bulk" && (
        <section className="prep-bulk-layout">
          <div className="prep-table-card">
            <header className="prep-section-heading">
              <div><h2>Bulk Actions</h2><p>Apply compatible settings to multiple included features at once.</p></div>
              <select aria-label="Feature type for bulk actions" value={bulkKind} onChange={(event) => { setBulkKind(event.target.value as "numeric" | "categorical"); setBulkSelected([]); }}>
                <option value="numeric">Numerical features</option><option value="categorical">Categorical features</option>
              </select>
            </header>
            <div className="prep-bulk-list">
              <div className="prep-bulk-list-head"><span>{compatibleBulkFeatures.length} compatible included features</span><button type="button" onClick={() => setBulkSelected(bulkSelected.length === compatibleBulkFeatures.length ? [] : compatibleBulkFeatures)}>Select {bulkSelected.length === compatibleBulkFeatures.length ? "none" : "all"}</button></div>
              {compatibleBulkFeatures.map((column) => (
                <label className="prep-bulk-row" key={column}>
                  <input type="checkbox" checked={bulkSelected.includes(column)} onChange={(event) => setBulkSelected((current) => event.target.checked ? [...current, column] : current.filter((value) => value !== column))} />
                  <span className={`prep-type-badge type-${featureTypes.get(column)}`}>{featureTypeLabel(featureTypes.get(column) ?? "categorical")}</span>
                  <strong>{column}</strong><small>{formatNumber(metadata.get(column)?.missingPercent ?? 0)}% missing</small>
                </label>
              ))}
              {!compatibleBulkFeatures.length && <div className="prep-empty">No included features match this type. Include features in Feature Configuration first.</div>}
            </div>
          </div>
          <aside className="prep-config-card prep-bulk-settings">
            <header className="prep-config-heading"><div className="prep-config-symbol">☷</div><div><h2>Shared settings</h2><p>Only compatible options are shown.</p></div></header>
            <label className="prep-field"><span>Missing-value handling</span>
              <select value={bulkMissing} onChange={(event) => setBulkMissing(event.target.value)}>
                {(bulkKind === "numeric" ? ["None", "Mean", "Median", "Most Frequent", "Constant"] : ["None", "Most Frequent", "Constant"]).map((value) => <option key={value}>{value}</option>)}
              </select>
            </label>
            {bulkMissing === "Constant" && <label className="prep-field"><span>Constant fill value</span><input value={bulkConstant} onChange={(event) => setBulkConstant(event.target.value)} /></label>}
            {bulkKind === "numeric" ? (
              <>
                <label className="prep-field"><span>Outlier handling</span><select value={bulkOutlier} onChange={(event) => setBulkOutlier(event.target.value as typeof bulkOutlier)}>{["None", "IQR", "Z-score"].map((value) => <option key={value}>{value}</option>)}</select></label>
                <label className="prep-field"><span>Scaling</span><select value={bulkScaling} onChange={(event) => setBulkScaling(event.target.value)}>{["None", "StandardScaler", "MinMaxScaler", "RobustScaler", "MaxAbsScaler"].map((value) => <option key={value}>{value}</option>)}</select></label>
              </>
            ) : (
              <label className="prep-field"><span>Encoding</span><select value={bulkEncoding} onChange={(event) => setBulkEncoding(event.target.value)}>{["None", "One-Hot Encoding", "Ordinal Encoding"].map((value) => <option key={value}>{value}</option>)}</select></label>
            )}
            <button type="button" className="prep-button prep-button-primary prep-full-button" onClick={applyBulk} disabled={!bulkSelected.length}>Apply to {bulkSelected.length} selected</button>
            <p className="prep-help">Bulk changes update only the selected compatible features. Review the table, then apply preprocessing to save the pipeline.</p>
          </aside>
        </section>
      )}

      {activeTab === "pipeline" && (
        <section className="prep-pipeline-view">
          <div className="prep-table-card">
            <header className="prep-section-heading"><div><h2>Preprocessing Pipeline</h2><p>Execution order for the current feature configuration.</p></div><span className={`prep-state-pill ${configMatches ? "is-saved" : "is-draft"}`}>{configMatches ? "Applied" : "Draft · not applied"}</span></header>
            <ol className="prep-pipeline-flow">
              {pipelineSteps.map((step, index) => (
                <li className={step.enabled ? "step-enabled" : "step-disabled"} key={step.title}>
                  <span className="prep-pipeline-number">{step.icon}</span>
                  <div><strong>{step.title}</strong><small>{step.detail}</small><em>{configMatches ? "Applied to workflow" : step.enabled ? "Configured · not yet applied" : "Disabled"}</em></div>
                  {index < pipelineSteps.length - 1 && <span className="prep-flow-arrow" aria-hidden="true">→</span>}
                </li>
              ))}
            </ol>
          </div>
          <section className="prep-feature-selection">
            <div><h2>Optional Feature Selection</h2><p>Run SelectKBest after preprocessing to keep the highest-scoring transformed features.</p></div>
            <label className="prep-check">
              <input type="checkbox" checked={config.feature_selection_enabled} onChange={(event) => updateConfigValue("feature_selection_enabled", event.target.checked)} />
              <span>Enable SelectKBest</span>
            </label>
            <label className="prep-field"><span>Number of output features</span>
              <input
                type="number"
                min={1}
                max={Math.max(1, includedCount)}
                value={Math.min(config.feature_selection_k, Math.max(1, includedCount))}
                disabled={!config.feature_selection_enabled || !includedCount}
                onChange={(event) => updateConfigValue("feature_selection_k", Number(event.target.value))}
              />
            </label>
          </section>
          <div className="prep-output-grid">
            <section className="prep-output-card">
              <h2>Output Summary</h2>
              <div className="prep-output-counts">
                <div><small>Input features</small><strong>{includedCount}</strong></div>
                <span>→</span>
                <div><small>Transformed features</small><strong>{preview ? preview.output_feature_count : "Preview needed"}</strong></div>
              </div>
              <p>{excludedCount} features excluded from model input. Output count is calculated from a training-fitted preview.</p>
              {preview && <div className="prep-feature-chips">{preview.output_feature_names.map((name) => <span key={name}>{name}</span>)}</div>}
              <button type="button" className="prep-button prep-button-secondary" onClick={() => { setActiveTab("preview"); void generatePreview(); }} disabled={previewBusy || !workflow.split_completed || !includedCount}>
                {previewBusy ? "Generating preview…" : "Calculate transformed output"}
              </button>
            </section>
            <section className="prep-output-card prep-output-help">
              <span className="prep-output-icon">✓</span><div><h2>Leakage-safe preview</h2><p>Transformers are fitted only on the training partition. The held-out test rows are transformed only for preview and remain untouched in model evaluation.</p></div>
            </section>
          </div>
        </section>
      )}

      {activeTab === "preview" && (
        <section className="prep-preview-view">
          <div className="prep-table-card">
            <header className="prep-section-heading prep-preview-header">
              <div><h2>Data Preview</h2><p>Inspect original rows or the transformed output from the current draft.</p></div>
              <button type="button" className="prep-button prep-button-primary" onClick={() => void generatePreview()} disabled={previewBusy || busy || !workflow.split_completed || !includedCount}>
                {previewBusy ? "Generating…" : "Generate transformed preview"}
              </button>
            </header>
            <div className="prep-preview-switch" role="tablist" aria-label="Preview data type">
              <button type="button" role="tab" aria-selected={previewMode === "original"} className={previewMode === "original" ? "is-active" : ""} onClick={() => setPreviewMode("original")}>Original input</button>
              <button type="button" role="tab" aria-selected={previewMode === "transformed"} className={previewMode === "transformed" ? "is-active" : ""} onClick={() => setPreviewMode("transformed")} disabled={!preview}>Transformed preview</button>
            </div>
            {previewError && <div className="prep-message prep-message-error" role="alert">{previewError}</div>}
            {previewMode === "original" ? (
              <>
                <div className="prep-preview-meta"><strong>Original input</strong><span>{dataset?.preview.length ?? 0} rows shown · {featureColumns.length} features · all dataset rows</span></div>
                <PreviewTable rows={sampleRows.map((row) => Object.fromEntries(Object.entries(row).filter(([column]) => column !== workflow.target_column)))} emptyText="Upload a dataset to preview input rows." />
              </>
            ) : preview ? (
              <>
                <div className="prep-preview-meta"><strong>Transformed preview</strong><span>{preview.preview_rows} rows · {preview.output_feature_count} output features · fitted on {formatNumber(preview.fit_rows)} training rows</span></div>
                <div className="prep-preview-note">Preview only. The settings are {configMatches ? "applied to the workflow" : "a draft"}; the transformed test sample is not used to fit any transformer.</div>
                <PreviewTable rows={preview.transformed_preview} emptyText="No transformed rows were produced for this sample." />
              </>
            ) : <div className="prep-empty">Generate a transformed preview to inspect resulting feature names and values.</div>}
          </div>
        </section>
      )}

      <section className="prep-action-bar">
        <button type="button" className="prep-button prep-button-secondary" onClick={() => navigate("train_test_split")}>← Back to Train / Test Split</button>
        <div className="prep-action-right">
          {isDirty && <span className="prep-draft-indicator"><i /> Unsaved configuration</span>}
          <button type="button" className="prep-button prep-button-primary" onClick={() => void apply()} disabled={busy || !workflow.split_completed || !includedCount}>Apply preprocessing</button>
          <button type="button" className="prep-button prep-button-next" onClick={() => navigate("models")} disabled={!configMatches}>Continue to Models →</button>
        </div>
      </section>
    </div>
  );
}
