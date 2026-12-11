import { useEffect, useMemo, useRef, useState } from "react";

import { BarList, DataTable, MetricGrid, Notice, PageIntro, Panel } from "../../shared/components";
import type { PageProps } from "../../shared/page-types";
import type {
  DatasetPayload,
  EdaPayload,
  PageId,
  PreprocessingConfig,
  Row,
  SplitSummary,
} from "../../shared/types";

const pageInfo: Record<"dataset" | "eda" | "train_test_split" | "preprocessing", { step: string; title: string; description: string }> = {
  dataset: { step: "01 · Start here", title: "Dataset", description: "Upload a CSV, review its quality, and choose what the model should learn to predict." },
  eda: { step: "02 · Understand", title: "Exploratory data analysis", description: "Inspect distributions, missing values, correlations, and useful dataset signals." },
  train_test_split: { step: "03 · Split", title: "Train / Test Split", description: "Create a reproducible holdout before configuring or fitting any preprocessing." },
  preprocessing: { step: "04 · Prepare", title: "Preprocessing configuration", description: "Choose transformations for the selected features. They are fitted on training data only." },
};

function DatasetPage({ workflow, request, action, navigate, busy }: PageProps) {
  const [previewRows, setPreviewRows] = useState(10);
  const [dataset, setDataset] = useState<DatasetPayload | null>(null);
  const [target, setTarget] = useState(workflow.target_column ?? "");
  const [problemType, setProblemType] = useState(workflow.problem_type_selection);
  const [uploading, setUploading] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    setTarget(workflow.target_column ?? "");
    setProblemType(workflow.problem_type_selection);
  }, [workflow.dataset_fingerprint, workflow.target_column, workflow.problem_type_selection]);

  useEffect(() => {
    if (!workflow.dataset_valid) {
      setDataset(null);
      return;
    }
    request<DatasetPayload>(`/dataset?rows=${previewRows}`)
      .then(setDataset)
      .catch(() => setDataset(null));
  }, [request, previewRows, workflow.dataset_fingerprint, workflow.target_column, workflow.problem_type]);

  async function upload(file?: File) {
    if (!file || busy || uploading) return;
    const body = new FormData();
    body.append("file", file);
    setUploading(true);
    try {
      const result = await action<DatasetPayload>("/dataset/upload", body, "Dataset loaded and validated.");
      if (result) {
        setDataset(result);
        setPreviewRows(10);
        setTarget("");
        setProblemType("Automatic");
      }
    } finally {
      setUploading(false);
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  }

  async function saveTarget() {
    if (!target) return;
    const result = await action<DatasetPayload>(
      "/dataset/target",
      { column: target, problem_type_selection: problemType },
      "Target configuration saved.",
    );
    if (result) {
      setDataset((current) => current ? { ...result, preview: current.preview } : result);
    }
  }

  const stats = workflow.dataset_summary;
  const info = pageInfo.dataset;
  const targetIsSaved = (target || null) === workflow.target_column && problemType === workflow.problem_type_selection;
  return (
    <div className="page-stack dataset-page-stack">
      <header className="dataset-intro">
        <span className="dataset-title-icon" aria-hidden="true">▦</span>
        <div className="dataset-title-copy">
          <h1>{info.title}</h1>
          <p>{info.description}</p>
        </div>
        <div className="dataset-step-card">
          <span className="dataset-step-icon" aria-hidden="true">▤</span>
          <span><strong>Step 1 of 10</strong><small>Load and configure your dataset</small></span>
        </div>
      </header>
      <div className="dataset-top-grid">
        <Panel title="Upload CSV file" description="Drag and drop your CSV file here, or click to browse." className="dataset-upload-panel">
          <label
            className="drop-zone"
            aria-busy={uploading}
            onDragOver={(event) => event.preventDefault()}
            onDrop={(event) => {
              event.preventDefault();
              void upload(event.dataTransfer.files[0]);
            }}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept=".csv,text/csv"
              onChange={(event) => void upload(event.target.files?.[0])}
              disabled={busy || uploading}
              aria-label="Upload a CSV file"
            />
            <span className="upload-icon" aria-hidden="true">⇧</span>
            <strong>{uploading ? "Loading dataset…" : "Drop a CSV file here"}</strong>
            <span>or browse from your computer</span>
            <span className="button button-primary upload-browse" aria-hidden="true">Browse files</span>
            <span className="dataset-upload-meta"><span>CSV only</span><span>Maximum file size: 200 MB</span></span>
          </label>
          {workflow.dataset_warnings.map((warning) => (
            <Notice key={warning} tone="warning">Entirely empty columns: {warning}</Notice>
          ))}
        </Panel>
        <div className="dataset-overview-stack">
          <Panel title="Dataset overview" description="Key dimensions and data quality at a glance." className="dataset-overview-panel">
            {stats ? (
              <>
                <div className="dataset-stat-grid">
                  {[
                    { label: "Rows", value: stats.rows.toLocaleString(), icon: "▤", tone: "blue" },
                    { label: "Columns", value: stats.columns, icon: "▦", tone: "purple" },
                    { label: "Numerical", value: stats.numerical_columns, icon: "▥", tone: "cyan" },
                    { label: "Categorical", value: stats.categorical_columns + stats.boolean_columns, icon: "◇", tone: "amber" },
                  ].map((item) => (
                    <div className="dataset-stat-card" key={item.label}>
                      <span className={`dataset-stat-icon dataset-stat-${item.tone}`} aria-hidden="true">{item.icon}</span>
                      <span><small>{item.label}</small><strong>{item.value}</strong></span>
                    </div>
                  ))}
                </div>
                <div className="dataset-quality-strip">
                  <span><span aria-hidden="true">ⓘ</span> Missing values: <strong>{stats.missing_values.toLocaleString()}</strong></span>
                  <span className="dataset-quality-divider" aria-hidden="true" />
                  <span>Duplicate rows: <strong>{stats.duplicate_rows.toLocaleString()}</strong></span>
                </div>
              </>
            ) : (
              <div className="dataset-empty-overview">
                <span className="empty-mark" aria-hidden="true">01</span>
                <span><strong>Ready when you are</strong><small>Upload a CSV to see its dimensions and data quality.</small></span>
              </div>
            )}
          </Panel>
          <div className={`file-summary ${workflow.dataset_valid ? "file-summary-ready" : ""}`} role="status" aria-live="polite">
            <span className="dataset-file-status-icon" aria-hidden="true">{workflow.dataset_valid ? "✓" : "·"}</span>
            <span className="dataset-file-copy">
              <strong>{workflow.dataset_name ?? "No file selected"}</strong>
              <small>
                {workflow.dataset_valid
                  ? `${formatBytes(workflow.dataset_file_size)} · Loaded successfully`
                  : "Upload a CSV file to begin"}
              </small>
            </span>
            {workflow.dataset_valid && <span className="badge badge-green">Validated</span>}
          </div>
        </div>
      </div>

      {dataset && (
        <>
          <section className="panel dataset-preview-panel">
            <div className="dataset-preview-header">
              <div className="dataset-preview-heading">
                <span className="dataset-preview-icon" aria-hidden="true">▦</span>
                <div className="dataset-preview-heading-copy">
                  <h2>Dataset preview</h2>
                  <p>A quick look at the first rows of your dataset.</p>
                </div>
              </div>
              <div className="dataset-preview-tools">
                <span className="dataset-preview-count">{stats?.rows.toLocaleString()} rows · {stats?.columns} columns</span>
                <label className="inline-control">Preview rows
                  <select value={previewRows} onChange={(event) => setPreviewRows(Number(event.target.value))}>
                    {[10, 25, 50, 100].map((rows) => <option key={rows}>{rows}</option>)}
                  </select>
                </label>
              </div>
            </div>
            <DataTable rows={dataset.preview} />
          </section>

          <section className="panel dataset-target-panel">
            <div className="dataset-target-layout">
              <div className="dataset-target-intro">
                <span className="dataset-target-icon" aria-hidden="true">◎</span>
                <span><h2>Target column</h2><p>Choose what the model should learn to predict.</p></span>
              </div>
              <label className="field dataset-target-field">
                <span>Target column</span>
                <select value={target} onChange={(event) => setTarget(event.target.value)}>
                  <option value="">Select a target column</option>
                  {dataset.columns.map((column) => <option key={column} value={column}>{column}</option>)}
                </select>
              </label>
              <label className="field dataset-problem-field">
                <span>Problem type</span>
                <select value={problemType} onChange={(event) => setProblemType(event.target.value as typeof problemType)} disabled={!target}>
                  <option>Automatic</option>
                  <option>Classification</option>
                  <option>Regression</option>
                </select>
              </label>
              <button className="button button-primary dataset-save-target" onClick={() => void saveTarget()} disabled={!target || busy}>
                Save target
              </button>
            </div>
            {!targetIsSaved && <Notice tone="warning">Save the target or problem type changes before continuing.</Notice>}
            {dataset.problem_type_warning && <Notice tone="warning">The chosen task differs from the automatically detected type.</Notice>}
          </section>

          <div className="page-actions dataset-page-actions">
            <button className="button button-primary" onClick={() => navigate("eda")} disabled={!workflow.completed.dataset || !targetIsSaved}>
              Continue to EDA <span aria-hidden="true">→</span>
            </button>
          </div>

          <details className="panel dataset-metadata-panel">
            <summary className="dataset-metadata-summary">
              <span className="dataset-metadata-icon" aria-hidden="true">▦</span>
              <span><strong>Dataset details</strong><small>Column metadata and target statistics</small></span>
              <span className="dataset-details-chevron" aria-hidden="true">⌄</span>
            </summary>
            {dataset.target_summary && <TargetSummary summary={dataset.target_summary} type={workflow.problem_type} />}
            <div className="dataset-metadata-table"><DataTable rows={dataset.column_metadata} compact /></div>
          </details>
        </>
      )}
    </div>
  );
}

function TargetSummary({ summary, type }: { summary: Row; type: string | null }) {
  if (type === "classification" && Array.isArray(summary.class_counts)) {
    return (
      <div className="target-summary">
        <div className="target-summary-head">
          <div><span className="eyebrow">Classification target</span><strong>{String(summary.n_classes)} classes</strong></div>
          <span className="muted">{String(summary.missing_count)} missing target values</span>
        </div>
        <DataTable rows={summary.class_counts as Row[]} compact />
      </div>
    );
  }
  return (
    <div className="target-summary">
      <div className="target-summary-head"><div><span className="eyebrow">Regression target</span><strong>Numeric values</strong></div><span className="muted">{String(summary.missing_count)} missing target values</span></div>
      <MetricGrid items={["mean", "median", "min", "max"].map((key) => ({ label: key, value: formatNumber(summary[key]) }))} />
    </div>
  );
}

function EdaPage({ workflow, request, refresh, navigate }: PageProps) {
  const [eda, setEda] = useState<EdaPayload | null>(null);
  const [section, setSection] = useState("Overview");
  const [category, setCategory] = useState("");

  useEffect(() => {
    request<EdaPayload>("/eda")
      .then((result) => {
        setEda(result);
        setCategory(result.categorical_columns[0] ?? "");
        void refresh();
      })
      .catch(() => setEda(null));
  }, [request, refresh, workflow.dataset_fingerprint]);

  if (!eda) return <PageIntro eyebrow={pageInfo.eda.step} title={pageInfo.eda.title} description={pageInfo.eda.description} />;
  const sections = [
    { value: "Overview", label: "Overview", icon: "▦" },
    { value: "Data quality", label: "Missing Values", icon: "♢" },
    { value: "Distributions", label: "Distributions", icon: "▥" },
    { value: "Correlation", label: "Correlation", icon: "⌘" },
    { value: "Outliers", label: "Outliers", icon: "⌖" },
    { value: "Target", label: "Target Analysis", icon: "↗" },
    { value: "Insights", label: "Automated Insights", icon: "✦" },
  ];
  const missing = eda.missing.filter((row) => Number(row["Missing Count"] ?? 0) > 0);
  const numericalCount = eda.summary.numerical_columns;
  const categoricalCount = eda.summary.categorical_columns + eda.summary.boolean_columns;
  const otherCount = Math.max(0, eda.summary.columns - numericalCount - categoricalCount);
  const typedCount = numericalCount + categoricalCount + otherCount;
  const numericalShare = typedCount ? (numericalCount / typedCount) * 100 : 0;
  const categoricalShare = typedCount ? (categoricalCount / typedCount) * 100 : 0;
  const categoricalEnd = numericalShare + categoricalShare;
  const numericalRows = eda.numerical.map((row) => ({
    Feature: row.Feature,
    Mean: row.Mean,
    "Std Dev": row["Std Dev"],
    Min: row.Min,
    Max: row.Max,
  }));
  const categoricalRows = eda.categorical_columns.map((column) => {
    const quality = eda.quality.find((row) => String(row.Column) === column);
    const topValue = eda.categorical_summaries[column]?.[0];
    return {
      Feature: column,
      "Unique Values": quality?.["Unique Values"] ?? 0,
      "Top Value": topValue?.Category ?? "—",
      Frequency: topValue?.Count ?? 0,
    };
  });
  const typeSummaryRows = [
    { Type: "Numerical", Count: numericalCount, Percentage: `${numericalShare.toFixed(1)}%` },
    { Type: "Categorical", Count: categoricalCount, Percentage: `${categoricalShare.toFixed(1)}%` },
    ...(otherCount ? [{ Type: "Other", Count: otherCount, Percentage: `${((otherCount / typedCount) * 100).toFixed(1)}%` }] : []),
    { Type: "Total", Count: eda.summary.columns, Percentage: "100%" },
  ];
  const targetType = workflow.problem_type
    ? `${workflow.problem_type[0].toUpperCase()}${workflow.problem_type.slice(1)}`
    : "Pending";
  const insights = [
    ...eda.insights,
    eda.summary.duplicate_rows === 0
      ? "No duplicate rows found."
      : `${eda.summary.duplicate_rows.toLocaleString()} duplicate rows detected.`,
  ];
  return (
    <div className="page-stack eda-page-stack">
      <header className="eda-intro">
        <span className="eda-title-icon" aria-hidden="true">▥</span>
        <div className="eda-title-copy">
          <h1>Exploratory Data Analysis</h1>
          <p>Understand your data through visualizations and insights.</p>
        </div>
        <div className="eda-dataset-banner">
          <span className="eda-dataset-icon" aria-hidden="true">▤</span>
          <span>
            <strong title={workflow.dataset_name ?? undefined}>Dataset: {workflow.dataset_name ?? "Current dataset"}</strong>
            <small>{eda.summary.rows.toLocaleString()} rows · {eda.summary.columns} columns · Target: {workflow.target_column ?? "Not selected"} ({targetType})</small>
          </span>
        </div>
      </header>
      <nav className="eda-tabs" aria-label="EDA sections">
        {sections.map((item) => (
          <button
            type="button"
            className={section === item.value ? "eda-tab selected" : "eda-tab"}
            key={item.value}
            onClick={() => setSection(item.value)}
            aria-pressed={section === item.value}
          >
            <span aria-hidden="true">{item.icon}</span>{item.label}
          </button>
        ))}
      </nav>
      <div className="eda-metric-grid">
        {[
          { label: "Rows", value: eda.summary.rows.toLocaleString(), icon: "▤", tone: "blue" },
          { label: "Columns", value: eda.summary.columns.toLocaleString(), icon: "▦", tone: "purple" },
          { label: "Numerical", value: numericalCount.toLocaleString(), icon: "▥", tone: "cyan" },
          { label: "Categorical", value: categoricalCount.toLocaleString(), icon: "◇", tone: "amber" },
          { label: "Missing Values", value: eda.summary.missing_values.toLocaleString(), icon: "✓", tone: "green" },
          { label: "Duplicate Rows", value: eda.summary.duplicate_rows.toLocaleString(), icon: "✳", tone: "pink" },
        ].map((item) => (
          <div className="eda-metric-card" key={item.label}>
            <span className={`eda-metric-icon eda-metric-${item.tone}`} aria-hidden="true">{item.icon}</span>
            <span className="eda-metric-copy"><small>{item.label}</small><strong>{item.value}</strong></span>
          </div>
        ))}
      </div>

      {section === "Overview" && (
        <div className="eda-overview-grid">
          <Panel title="Dataset Summary" className="eda-dashboard-panel eda-summary-card">
            <DataTable rows={typeSummaryRows} compact />
          </Panel>
          <Panel title="Data Types Distribution" className="eda-dashboard-panel eda-summary-card">
            {typedCount ? (
              <div className="eda-type-chart">
                <div
                  className="eda-donut"
                  style={{ background: `conic-gradient(#2877f0 0 ${numericalShare}%, #7439eb ${numericalShare}% ${categoricalEnd}%, #536477 ${categoricalEnd}% 100%)` }}
                  role="img"
                  aria-label={`${numericalCount} numerical, ${categoricalCount} categorical, and ${otherCount} other features`}
                >
                  <span><strong>{eda.summary.columns}</strong><small>Features</small></span>
                </div>
                <div className="eda-type-legend">
                  <span><i className="eda-legend-numerical" />Numerical ({numericalCount})</span>
                  <span><i className="eda-legend-categorical" />Categorical ({categoricalCount})</span>
                  {otherCount > 0 && <span><i className="eda-legend-other" />Other ({otherCount})</span>}
                </div>
              </div>
            ) : <p className="muted">No features available to chart.</p>}
          </Panel>
          <Panel title="Key Insights" className="eda-dashboard-panel eda-summary-card">
            <ul className="eda-insight-list">
              {insights.map((insight) => <li key={insight}><span aria-hidden="true">✓</span>{insight}</li>)}
            </ul>
          </Panel>
          <Panel title="Numerical Features Summary" className="eda-dashboard-panel eda-wide-card">
            <DataTable rows={numericalRows.slice(0, 10)} compact emptyText="No numerical features available." />
          </Panel>
          <Panel title="Categorical Features Summary" className="eda-dashboard-panel eda-wide-card">
            <DataTable rows={categoricalRows} compact emptyText="No categorical features available." />
          </Panel>
        </div>
      )}
      {section === "Data quality" && (
        <div className="eda-content-grid">
          <Panel title="Missing values by column">
            {missing.length ? <DataTable rows={missing.slice(0, 10)} compact /> : <Notice tone="success">No missing values found in the dataset.</Notice>}
          </Panel>
          <Panel title="Data quality by column"><DataTable rows={eda.quality} compact /></Panel>
          <Panel title="Outlier checks">
            {eda.outliers.some((row) => Number(row["Outlier Count"] ?? 0) > 0)
              ? <DataTable rows={eda.outliers.filter((row) => Number(row["Outlier Count"] ?? 0) > 0)} compact />
              : <Notice tone="success">No outliers detected.</Notice>}
          </Panel>
        </div>
      )}
      {section === "Distributions" && (
        <div className="eda-content-grid">
          <Panel title="Numerical summary"><DataTable rows={eda.numerical} /></Panel>
          <Panel title="Categorical distribution">
            {eda.categorical_columns.length ? (
              <>
                <label className="field"><span>Feature</span><select value={category} onChange={(event) => setCategory(event.target.value)}>{eda.categorical_columns.map((column) => <option key={column}>{column}</option>)}</select></label>
                <BarList rows={eda.categorical_summaries[category] ?? []} labelKey="Category" valueKey="Count" />
                <DataTable rows={eda.categorical_summaries[category] ?? []} compact />
              </>
            ) : <p className="muted">No categorical columns available.</p>}
          </Panel>
          <Panel title="Skewness"><DataTable rows={eda.skewness} compact /></Panel>
        </div>
      )}
      {section === "Correlation" && (
        <div className="eda-content-grid">
          <Panel title="Numerical correlation matrix" className="span-two">
            {eda.correlation.columns.length > 1 ? <CorrelationTable columns={eda.correlation.columns} values={eda.correlation.values} /> : <p className="muted">Correlation analysis requires at least two numerical columns.</p>}
          </Panel>
          <Panel title="Strong correlations"><DataTable rows={eda.high_correlations} /></Panel>
        </div>
      )}
      {section === "Outliers" && (
        <Panel title="Potential outliers" description="Identified using the 1.5 × IQR rule. Values are not changed during EDA.">
          <DataTable rows={eda.outliers} />
        </Panel>
      )}
      {section === "Target" && (
        <Panel title={`Target analysis${workflow.target_column ? ` · ${workflow.target_column}` : ""}`}>
          {eda.target ? <TargetSummary summary={eda.target} type={workflow.problem_type} /> : <p className="muted">Select and validate a target on the Dataset page first.</p>}
        </Panel>
      )}
      {section === "Insights" && (
        <div className="eda-content-grid eda-insights-grid">
          <Panel title="Automated insights">
            <ul className="eda-insight-list">
              {insights.map((insight) => <li key={insight}><span aria-hidden="true">✓</span>{insight}</li>)}
            </ul>
          </Panel>
          <Panel title="High-cardinality features">
            {eda.high_cardinality.length ? <DataTable rows={eda.high_cardinality} compact /> : <Notice tone="success">No high-cardinality columns found.</Notice>}
          </Panel>
          <Panel title="Skewness checks">
            {eda.skewness.length ? <DataTable rows={eda.skewness} compact /> : <Notice tone="info">No numerical features available for skewness checks.</Notice>}
          </Panel>
          <Panel title="Strong numerical correlations">
            {eda.high_correlations.length ? <DataTable rows={eda.high_correlations} compact /> : <Notice tone="success">No strong numerical correlations found.</Notice>}
          </Panel>
        </div>
      )}
      <div className="page-actions">
        <button className="button button-secondary" onClick={() => navigate("dataset")}>← Back to Dataset</button>
        <button className="button button-primary" onClick={() => navigate("train_test_split")} disabled={!workflow.completed.dataset}>Continue to Train / Test Split →</button>
      </div>
    </div>
  );
}

function CorrelationTable({ columns, values }: { columns: string[]; values: (number | null)[][] }) {
  return (
    <div className="table-scroll">
      <table className="correlation-table">
        <thead><tr><th>Feature</th>{columns.map((column) => <th key={column}>{column}</th>)}</tr></thead>
        <tbody>
          {values.map((row, index) => (
            <tr key={columns[index]}>
              <th>{columns[index]}</th>
              {row.map((value, cell) => <td key={columns[cell]}>{value === null ? "—" : value.toFixed(2)}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function SplitPage({ workflow, action, navigate, busy }: PageProps) {
  const [testSize, setTestSize] = useState(workflow.train_test_split_config.test_size ?? 0.2);
  const [randomState, setRandomState] = useState(workflow.train_test_split_config.random_state ?? 42);
  const [stratified, setStratified] = useState(workflow.train_test_split_config.stratified ?? true);
  const [result, setResult] = useState<SplitSummary | null>(workflow.split_summary);
  const info = pageInfo.train_test_split;
  const savedConfig = workflow.train_test_split_config;
  const currentStratified = workflow.problem_type === "classification" && stratified;
  const splitConfigMatches = workflow.split_completed
    && Number(savedConfig.test_size) === Number(testSize)
    && Number(savedConfig.random_state) === Number(randomState)
    && Boolean(savedConfig.stratified) === currentStratified;

  useEffect(() => setResult(workflow.split_summary), [workflow.split_summary]);

  async function createSplit() {
    const response = await action<SplitSummary>(
      "/split",
      { test_size: Number(testSize), random_state: Number(randomState), stratified: workflow.problem_type === "classification" && stratified },
      "Train/test split completed. The test partition remains protected until evaluation.",
    );
    if (response) setResult(response);
  }

  return (
    <div className="page-stack">
      <PageIntro eyebrow={info.step} title={info.title} description={info.description} />
      <Notice tone="info">Leakage-safe workflow: preprocessing is fitted only on training rows. The test partition remains untouched until Evaluation.</Notice>
      <div className="content-grid">
        <Panel title="Split configuration">
          <div className="form-grid">
            <label className="field"><span>Test size · {Math.round(testSize * 100)}%</span><input type="range" min="0.1" max="0.5" step="0.05" value={testSize} onChange={(event) => setTestSize(Number(event.target.value))} /></label>
            <label className="field"><span>Random state</span><input type="number" min="0" value={randomState} onChange={(event) => setRandomState(Number(event.target.value))} /></label>
            {workflow.problem_type === "classification" && (
              <label className="check-field"><input type="checkbox" checked={stratified} onChange={(event) => setStratified(event.target.checked)} /><span>Stratify classification split</span></label>
            )}
          </div>
          <p className="field-help">A reproducible split is created from the raw data. {Math.round(testSize * 100)}% of rows will be held out for testing.</p>
          <button className="button button-primary" onClick={() => void createSplit()} disabled={busy}>Perform Train / Test Split</button>
        </Panel>
        <Panel title="Data flow · leakage-safe">
          <ol className="flow-list">
            <li><span>01</span><div><strong>Raw dataset</strong><small>{workflow.dataset_summary?.rows.toLocaleString()} rows · unchanged</small></div></li>
            <li><span>02</span><div><strong>Separate X and y</strong><small>{workflow.columns.length - 1} input features · 1 target</small></div></li>
            <li><span>03</span><div><strong>Train / test split</strong><small>{result ? "Completed" : "Current step"}</small></div></li>
          </ol>
        </Panel>
      </div>
      {result && (
        <Panel title="Split summary">
          <div className="content-grid">
            <div className="summary-box"><span>Training set</span><strong>{result.train_rows.toLocaleString()} rows</strong><small>{Math.round((1 - result.test_size) * 100)}% of dataset</small></div>
            <div className="summary-box"><span>Test set · protected</span><strong>{result.test_rows.toLocaleString()} rows</strong><small>{Math.round(result.test_size * 100)}% of dataset</small></div>
          </div>
        </Panel>
      )}
      {workflow.split_completed && !splitConfigMatches && <Notice tone="warning">Split settings changed. Create the split again before continuing.</Notice>}
      <div className="page-actions">
        <button className="button button-secondary" onClick={() => navigate("eda")}>← Back to EDA</button>
        <button className="button button-primary" onClick={() => navigate("preprocessing")} disabled={!splitConfigMatches}>Continue to Preprocessing →</button>
      </div>
    </div>
  );
}

function defaultPreprocessing(workflow: PageProps["workflow"]): PreprocessingConfig {
  return {
    numeric_missing_strategy: "None",
    numeric_constant_value: 0,
    categorical_missing_strategy: "None",
    categorical_constant_value: "Missing",
    outlier_enabled: false,
    outlier_method: "IQR",
    outlier_action: "Clip",
    lower_multiplier: 1.5,
    upper_multiplier: 1.5,
    encoding_strategy: "One-Hot Encoding",
    scaling_strategy: "None",
    feature_selection_enabled: false,
    feature_selection_method: "SelectKBest",
    feature_selection_k: Math.max(1, Math.min(10, workflow.columns.length - 1)),
    selected_features: workflow.columns.filter((column) => column !== workflow.target_column),
  };
}

function PreprocessingPage({ workflow, action, navigate, busy }: PageProps) {
  const [config, setConfig] = useState<PreprocessingConfig>(() =>
    workflow.preprocessing_applied ? workflow.preprocessing_config : defaultPreprocessing(workflow),
  );
  useEffect(() => {
    setConfig(workflow.preprocessing_applied ? workflow.preprocessing_config : defaultPreprocessing(workflow));
  }, [workflow.dataset_fingerprint, workflow.target_column]);
  const selected = useMemo(() => new Set(config.selected_features), [config.selected_features]);
  const featureColumns = workflow.columns.filter((column) => column !== workflow.target_column);
  const savedConfig = workflow.preprocessing_config;
  const configFields: Array<keyof PreprocessingConfig> = [
    "numeric_missing_strategy",
    "numeric_constant_value",
    "categorical_missing_strategy",
    "categorical_constant_value",
    "outlier_enabled",
    "outlier_method",
    "outlier_action",
    "lower_multiplier",
    "upper_multiplier",
    "encoding_strategy",
    "scaling_strategy",
    "feature_selection_enabled",
    "feature_selection_method",
    "feature_selection_k",
    "selected_features",
  ];
  const configMatches = workflow.preprocessing_applied && configFields.every((key) =>
    JSON.stringify(savedConfig[key]) === JSON.stringify(config[key]),
  );

  function update<K extends keyof PreprocessingConfig>(key: K, value: PreprocessingConfig[K]) {
    setConfig((current) => ({ ...current, [key]: value }));
  }

  async function apply() {
    const response = await action<{ selected_features: string[] }>(
      "/preprocessing",
      config,
      "Preprocessing configuration applied. The pipeline will fit on training data only.",
    );
    if (response) update("selected_features", response.selected_features);
  }

  const info = pageInfo.preprocessing;
  return (
    <div className="page-stack">
      <PageIntro eyebrow={info.step} title={info.title} description={info.description} />
      <MetricGrid items={[
        { label: "Total features", value: featureColumns.length },
        { label: "Included", value: config.selected_features.length },
        { label: "Target column", value: workflow.target_column ?? "Not selected" },
        { label: "Problem type", value: workflow.problem_type ?? "Not selected" },
      ]} />
      <div className="content-grid">
        <Panel title="Feature selection" description="The target column is kept separate and cannot be selected as an input feature." className="span-two">
          <div className="feature-checklist">
            {featureColumns.map((column) => (
              <label className="check-field" key={column}>
                <input
                  type="checkbox"
                  checked={selected.has(column)}
                  onChange={(event) => {
                    const next = new Set(selected);
                    if (event.target.checked) next.add(column);
                    else next.delete(column);
                    const selectedFeatures = [...next];
                    setConfig((current) => ({
                      ...current,
                      selected_features: selectedFeatures,
                      feature_selection_k: Math.min(
                        current.feature_selection_k,
                        Math.max(1, selectedFeatures.length),
                      ),
                    }));
                  }}
                />
                <span>{column}</span>
              </label>
            ))}
          </div>
        </Panel>
        <Panel title="Missing-value handling">
          <label className="field"><span>Numerical strategy</span><select value={config.numeric_missing_strategy} onChange={(event) => update("numeric_missing_strategy", event.target.value)}>
            {["None", "Mean", "Median", "Constant", "Drop"].map((value) => <option key={value}>{value}</option>)}
          </select></label>
          {config.numeric_missing_strategy === "Constant" && <label className="field"><span>Numerical constant</span><input type="number" value={config.numeric_constant_value} onChange={(event) => update("numeric_constant_value", Number(event.target.value))} /></label>}
          <label className="field"><span>Categorical strategy</span><select value={config.categorical_missing_strategy} onChange={(event) => update("categorical_missing_strategy", event.target.value)}>
            {["None", "Most Frequent", "Constant", "Drop"].map((value) => <option key={value}>{value}</option>)}
          </select></label>
          {config.categorical_missing_strategy === "Constant" && <label className="field"><span>Categorical constant</span><input value={config.categorical_constant_value} onChange={(event) => update("categorical_constant_value", event.target.value)} /></label>}
        </Panel>
        <Panel title="Outlier handling">
          <label className="check-field"><input type="checkbox" checked={config.outlier_enabled} onChange={(event) => update("outlier_enabled", event.target.checked)} /><span>Enable IQR outlier handling</span></label>
          {config.outlier_enabled && <>
            <label className="field"><span>Action</span><select value={config.outlier_action} onChange={(event) => update("outlier_action", event.target.value)}><option>Clip</option><option>Remove</option></select></label>
            <div className="form-grid">
              <label className="field"><span>Lower multiplier</span><input type="number" min="0" step="0.1" value={config.lower_multiplier} onChange={(event) => update("lower_multiplier", Number(event.target.value))} /></label>
              <label className="field"><span>Upper multiplier</span><input type="number" min="0" step="0.1" value={config.upper_multiplier} onChange={(event) => update("upper_multiplier", Number(event.target.value))} /></label>
            </div>
            {config.outlier_action === "Remove" && <Notice tone="info">Outlier rows are removed from the training split only; held-out test rows remain unchanged.</Notice>}
          </>}
        </Panel>
        <Panel title="Categorical encoding">
          <label className="field"><span>Encoding strategy</span><select value={config.encoding_strategy} onChange={(event) => update("encoding_strategy", event.target.value)}>
            {["One-Hot Encoding", "Ordinal Encoding", "None"].map((value) => <option key={value}>{value}</option>)}
          </select></label>
          {config.encoding_strategy === "One-Hot Encoding" && <p className="field-help">Unseen categories are ignored safely during transformation.</p>}
        </Panel>
        <Panel title="Feature scaling">
          <label className="field"><span>Scaling strategy</span><select value={config.scaling_strategy} onChange={(event) => update("scaling_strategy", event.target.value)}>
            {["None", "StandardScaler", "MinMaxScaler", "RobustScaler"].map((value) => <option key={value}>{value}</option>)}
          </select></label>
        </Panel>
        <Panel title="Optional feature selection">
          <label className="check-field"><input type="checkbox" checked={config.feature_selection_enabled} onChange={(event) => update("feature_selection_enabled", event.target.checked)} /><span>Enable SelectKBest</span></label>
          <label className="field"><span>Number of features</span><input type="number" min="1" max={Math.max(1, config.selected_features.length)} value={Math.min(config.feature_selection_k, Math.max(1, config.selected_features.length))} disabled={!config.feature_selection_enabled || !config.selected_features.length} onChange={(event) => update("feature_selection_k", Number(event.target.value))} /></label>
        </Panel>
        <Panel title="Preprocessing pipeline" className="span-two">
          <ol className="flow-list">
            {[
              ["Feature inclusion", `${config.selected_features.length} input features`],
              ["Missing values", `${config.numeric_missing_strategy} · ${config.categorical_missing_strategy}`],
              ["Outlier handling", config.outlier_enabled ? `${config.outlier_method} · ${config.outlier_action}` : "Disabled"],
              ["Categorical encoding", config.encoding_strategy],
              ["Feature scaling", config.scaling_strategy],
              ["Feature selection", config.feature_selection_enabled ? `SelectKBest · ${config.feature_selection_k} features` : "Disabled"],
              ["Model-ready", workflow.preprocessing_applied ? "Applied · ready to fit" : "Apply settings to prepare"],
            ].map(([label, detail], index) => <li key={label}><span>{index + 1}</span><div><strong>{label}</strong><small>{detail}</small></div></li>)}
          </ol>
          <button className="button button-primary" onClick={() => void apply()} disabled={busy || !workflow.split_completed || !config.selected_features.length}>Apply preprocessing configuration</button>
        </Panel>
      </div>
      {workflow.preprocessing_applied && !configMatches && <Notice tone="warning">Preprocessing settings changed. Apply the configuration again before continuing.</Notice>}
      <div className="page-actions">
        <button className="button button-secondary" onClick={() => navigate("train_test_split")}>← Back to Train / Test Split</button>
        <button className="button button-primary" onClick={() => navigate("models")} disabled={!configMatches}>Configure models →</button>
      </div>
    </div>
  );
}

function formatBytes(bytes: number | null): string {
  if (!bytes) return "—";
  return bytes >= 1024 * 1024 ? `${(bytes / (1024 * 1024)).toFixed(1)} MB` : `${(bytes / 1024).toFixed(1)} KB`;
}

function formatNumber(value: unknown): string | number {
  if (typeof value !== "number" || !Number.isFinite(value)) return "—";
  return value.toLocaleString(undefined, { maximumFractionDigits: 3 });
}

export function DatasetWorkflowPage(props: PageProps & { page: PageId }) {
  switch (props.page) {
    case "dataset": return <DatasetPage {...props} />;
    case "eda": return <EdaPage {...props} />;
    case "train_test_split": return <SplitPage {...props} />;
    case "preprocessing": return <PreprocessingPage {...props} />;
    default: return null;
  }
}
