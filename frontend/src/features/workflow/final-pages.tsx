import { useEffect, useState } from "react";

import { DataTable, MetricGrid, Notice, PageIntro, Panel } from "../../shared/components";
import type { PageProps } from "../../shared/page-types";
import type { PredictionField, PredictionResult, Row } from "../../shared/types";

const pageInfo = {
  evaluation: { step: "08 · Test evaluation", title: "Evaluation", description: "Evaluate one selected pipeline on the protected, unseen test partition." },
  mlflow: { step: "09 · Track", title: "MLflow tracking", description: "Log the selected model, actual metrics, parameters, and fitted pipeline." },
  prediction: { step: "10 · Predict", title: "Prediction", description: "Make predictions with the complete fitted preprocessing and model pipeline." },
};

function EvaluationPage({ workflow, request, action, navigate, busy }: PageProps) {
  const [modelName, setModelName] = useState(workflow.final_model_name ?? workflow.trained_models[0] ?? "");
  const [result, setResult] = useState<Row | null>(null);

  useEffect(() => {
    setModelName(workflow.final_model_name ?? workflow.trained_models[0] ?? "");
  }, [workflow.final_model_name, workflow.trained_models.join("|")]);

  useEffect(() => {
    request<Row>("/evaluation/result").then(setResult).catch(() => setResult(null));
  }, [request, workflow.final_model_name, workflow.completed.evaluation]);

  async function evaluate() {
    const response = await action<Row>("/evaluation", { model_name: modelName }, "Test-set evaluation completed.");
    if (response) setResult(response);
  }

  const info = pageInfo.evaluation;
  const isClassification = workflow.problem_type === "classification";
  const metricNames = isClassification
    ? [["accuracy", "Accuracy"], ["precision", "Precision"], ["recall", "Recall"], ["f1", "F1 score"]]
    : [["mae", "MAE"], ["mse", "MSE"], ["rmse", "RMSE"], ["r2", "R²"]];
  const report = result?.classification_report as Record<string, Record<string, unknown>> | undefined;
  const matrix = result?.confusion_matrix as number[][] | undefined;
  const labels = result?.labels as string[] | undefined;

  return (
    <div className="page-stack">
      <PageIntro eyebrow={info.step} title={info.title} description={info.description} />
      <Notice tone="warning">This is the first workflow stage that uses X_test and y_test. Test metrics are not sent back to training or tuning.</Notice>
      <Panel title="Select final model">
        <div className="form-grid form-grid-target">
          <label className="field"><span>Model</span><select value={modelName} onChange={(event) => setModelName(event.target.value)}>{workflow.trained_models.map((name) => <option key={name}>{name}</option>)}</select></label>
          <div className="context-box"><span>Configuration</span><strong>{modelName && result?.model_name === modelName ? String(result.model_state) : modelName && workflow.final_model_name === modelName ? "Tuned / selected" : "Original"}</strong></div>
          <button className="button button-primary align-end" onClick={() => void evaluate()} disabled={busy || !modelName}>Evaluate on test set</button>
        </div>
      </Panel>
      {result && result.model_name === modelName && (
        <div className="content-grid">
          <Panel title="Test performance" description={`${Number(result.sample_count ?? 0).toLocaleString()} protected test rows · ${String(result.model_state ?? "Original")} model`} className="span-two">
            <MetricGrid items={metricNames.map(([key, label]) => ({ label, value: typeof result[key] === "number" ? Number(result[key]).toFixed(4) : "—" }))} />
          </Panel>
          {isClassification ? (
            <>
              <Panel title="Confusion matrix">
                {matrix && labels ? <ConfusionMatrix matrix={matrix} labels={labels} /> : <p className="muted">Confusion matrix is unavailable.</p>}
              </Panel>
              <Panel title="Classification report">
                <DataTable rows={Object.entries(report ?? {}).filter(([, values]) => typeof values === "object" && values !== null && "precision" in values).map(([label, values]) => ({
                  class: label,
                  precision: values.precision,
                  recall: values.recall,
                  f1: values["f1-score"],
                  support: values.support,
                }))} compact />
              </Panel>
            </>
          ) : (
            <Panel title="Actual vs predicted test values" className="span-two">
              <DataTable rows={(Array.isArray(result.actual) ? result.actual : []).slice(0, 100).map((actual, index) => ({
                actual,
                predicted: (result.predicted as unknown[] | undefined)?.[index],
                residual: (result.residuals as unknown[] | undefined)?.[index],
              }))} />
              <p className="field-help">Showing up to 100 of {Number(result.sample_count ?? 0).toLocaleString()} test rows.</p>
            </Panel>
          )}
          <Panel title="Final model summary">
            <MetricGrid items={[
              { label: "Model", value: String(result.model_name) },
              { label: "Task", value: workflow.problem_type ?? "—" },
              { label: "Sampling", value: String((workflow.model_configs[result.model_name as string]?.sampling_method as string | undefined) ?? "See training settings") },
              { label: "Test samples", value: Number(result.sample_count ?? 0).toLocaleString() },
            ]} />
            <p className="field-help">The protected test set is used only in this evaluation stage.</p>
          </Panel>
        </div>
      )}
      <div className="page-actions">
        <button className="button button-secondary" onClick={() => navigate("tuning")}>← Back to Tuning</button>
        <button className="button button-primary" onClick={() => navigate("mlflow")} disabled={!workflow.completed.evaluation}>Continue to MLflow →</button>
      </div>
    </div>
  );
}

function ConfusionMatrix({ matrix, labels }: { matrix: number[][]; labels: string[] }) {
  return (
    <div className="table-scroll">
      <table className="confusion-matrix">
        <thead><tr><th>Actual / predicted</th>{labels.map((label) => <th key={label}>{label}</th>)}</tr></thead>
        <tbody>
          {matrix.map((row, index) => <tr key={labels[index]}><th>{labels[index]}</th>{row.map((count, cell) => <td key={labels[cell]}>{count.toLocaleString()}</td>)}</tr>)}
        </tbody>
      </table>
    </div>
  );
}

function MlflowPage({ workflow, request, action, navigate, busy }: PageProps) {
  const [experiment, setExperiment] = useState("GenericML_Experiment");
  const [run, setRun] = useState<Row | null>(null);

  useEffect(() => {
    request<Row>("/mlflow/run").then(setRun).catch(() => setRun(null));
  }, [request, workflow.final_model_name, workflow.completed.mlflow]);

  async function logRun() {
    const response = await action<Row>("/mlflow", { experiment_name: experiment }, "MLflow run logged successfully.");
    if (response) setRun(response);
  }

  const info = pageInfo.mlflow;
  return (
    <div className="page-stack">
      <PageIntro eyebrow={info.step} title={info.title} description={info.description} />
      <Notice tone="info">Only actual session parameters, metrics, and the complete fitted pipeline are logged.</Notice>
      <div className="content-grid">
        <Panel title="Experiment configuration">
          <label className="field"><span>Experiment name</span><input value={experiment} onChange={(event) => setExperiment(event.target.value)} /></label>
          <div className="context-box"><span>Final model</span><strong>{workflow.final_model_name ?? "Not selected"}</strong></div>
          <button className="button button-primary" onClick={() => void logRun()} disabled={busy || !workflow.completed.evaluation || !experiment.trim()}>Start MLflow logging</button>
        </Panel>
        <Panel title="Model to track">
          <MetricGrid items={[
            { label: "Model", value: workflow.final_model_name ?? "—" },
            { label: "Task", value: workflow.problem_type ?? "—" },
            { label: "Test rows", value: workflow.split_summary?.test_rows.toLocaleString() ?? "—" },
          ]} />
          <p className="field-help">The final fitted preprocessing-plus-model pipeline and evaluation metrics are included.</p>
        </Panel>
      </div>
      {run && (
        <div className="content-grid">
          <Panel title="Run details">
            <MetricGrid items={[
              { label: "Run ID", value: String(run.run_id ?? "—") },
              { label: "Status", value: String(run.status ?? "—") },
              { label: "Model", value: String(run.model_name ?? "—") },
              { label: "Experiment", value: String(run.experiment_name ?? "—") },
            ]} />
            <p className="field-help">Artifact URI: {String(run.artifact_uri ?? "—")}</p>
          </Panel>
          <Panel title="Logged metrics">
            <DataTable rows={Object.entries((run.metrics ?? {}) as Record<string, unknown>).map(([metric, value]) => ({ metric, value }))} compact />
          </Panel>
          <Panel title="Logged parameters" className="span-two">
            <DataTable rows={Object.entries((run.parameters ?? {}) as Record<string, unknown>).map(([parameter, value]) => ({ parameter, value }))} />
          </Panel>
        </div>
      )}
      <div className="page-actions">
        <button className="button button-secondary" onClick={() => navigate("evaluation")}>← Back to Evaluation</button>
        <button className="button button-primary" onClick={() => navigate("prediction")} disabled={!workflow.completed.evaluation}>Continue to Prediction →</button>
      </div>
    </div>
  );
}

function PredictionPage({ workflow, request, action }: PageProps) {
  const [schema, setSchema] = useState<PredictionField[]>([]);
  const [values, setValues] = useState<Record<string, unknown>>({});
  const [result, setResult] = useState<PredictionResult | null>(null);

  useEffect(() => {
    request<{ schema: PredictionField[] }>("/prediction/schema")
      .then(({ schema: fields }) => {
        setSchema(fields);
        setValues(Object.fromEntries(fields.map((field) => [field.name, field.default])));
      })
      .catch(() => setSchema([]));
    request<PredictionResult>("/prediction/result").then(setResult).catch(() => setResult(null));
  }, [request, workflow.final_model_name]);

  async function predict() {
    const response = await action<PredictionResult>("/prediction", { values }, "Prediction completed.");
    if (response) setResult(response);
  }

  const info = pageInfo.prediction;
  return (
    <div className="page-stack">
      <PageIntro eyebrow={info.step} title={info.title} description={info.description} />
      <div className="content-grid">
        <Panel title="Input features" description="Inputs follow the uploaded data schema and use the fitted training pipeline." className="span-two">
          {schema.length ? (
            <>
              <div className="form-grid prediction-fields">
                {schema.map((field) => (
                  <label className="field" key={field.name}><span>{field.name} <small>{field.dtype}</small></span>
                    {field.kind === "boolean" ? (
                      <select value={String(values[field.name])} onChange={(event) => setValues((current) => ({ ...current, [field.name]: event.target.value === "true" }))}><option value="true">True</option><option value="false">False</option></select>
                    ) : field.kind === "categorical" && field.categories.length > 0 && field.categories.length <= 100 ? (
                      <select value={String(values[field.name] ?? "")} onChange={(event) => setValues((current) => ({ ...current, [field.name]: event.target.value }))}>{field.categories.map((category) => <option key={category}>{category}</option>)}</select>
                    ) : (
                      <input
                        type={field.kind === "numeric" ? "number" : "text"}
                        step={field.kind === "numeric" ? "any" : undefined}
                        value={String(values[field.name] ?? "")}
                        onChange={(event) => setValues((current) => ({ ...current, [field.name]: field.kind === "numeric" ? Number(event.target.value) : event.target.value }))}
                      />
                    )}
                  </label>
                ))}
              </div>
              <button className="button button-primary" onClick={() => void predict()}>Predict</button>
            </>
          ) : <p className="muted">A final evaluated pipeline is required before prediction.</p>}
        </Panel>
        <Panel title="Prediction context">
          <MetricGrid items={[
            { label: "Model", value: workflow.final_model_name ?? "—" },
            { label: "Task", value: workflow.problem_type ?? "—" },
            { label: "Target", value: workflow.target_column ?? "—" },
            { label: "Input features", value: schema.length },
          ]} />
          <p className="field-help">{workflow.dataset_name ?? "Current dataset"}</p>
        </Panel>
        {result && (
          <Panel title="Prediction result">
            <div className="prediction-value">{String(result.prediction)}</div>
            {result.probabilities && <><h3>Class probabilities</h3><DataTable rows={Object.entries(result.probabilities).map(([label, probability]) => ({ class: label, probability: `${(probability * 100).toFixed(2)}%` }))} compact /></>}
          </Panel>
        )}
      </div>
    </div>
  );
}

export function FinalWorkflowPage({ page, ...props }: PageProps & { page: "evaluation" | "mlflow" | "prediction" }) {
  switch (page) {
    case "evaluation": return <EvaluationPage {...props} />;
    case "mlflow": return <MlflowPage {...props} />;
    case "prediction": return <PredictionPage {...props} />;
  }
}
