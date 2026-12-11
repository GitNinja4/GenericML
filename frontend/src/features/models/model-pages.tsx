import { useEffect, useMemo, useState } from "react";

import { DataTable, MetricGrid, Notice, PageIntro, Panel } from "../../shared/components";
import type { PageProps } from "../../shared/page-types";
import type { ModelMetadata, ModelParameter, TrainingResult, TuningResult } from "../../shared/types";

const pageInfo = {
  models: { step: "05 · Models", title: "Model selection", description: "Choose compatible algorithms and configure their registered parameters." },
  training: { step: "06 · Training", title: "Training", description: "Train selected models using the training partition only." },
  tuning: { step: "07 · Optional", title: "Hyperparameter tuning", description: "Search for better model settings using training data and cross-validation only." },
};

function ModelsPage({ workflow, request, action, navigate, busy }: PageProps) {
  const [catalog, setCatalog] = useState<ModelMetadata[]>([]);
  const [families, setFamilies] = useState<string[]>([]);
  const [family, setFamily] = useState("All Families");
  const [search, setSearch] = useState("");
  const [selected, setSelected] = useState<string[]>(workflow.selected_models);
  const [configs, setConfigs] = useState<Record<string, Record<string, unknown>>>(workflow.model_configs);
  const [expanded, setExpanded] = useState<string | null>(null);

  useEffect(() => {
    setSelected(workflow.selected_models);
    setConfigs(workflow.model_configs);
  }, [workflow.problem_type, workflow.selected_models, workflow.model_configs]);

  useEffect(() => {
    if (!workflow.problem_type) return;
    request<{ models: ModelMetadata[]; families: string[] }>(`/models?problem_type=${workflow.problem_type}`)
      .then(({ models, families: availableFamilies }) => {
        setCatalog(models);
        setFamilies(availableFamilies);
        const defaults: Record<string, Record<string, unknown>> = { ...workflow.model_configs };
        for (const name of workflow.selected_models) {
          const model = models.find((item) => item.name === name);
          if (model && !defaults[name]) defaults[name] = model.default_parameters;
        }
        setConfigs(defaults);
      })
      .catch(() => setCatalog([]));
  }, [request, workflow.problem_type]);

  const visibleModels = useMemo(() => catalog.filter((model) =>
    (family === "All Families" || model.family === family)
      && `${model.name} ${model.family} ${model.description}`.toLowerCase().includes(search.toLowerCase()),
  ), [catalog, family, search]);
  const selectionIsSaved = selected.length === workflow.selected_models.length
    && selected.every((name, index) => name === workflow.selected_models[index])
    && selected.every((name) =>
      JSON.stringify(configs[name] ?? {}) === JSON.stringify(workflow.model_configs[name] ?? {}),
    );

  function toggleModel(model: ModelMetadata) {
    setSelected((current) => current.includes(model.name)
      ? current.filter((name) => name !== model.name)
      : [...current, model.name]);
    setConfigs((current) => ({
      ...current,
      [model.name]: current[model.name] ?? model.default_parameters,
    }));
    setExpanded(model.name);
  }

  function setParameter(modelName: string, name: string, value: unknown) {
    setConfigs((current) => ({
      ...current,
      [modelName]: { ...current[modelName], [name]: value },
    }));
  }

  async function saveSelection() {
    const result = await action<{ selected_models: string[] }>("/models", {
      selected_models: selected,
      model_configs: Object.fromEntries(selected.map((name) => [name, configs[name] ?? {}])),
    }, "Model selection saved.");
    if (result) setSelected(result.selected_models);
  }

  const info = pageInfo.models;
  return (
    <div className="page-stack">
      <PageIntro eyebrow={info.step} title={info.title} description={info.description} />
      <MetricGrid items={[
        { label: "Problem type", value: workflow.problem_type ?? "Not selected" },
        { label: "Target column", value: workflow.target_column ?? "Not selected" },
        { label: "Selected features", value: workflow.selected_features.length },
        { label: "Training / test rows", value: workflow.split_summary ? `${workflow.split_summary.train_rows} / ${workflow.split_summary.test_rows}` : "Split pending" },
      ]} />
      <div className="content-grid">
        <Panel title="Model library" description={`${visibleModels.length} compatible models · ${selected.length} selected`} className="span-two">
          <div className="filter-row">
            <label className="field"><span>Search models</span><input value={search} onChange={(event) => setSearch(event.target.value)} placeholder="Search by name, family, or description" /></label>
            <label className="field"><span>Model family</span><select value={family} onChange={(event) => setFamily(event.target.value)}>{families.map((item) => <option key={item}>{item}</option>)}</select></label>
          </div>
          <div className="model-grid">
            {visibleModels.map((model) => {
              const isSelected = selected.includes(model.name);
              return (
                <article className={`model-card ${isSelected ? "model-selected" : ""}`} key={model.name}>
                  <div className="model-card-head">
                    <label className="model-choice"><input type="checkbox" checked={isSelected} onChange={() => toggleModel(model)} /><span>{model.name}</span></label>
                    <span className="badge">{model.family}</span>
                  </div>
                  <p>{model.description}</p>
                  {isSelected && (
                    <div className="model-parameters">
                      <button className="text-button" onClick={() => setExpanded(expanded === model.name ? null : model.name)}>
                        {expanded === model.name ? "Hide parameters" : "Configure parameters"}
                      </button>
                      {expanded === model.name && (
                        <div className="parameter-grid">
                          {model.parameter_schema.map((parameter) => (
                            <ParameterControl
                              key={parameter.name}
                              parameter={parameter}
                              value={configs[model.name]?.[parameter.name] ?? model.default_parameters[parameter.name]}
                              onChange={(value) => setParameter(model.name, parameter.name, value)}
                            />
                          ))}
                          {!model.parameter_schema.length && <span className="muted">Uses registered defaults.</span>}
                        </div>
                      )}
                    </div>
                  )}
                </article>
              );
            })}
            {!visibleModels.length && <div className="empty-table">No models match this search and family.</div>}
          </div>
        </Panel>
        <Panel title={`Selected models (${selected.length})`} description="Review the models that will be trained.">
          {selected.length ? (
            <ul className="selected-model-list">{selected.map((name) => (
              <li key={name}><span><strong>{name}</strong><small>{catalog.find((model) => model.name === name)?.family ?? ""}</small></span><button className="icon-button" aria-label={`Remove ${name}`} onClick={() => setSelected((current) => current.filter((item) => item !== name))}>×</button></li>
            ))}</ul>
          ) : <p className="muted">Choose one or more compatible models from the library.</p>}
          <button className="button button-primary full-width" onClick={() => void saveSelection()} disabled={!selected.length || busy}>Save model selection</button>
        </Panel>
      </div>
      <div className="page-actions">
        <button className="button button-secondary" onClick={() => navigate("preprocessing")}>← Back to preprocessing</button>
        <button className="button button-primary" onClick={() => navigate("training")} disabled={!selectionIsSaved || !workflow.selected_models.length}>Continue to Training →</button>
      </div>
    </div>
  );
}

function ParameterControl({
  parameter,
  value,
  onChange,
}: {
  parameter: ModelParameter;
  value: unknown;
  onChange: (value: unknown) => void;
}) {
  if (parameter.control === "bool") {
    return <label className="check-field"><input type="checkbox" checked={Boolean(value)} onChange={(event) => onChange(event.target.checked)} /><span>{parameter.label}</span></label>;
  }
  if (parameter.control === "select" || parameter.control === "optional_int") {
    return (
      <label className="field"><span>{parameter.label}</span>
        <select value={value === null || value === undefined ? "" : String(value)} onChange={(event) => {
          if (event.target.value === "") onChange(null);
          else if (parameter.control === "optional_int") onChange(Number(event.target.value));
          else onChange(event.target.value);
        }}>
          {parameter.control === "optional_int" && <option value="">None</option>}
          {parameter.options.filter((option) => option !== null).map((option) => <option key={String(option)} value={String(option)}>{String(option)}</option>)}
        </select>
      </label>
    );
  }
  return (
    <label className="field"><span>{parameter.label}</span>
      <input
        type="number"
        min={parameter.minimum ?? undefined}
        max={parameter.maximum ?? undefined}
        step={parameter.step ?? (parameter.control === "int" ? 1 : "any")}
        value={typeof value === "number" ? value : 0}
        onChange={(event) => onChange(parameter.control === "int" ? Number.parseInt(event.target.value, 10) : Number(event.target.value))}
      />
    </label>
  );
}

function TrainingPage({ workflow, request, action, navigate, busy }: PageProps) {
  const [validation, setValidation] = useState<"None" | "K-Fold Cross-Validation">("None");
  const [folds, setFolds] = useState(5);
  const [randomState, setRandomState] = useState(42);
  const [shuffle, setShuffle] = useState(true);
  const [metric, setMetric] = useState(workflow.problem_type === "classification" ? "accuracy" : "r2");
  const [sampling, setSampling] = useState<"Disabled" | "SMOTE" | "SMOTENC">("Disabled");
  const [results, setResults] = useState<Record<string, TrainingResult>>({});

  useEffect(() => {
    if (workflow.trained_models.length) {
      request<{ training_results: Record<string, TrainingResult> }>("/training/results")
        .then((response) => setResults(response.training_results))
        .catch(() => setResults({}));
    } else {
      setResults({});
    }
  }, [request, workflow.trained_models.join("|")]);

  async function train() {
    const response = await action<{ training_results: Record<string, TrainingResult> }>("/training", {
      validation_strategy: validation,
      cv_folds: Number(folds),
      random_state: Number(randomState),
      shuffle,
      scoring_metric: validation === "None" ? null : metric,
      sampling_method: workflow.problem_type === "classification" ? sampling : "Disabled",
    });
    if (response) setResults(response.training_results);
  }

  const options = workflow.problem_type === "classification"
    ? ["accuracy", "precision", "recall", "f1"]
    : ["mae", "mse", "rmse", "r2"];
  const info = pageInfo.training;
  return (
    <div className="page-stack">
      <PageIntro eyebrow={info.step} title={info.title} description={info.description} />
      <Notice tone="info">The test partition is not used for preprocessing, sampling, training, validation, or model selection. It is reserved for Evaluation.</Notice>
      <div className="content-grid">
        <Panel title="Training configuration">
          <label className="field"><span>Validation strategy</span><select value={validation} onChange={(event) => setValidation(event.target.value as typeof validation)}><option>None</option><option>K-Fold Cross-Validation</option></select></label>
          <div className="form-grid">
            <label className="field"><span>Random state</span><input type="number" min="0" value={randomState} onChange={(event) => setRandomState(Number(event.target.value))} /></label>
            {validation !== "None" && <label className="field"><span>Number of folds</span><input type="number" min="2" max="20" value={folds} onChange={(event) => setFolds(Number(event.target.value))} /></label>}
          </div>
          {validation !== "None" && <>
            <label className="check-field"><input type="checkbox" checked={shuffle} onChange={(event) => setShuffle(event.target.checked)} /><span>Shuffle folds</span></label>
            <label className="field"><span>Scoring metric</span><select value={metric} onChange={(event) => setMetric(event.target.value)}>{options.map((option) => <option key={option} value={option}>{option.toUpperCase()}</option>)}</select></label>
            <p className="field-help">Each fold fits its own preprocessing pipeline on its training rows.</p>
          </>}
        </Panel>
        <Panel title="Class imbalance handling">
          {workflow.problem_type === "classification" ? (
            <>
              <label className="field"><span>Oversampling</span><select value={sampling} onChange={(event) => setSampling(event.target.value as typeof sampling)}>{["Disabled", "SMOTE", "SMOTENC"].map((item) => <option key={item}>{item}</option>)}</select></label>
              <p className="field-help">SMOTE supports numeric features. Choose SMOTENC when selected features include categories.</p>
            </>
          ) : <p className="muted">Oversampling is available for classification only.</p>}
        </Panel>
        <Panel title="Training data overview">
          <MetricGrid items={[
            { label: "Training rows", value: workflow.split_summary?.train_rows.toLocaleString() ?? "—" },
            { label: "Protected test rows", value: workflow.split_summary?.test_rows.toLocaleString() ?? "—" },
            { label: "Features", value: workflow.selected_features.length },
            { label: "Models", value: workflow.selected_models.length },
          ]} />
        </Panel>
      </div>
      <div className="page-actions">
        <button className="button button-secondary" onClick={() => navigate("models")}>← Back to Models</button>
        <button className="button button-primary" onClick={() => void train()} disabled={busy || !workflow.selected_models.length}>Train Selected Models</button>
      </div>
      {Object.keys(results).length > 0 && (
        <div className="content-grid">
          {Object.entries(results).map(([name, result]) => (
            <Panel key={name} title={name}>
              <div className="result-heading">
                <span className={`badge ${result.status === "trained" ? "badge-green" : "badge-red"}`}>{result.status}</span>
                <span className="muted">{Number(result.training_time_seconds ?? 0).toFixed(2)} s</span>
              </div>
              {result.status === "failed" ? <Notice tone="error">{result.error ?? "Training failed."}</Notice> : <>
                <MetricGrid items={Object.entries(result.training_metrics ?? {}).map(([label, value]) => ({ label: label.toUpperCase(), value: Number(value).toFixed(4) }))} />
                {result.validation_metrics_available && result.cv_metrics && (
                  <div className="result-detail">
                    <strong>{result.cv_folds}-fold cross-validation</strong>
                    <DataTable rows={Object.entries(result.cv_metrics).map(([label, values]) => ({ metric: label, mean: values.mean, std: values.std }))} compact />
                  </div>
                )}
                {result.diagnostic && <Notice tone={result.diagnostic.status === "possible_overfitting" ? "warning" : "info"}>{result.diagnostic.message}</Notice>}
                <p className="field-help">Sampling: {result.sampling_method ?? "Disabled"}</p>
              </>}
            </Panel>
          ))}
        </div>
      )}
      <div className="page-actions">
        <span />
        <button className="button button-primary" onClick={() => navigate("tuning")} disabled={!workflow.trained_models.length}>Optional tuning →</button>
      </div>
    </div>
  );
}

function TuningPage({ workflow, request, action, navigate, busy }: PageProps) {
  const [modelName, setModelName] = useState(workflow.trained_models[0] ?? "");
  const [method, setMethod] = useState<"Grid Search" | "Random Search" | "Optuna">("Grid Search");
  const [folds, setFolds] = useState(3);
  const [randomState, setRandomState] = useState(42);
  const [budget, setBudget] = useState(20);
  const [space, setSpace] = useState<Record<string, unknown[]>>({});
  const [result, setResult] = useState<TuningResult | null>(null);

  useEffect(() => {
    if (!modelName) return;
    request<{ search_space: Record<string, unknown[]> }>(`/tuning/search-space?model_name=${encodeURIComponent(modelName)}`)
      .then((response) => setSpace(response.search_space))
      .catch(() => setSpace({}));
    request<TuningResult>(`/tuning/result?model_name=${encodeURIComponent(modelName)}`)
      .then(setResult)
      .catch(() => setResult(null));
  }, [request, modelName]);

  async function tune() {
    const response = await action<TuningResult>("/tuning", {
      model_name: modelName,
      method,
      cv_folds: Number(folds),
      random_state: Number(randomState),
      budget: method === "Grid Search" ? 20 : Number(budget),
    }, "Hyperparameter search completed.");
    if (response) setResult(response);
  }

  async function adopt() {
    const response = await action<{ model_name: string }>("/tuning/apply", { model_name: modelName }, "Best parameters adopted. The model is ready for evaluation.");
    if (response) setResult((current) => current);
  }

  const info = pageInfo.tuning;
  return (
    <div className="page-stack">
      <PageIntro eyebrow={info.step} title={info.title} description={info.description} />
      <Notice tone="info">Tuning uses training data and cross-validation only. The protected test set remains locked until Evaluation.</Notice>
      <div className="content-grid">
        <Panel title="Tuning configuration">
          <label className="field"><span>Model to tune</span><select value={modelName} onChange={(event) => setModelName(event.target.value)}>{workflow.trained_models.map((name) => <option key={name}>{name}</option>)}</select></label>
          <label className="field"><span>Tuning method</span><select value={method} onChange={(event) => setMethod(event.target.value as typeof method)}>{["Grid Search", "Random Search", "Optuna"].map((item) => <option key={item}>{item}</option>)}</select></label>
          <div className="form-grid">
            <label className="field"><span>CV folds</span><input type="number" min="2" max="20" value={folds} onChange={(event) => setFolds(Number(event.target.value))} /></label>
            <label className="field"><span>Random state</span><input type="number" min="0" value={randomState} onChange={(event) => setRandomState(Number(event.target.value))} /></label>
          </div>
          {method !== "Grid Search" && <label className="field"><span>{method === "Optuna" ? "Number of trials" : "Number of iterations"}</span><input type="number" min="1" max="200" value={budget} onChange={(event) => setBudget(Number(event.target.value))} /></label>}
        </Panel>
        <Panel title="Search space" description="Generated from the selected model's registry definition.">
          <DataTable rows={Object.entries(space).map(([parameter, values]) => ({ parameter, values: values.join(", ") }))} />
        </Panel>
      </div>
      <div className="page-actions">
        <button className="button button-secondary" onClick={() => navigate("training")}>← Back to Training</button>
        <button className="button button-primary" onClick={() => void tune()} disabled={busy || !modelName || !Object.keys(space).length}>Start hyperparameter tuning</button>
      </div>
      {result && (
        <div className="content-grid">
          <Panel title="Tuning results">
            <MetricGrid items={[
              { label: "Best CV score", value: result.best_score.toFixed(4) },
              { label: "Candidates / trials", value: result.candidate_count },
              { label: "Tuning time", value: `${result.tuning_time_seconds.toFixed(2)} s` },
              { label: "Method", value: result.method },
            ]} />
            <DataTable rows={Object.entries(result.best_params).map(([parameter, value]) => ({ parameter, best_value: value }))} compact />
          </Panel>
          <Panel title="Best pipeline">
            <p><strong>{modelName}</strong></p>
            <p className="muted">{result.cv_folds}-fold CV · {result.scoring}</p>
            <button className="button button-primary" onClick={() => void adopt()} disabled={busy}>Use best parameters</button>
          </Panel>
        </div>
      )}
      <div className="page-actions">
        <span />
        <button className="button button-primary" onClick={() => navigate("evaluation")} disabled={!workflow.trained_models.length}>Continue to Evaluation →</button>
      </div>
    </div>
  );
}

export function ModelWorkflowPage({ page, ...props }: PageProps & { page: "models" | "training" | "tuning" }) {
  switch (page) {
    case "models": return <ModelsPage {...props} />;
    case "training": return <TrainingPage {...props} />;
    case "tuning": return <TuningPage {...props} />;
  }
}
