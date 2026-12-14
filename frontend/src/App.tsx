import { useCallback, useEffect, useMemo, useState } from "react";

import { apiRequest, getErrorMessage, jsonBody } from "./lib/api";
import { DatasetWorkflowPage } from "./features/dataset-eda/dataset-pages";
import { ModelWorkflowPage } from "./features/models/model-pages";
import { FinalWorkflowPage } from "./features/workflow/final-pages";
import { LoadingState, Notice } from "./shared/components";
import type { PageProps } from "./shared/page-types";
import type { PageId, Workflow } from "./shared/types";

const pages: Array<{ id: PageId; label: string; icon: string }> = [
  { id: "dataset", label: "Dataset", icon: "▦" },
  { id: "eda", label: "EDA", icon: "◉" },
  { id: "train_test_split", label: "Train / Test Split", icon: "⇄" },
  { id: "preprocessing", label: "Preprocessing", icon: "⌘" },
  { id: "models", label: "Models", icon: "◇" },
  { id: "training", label: "Training", icon: "▶" },
  { id: "tuning", label: "Tuning", icon: "✳" },
  { id: "evaluation", label: "Evaluation", icon: "▥" },
  { id: "mlflow", label: "MLflow", icon: "⌁" },
  { id: "prediction", label: "Prediction", icon: "⌖" },
];

function canNavigate(page: PageId, workflow: Workflow): boolean {
  switch (page) {
    case "dataset": return true;
    case "eda":
    case "train_test_split": return Boolean(workflow.dataset_valid && workflow.target_column && workflow.problem_type);
    case "preprocessing": return workflow.split_completed;
    case "models": return workflow.preprocessing_applied && workflow.selected_features.length > 0;
    case "training": return workflow.split_completed && workflow.preprocessing_applied && workflow.selected_models.length > 0;
    case "tuning": return workflow.trained_models.length > 0;
    case "evaluation": return workflow.split_completed && workflow.trained_models.length > 0;
    case "mlflow": return workflow.completed.evaluation;
    case "prediction": return Boolean(workflow.final_model_name && workflow.completed.evaluation);
  }
}

function App() {
  const [sessionId, setSessionId] = useState("");
  const [workflow, setWorkflow] = useState<Workflow | null>(null);
  const [page, setPage] = useState<PageId>(() => {
    const saved = sessionStorage.getItem("genericml-page");
    return pages.some((item) => item.id === saved) ? saved as PageId : "dataset";
  });
  const [busy, setBusy] = useState(false);
  const [initializing, setInitializing] = useState(true);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [menuOpen, setMenuOpen] = useState(false);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);

  useEffect(() => {
    let active = true;
    async function initialize() {
      let id = sessionStorage.getItem("genericml-session") ?? "";
      let state: Workflow | null = null;
      if (id) {
        try {
          state = await apiRequest<Workflow>(id, "/session");
        } catch {
          sessionStorage.removeItem("genericml-session");
          sessionStorage.setItem("genericml-page", "dataset");
          if (active) setPage("dataset");
          id = "";
        }
      }
      if (!id) {
        const response = await fetch("/api/sessions", { method: "POST" });
        if (!response.ok) throw new Error("Unable to start a GenericML session.");
        const created = await response.json() as { sessionId: string; workflow: Workflow };
        id = created.sessionId;
        state = created.workflow;
        sessionStorage.setItem("genericml-session", id);
      }
      if (active) {
        setSessionId(id);
        setWorkflow(state);
        setInitializing(false);
      }
    }
    initialize().catch((reason: unknown) => {
      if (active) {
        setError(getErrorMessage(reason));
        setInitializing(false);
      }
    });
    return () => { active = false; };
  }, []);

  const request = useCallback(async <T,>(path: string, init?: RequestInit): Promise<T> => {
    try {
      return await apiRequest<T>(sessionId, path, init);
    } catch (reason) {
      setError(getErrorMessage(reason));
      throw reason;
    }
  }, [sessionId]);

  const refresh = useCallback(async () => {
    if (!sessionId) return;
    const state = await apiRequest<Workflow>(sessionId, "/session");
    setWorkflow(state);
  }, [sessionId]);

  const action = useCallback(async <T,>(
    path: string,
    body?: unknown,
    successMessage?: string,
  ): Promise<T | null> => {
    setBusy(true);
    setError("");
    setNotice("");
    try {
      const init = body instanceof FormData
        ? { method: "POST", body }
        : jsonBody(body ?? {});
      const result = await apiRequest<T>(sessionId, path, init);
      await refresh();
      if (successMessage) setNotice(successMessage);
      return result;
    } catch (reason) {
      setError(getErrorMessage(reason));
      return null;
    } finally {
      setBusy(false);
    }
  }, [sessionId, refresh]);

  const navigate = useCallback((next: PageId) => {
    if (!workflow || !canNavigate(next, workflow)) {
      setNotice("Complete the required workflow stages before continuing.");
      return;
    }
    setPage(next);
    setMenuOpen(false);
    setError("");
    sessionStorage.setItem("genericml-page", next);
  }, [workflow]);

  async function resetWorkflow() {
    if (!sessionId) return;
    setBusy(true);
    setError("");
    setNotice("");
    try {
      const state = await apiRequest<Workflow>(sessionId, "/session", { method: "DELETE" });
      setWorkflow(state);
      setPage("dataset");
      sessionStorage.setItem("genericml-page", "dataset");
      setNotice("Workflow reset. Upload a dataset to begin.");
    } catch (reason) {
      setError(getErrorMessage(reason));
    } finally {
      setBusy(false);
    }
  }

  const sharedProps = useMemo<PageProps | null>(() => {
    if (!workflow) return null;
    return { workflow, request, action, refresh, navigate, busy };
  }, [workflow, request, action, refresh, navigate, busy]);

  if (initializing || !workflow || !sharedProps) {
    return <LoadingState label={error || "Starting GenericML Studio…"} />;
  }

  const current = pages.find((item) => item.id === page) ?? pages[0];
  const shellPageClass = page === "dataset" ? "app-shell-dataset" : page === "eda" ? "app-shell-eda" : page === "preprocessing" ? "app-shell-preprocessing" : "";
  return (
    <div className={`app-shell ${shellPageClass} ${sidebarCollapsed ? "sidebar-collapsed" : ""}`}>
      {menuOpen && <button className="sidebar-backdrop" aria-label="Close navigation" onClick={() => setMenuOpen(false)} />}
      <aside id="app-sidebar" className={`sidebar ${menuOpen ? "sidebar-open" : ""}`}>
        <div className="brand">
          <div className="brand-mark">G</div>
          <div><strong>GenericML</strong><span>STUDIO</span></div>
        </div>
        <p className="sidebar-subtitle">Interactive end-to-end<br />machine learning workspace</p>
        <div className="sidebar-section">WORKFLOW <span>10 STAGES</span></div>
        <nav className="sidebar-nav" aria-label="Workflow pages">
          {pages.map((item, index) => {
            const active = page === item.id;
            const complete = workflow.completed[item.id];
            const enabled = canNavigate(item.id, workflow);
            return (
              <button
                className={`nav-item ${active ? "nav-active" : ""} ${complete && !active ? "nav-complete" : ""}`}
                key={item.id}
                onClick={() => navigate(item.id)}
                disabled={!enabled || busy}
                title={!enabled ? "Complete the required stages first" : item.label}
              >
                <span className="nav-icon">{complete && !active ? "✓" : item.icon}</span>
                <span className="nav-index">{String(index + 1).padStart(2, "0")}</span>
                <span className="nav-label">{item.label}</span>
                {active && <span className="nav-active-mark" />}
              </button>
            );
          })}
        </nav>
        <div className="sidebar-footer">
          <div className="session-card">
            <span className="session-heading">SESSION INFO</span>
            <strong>{workflow.dataset_name ?? "No dataset loaded"}</strong>
            <small>
              {workflow.dataset_valid
                ? `${workflow.target_column ?? "Target pending"} · ${workflow.dataset_summary?.rows.toLocaleString()} rows`
                : "Upload a CSV file to begin."}
            </small>
          </div>
          <button className="reset-button" onClick={() => void resetWorkflow()} disabled={busy}>↻ <span>Reset workflow</span></button>
        </div>
      </aside>

      <main className="main-shell">
        <header className="topbar">
          <button
            className="desktop-sidebar-toggle"
            onClick={() => setSidebarCollapsed((collapsed) => !collapsed)}
            aria-label={sidebarCollapsed ? "Show navigation" : "Hide navigation"}
            aria-expanded={!sidebarCollapsed}
            aria-controls="app-sidebar"
          >
            ☰
          </button>
          <button
            className="mobile-menu-button"
            onClick={() => setMenuOpen((open) => !open)}
            aria-label={menuOpen ? "Close navigation" : "Open navigation"}
            aria-expanded={menuOpen}
            aria-controls="app-sidebar"
          >
            {menuOpen ? "×" : "☰"}
          </button>
          <div className="topbar-brand"><span className="topbar-logo">G</span><strong>GenericML Studio</strong><span className="topbar-divider" /> <span className="topbar-caption">ML WORKSPACE</span></div>
          <div className="topbar-right"><span className="live-dot" /> Local workspace <span className="topbar-separator">·</span> v1.0</div>
        </header>
        <div className="main-content">
          <section className="workflow-progress" aria-label="Workflow progress">
            {pages.map((item, index) => {
              const active = page === item.id;
              const complete = workflow.completed[item.id];
              return (
                <button
                  key={item.id}
                  className={`progress-step ${active ? "progress-active" : ""} ${complete && !active ? "progress-complete" : ""}`}
                  onClick={() => navigate(item.id)}
                  disabled={!canNavigate(item.id, workflow) || busy}
                  title={item.label}
                >
                  <span className="progress-marker">{complete && !active ? "✓" : index + 1}</span>
                  <span className="progress-label">{item.label}</span>
                </button>
              );
            })}
          </section>
          <div className="page-context">
            <span className="context-icon">{current.icon}</span>
            <span>{workflow.dataset_name ?? "No active dataset"}</span>
            {workflow.problem_type && <><span className="context-divider" /><span>{workflow.problem_type}</span></>}
          </div>
          {error && <Notice tone="error"><span>{error}</span><button className="notice-dismiss" onClick={() => setError("")} aria-label="Dismiss error">×</button></Notice>}
          {notice && <Notice tone="success"><span>{notice}</span><button className="notice-dismiss" onClick={() => setNotice("")} aria-label="Dismiss notification">×</button></Notice>}
          {busy && <div className="busy-indicator"><span className="spinner" /> Processing request…</div>}
          <div className="page-content">
            {(page === "dataset" || page === "eda" || page === "train_test_split" || page === "preprocessing")
              && <DatasetWorkflowPage {...sharedProps} page={page} />}
            {(page === "models" || page === "training" || page === "tuning")
              && <ModelWorkflowPage {...sharedProps} page={page} />}
            {(page === "evaluation" || page === "mlflow" || page === "prediction")
              && <FinalWorkflowPage {...sharedProps} page={page} />}
          </div>
        </div>
      </main>
    </div>
  );
}

export default App;
