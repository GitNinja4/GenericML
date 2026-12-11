import type { ReactNode } from "react";

import type { Row } from "./types";

export function Panel({
  title,
  description,
  children,
  className = "",
}: {
  title: string;
  description?: string;
  children: ReactNode;
  className?: string;
}) {
  return (
    <section className={`panel ${className}`}>
      <div className="panel-heading">
        <div>
          <h2>{title}</h2>
          {description && <p>{description}</p>}
        </div>
      </div>
      {children}
    </section>
  );
}

export function PageIntro({
  eyebrow,
  title,
  description,
}: {
  eyebrow: string;
  title: string;
  description: string;
}) {
  return (
    <div className="page-intro">
      <span className="eyebrow">{eyebrow}</span>
      <h1>{title}</h1>
      <p>{description}</p>
    </div>
  );
}

export function MetricGrid({
  items,
}: {
  items: Array<{ label: string; value: string | number; detail?: string }>;
}) {
  return (
    <div className="metric-grid">
      {items.map((item) => (
        <div className="metric-card" key={item.label}>
          <span>{item.label}</span>
          <strong>{item.value}</strong>
          {item.detail && <small>{item.detail}</small>}
        </div>
      ))}
    </div>
  );
}

function displayValue(value: unknown): string {
  if (value === null || value === undefined) return "—";
  if (typeof value === "number") {
    return Number.isInteger(value) ? value.toLocaleString() : value.toLocaleString(undefined, { maximumFractionDigits: 4 });
  }
  if (typeof value === "boolean") return value ? "Yes" : "No";
  if (typeof value === "object") return JSON.stringify(value);
  return String(value);
}

export function DataTable({
  rows,
  emptyText = "No data to display.",
  compact = false,
}: {
  rows: Row[];
  emptyText?: string;
  compact?: boolean;
}) {
  if (!rows.length) return <div className="empty-table">{emptyText}</div>;
  const columns = Object.keys(rows[0]);
  return (
    <div className={`table-scroll ${compact ? "table-compact" : ""}`}>
      <table>
        <thead>
          <tr>{columns.map((column) => <th key={column}>{column.replaceAll("_", " ")}</th>)}</tr>
        </thead>
        <tbody>
          {rows.map((row, index) => (
            <tr key={index}>
              {columns.map((column) => <td key={column}>{displayValue(row[column])}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function BarList({
  rows,
  labelKey,
  valueKey,
}: {
  rows: Row[];
  labelKey: string;
  valueKey: string;
}) {
  const visible = rows.slice(0, 10);
  const max = Math.max(1, ...visible.map((row) => Number(row[valueKey] ?? 0)));
  if (!visible.length) return <p className="muted">No values to chart.</p>;
  return (
    <div className="bar-list">
      {visible.map((row, index) => {
        const value = Number(row[valueKey] ?? 0);
        return (
          <div className="bar-row" key={`${String(row[labelKey])}-${index}`}>
            <span className="bar-label" title={displayValue(row[labelKey])}>{displayValue(row[labelKey])}</span>
            <div className="bar-track"><span style={{ width: `${(value / max) * 100}%` }} /></div>
            <strong>{displayValue(value)}</strong>
          </div>
        );
      })}
    </div>
  );
}

export function Notice({
  tone,
  children,
}: {
  tone: "info" | "success" | "warning" | "error";
  children: ReactNode;
}) {
  return <div className={`notice notice-${tone}`}>{children}</div>;
}

export function LoadingState({ label = "Loading workflow..." }: { label?: string }) {
  return <div className="loading-state"><span className="spinner" />{label}</div>;
}

export function formatFileSize(bytes: number | null): string {
  if (!bytes) return "—";
  return bytes >= 1024 * 1024
    ? `${(bytes / (1024 * 1024)).toFixed(1)} MB`
    : `${(bytes / 1024).toFixed(1)} KB`;
}
