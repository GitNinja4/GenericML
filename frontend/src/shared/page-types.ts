import type { DatasetPayload, PageId, Workflow } from "./types";

export interface PageProps {
  workflow: Workflow;
  request: <T>(path: string, init?: RequestInit) => Promise<T>;
  action: <T>(path: string, body?: unknown, successMessage?: string) => Promise<T | null>;
  refresh: () => Promise<void>;
  navigate: (page: PageId) => void;
  busy: boolean;
}

export type DatasetAction = <T>(
  path: string,
  body?: unknown,
  successMessage?: string,
) => Promise<T | null>;

export type DatasetRequest = <T>(path: string, init?: RequestInit) => Promise<T>;

export type LoadedDataset = DatasetPayload;
