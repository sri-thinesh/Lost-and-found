import type { AppBackendState, ReportKind } from "../types/lostFound";

export async function fetchBackendState(): Promise<AppBackendState> {
  const res = await fetch("/api/state");
  if (!res.ok) {
    throw new Error(`Failed to fetch state (${res.status})`);
  }
  return res.json();
}

export async function submitReportsToBackend(
  items: { kind: ReportKind; sentence: string }[]
): Promise<AppBackendState> {
  const res = await fetch("/api/reports", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ items }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.error || `Submit failed (${res.status})`);
  }
  return res.json();
}
