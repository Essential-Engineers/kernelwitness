import { useEffect, useRef, useState } from "react";

export type Verdict = "PASS" | "FAIL" | "REJECTED" | null;

export interface Status { llm_ready: boolean; sandbox: boolean; sandbox_image: string; gpu: string | null; model: string }
export interface Op { name: string; title: string; task: string }
export interface Recording { id: string; label: string; op: string | null }
export interface RunRow { id: string; modified: number; ops: string[]; mode: string | null; verified: number; trials: number; running: boolean }
export interface AttemptRow {
  attempt: string; verdict: Verdict; dev: [number, number] | null; acceptance: [number, number] | null;
  naive_check_pass: boolean | null; codes: string[];
}
export interface Decision { time: string; attempt: string; decision: "approve" | "reject" | "revise"; note: string; export?: string[]; new_trial?: string }
export interface RunDetail {
  id: string; running: boolean; writable: boolean; mode: string | null; model: string | null; sandbox: string | null;
  acceptance_seed: number | string | null; hints: string[];
  model_calls: { calls: number; tokens_in: number; tokens_out: number; retries: number; cost_usd_list_price: number };
  attempts: Record<string, Record<string, AttemptRow[]>>;
  trials: Record<string, Record<string, { status: string; hint?: string }>>;
  decisions: Decision[]; log: string; exports: string[];
}
export type Pattern = Record<string, Record<string, string>>;
export interface TimingConfig {
  shape: { M: number; N: number }; dtype: string; layout: string; correct: boolean;
  speedup: Record<string, number>;
  variants: Record<string, { median_ms: number; gbps?: number; pct_peak?: number }>;
}
export interface Witness {
  op: string; verdict: Verdict; candidate_sha256: string | null; label: string;
  generator: { model: string; attempt: string; trial: string; calls_in_trial: number; tokens_in: number; tokens_out: number; cost_usd_list_price: number; retries: number };
  correctness: { dev: { total: number; passed: number } | null; acceptance: { total: number; passed: number } | null };
  acceptance_seed: number | null; naive_check_pass: boolean | null;
  verifier: string; draws: number; acceptance_draws: { draw: number; seed: number; verdict: string; passed: number | null; total: number | null }[];
  integrity: { check: string; ok: boolean; code: string }[];
  reasons: { code: string; msg: string }[];
  timing: { valid: boolean; gpu_condition: string; configs: TimingConfig[] } | null;
  environment: { gpu: string; torch: string; sandbox: string };
  replay: string;
}
export interface AttemptDetail {
  run: string; op: string; trial: string; attempt: string; witness: Witness;
  pattern: { dev: Pattern | null; acceptance: Pattern | null; targeted: Pattern | null };
  examples: { dtype: string; dist: string; layout: string; dims: Record<string, number>; why: string }[];
  acceptance_examples_hidden: boolean;
  dynamic_tests: Record<string, string> | null;
  benchmark_style_checks: { kernelbench_style?: boolean; kbv_style?: boolean } | null;
  source: string | null; audit_seconds: number | null;
}

export class ApiError extends Error {}

export async function api<T>(path: string, body?: unknown): Promise<T> {
  const r = await fetch(path, body === undefined ? undefined : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  const data = await r.json().catch(() => ({ error: `The server answered ${r.status} without details.` }));
  if (!r.ok) throw new ApiError(data.error ?? `The server answered ${r.status}.`);
  return data as T;
}

/** Fetch `path` now and every `everyMs` (when given); `null` path pauses. */
export function usePoll<T>(path: string | null, everyMs?: number): { data: T | null; error: string | null; reload: () => void } {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [tick, setTick] = useState(0);
  const current = useRef(path);
  current.current = path;
  useEffect(() => {
    if (!path) { setData(null); return; }
    let alive = true;
    const load = () => api<T>(path)
      .then((d) => { if (alive && current.current === path) { setData(d); setError(null); } })
      .catch((e) => { if (alive) setError(String(e.message ?? e)); });
    load();
    const id = everyMs ? window.setInterval(load, everyMs) : undefined;
    return () => { alive = false; if (id) window.clearInterval(id); };
  }, [path, everyMs, tick]);
  return { data, error, reload: () => setTick((t) => t + 1) };
}
