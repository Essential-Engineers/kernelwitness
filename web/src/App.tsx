import { useEffect, useRef, useState } from "react";
import { Button, Disclosure, DisclosurePanel, Heading, ListBox, ListBoxItem, Switch } from "react-aria-components";
import { usePoll, type AttemptDetail, type Op, type Recording, type RunDetail, type RunRow, type Status } from "./api";
import { Certificate, verdictClass } from "./Certificate";

const CHIP_WORD: Record<string, string> = { PASS: "Verified", FAIL: "Failed", REJECTED: "Rejected" };
import { DecisionBar } from "./DecisionBar";
import { NewRun } from "./NewRun";

function ago(t: number) {
  const s = Date.now() / 1000 - t;
  if (s < 90) return "just now";
  if (s < 3600) return `${Math.round(s / 60)} min ago`;
  if (s < 86400) return `${Math.round(s / 3600)} h ago`;
  return new Date(t * 1000).toLocaleDateString("en-GB", { day: "numeric", month: "short" });
}

function StatusLine({ s }: { s: Status | null }) {
  if (!s) return null;
  return (
    <ul className="status" aria-label="Bench status">
      <li className={s.gpu ? "ok" : "bad"}>{s.gpu ?? "No GPU found"}</li>
      <li className={s.sandbox ? "ok" : "bad"}>{s.sandbox ? "Sandbox ready" : `Sandbox image ${s.sandbox_image} missing`}</li>
      <li className={s.llm_ready ? "ok" : "warn"}>{s.llm_ready ? s.model : "No model configured: replay only"}</li>
    </ul>
  );
}

function AttemptSequence({ trials, statuses, selected, onSelect }: {
  trials: Record<string, RunDetail["attempts"][string][string]>; statuses: Record<string, { status: string }>;
  selected: string | null; onSelect: (k: string) => void;
}) {
  return (
    <div className="sequence">
      {Object.entries(trials).map(([t, atts]) => (
        <div key={t} className="trial">
          <span className="trial-label">Trial {Number(t.slice(1)) + 1}</span>
          <ol aria-label={`Attempts in trial ${Number(t.slice(1)) + 1}`}>
            {atts.map((a) => {
              const key = `${t}/${a.attempt}`;
              return (
                <li key={key}>
                  <Button className={`attempt ${verdictClass(a.verdict)}`} aria-current={selected === key ? "true" : undefined}
                    onPress={() => onSelect(key)}>
                    <span className="a-n">Attempt {Number(a.attempt.slice(1)) + 1}</span>
                    <span className="a-v">{CHIP_WORD[a.verdict ?? ""] ?? "Auditing"}</span>
                    <span className="a-c">{a.acceptance ? `${a.acceptance[0]}/${a.acceptance[1]} held-out` : a.dev ? `${a.dev[0]}/${a.dev[1]} dev` : "not run"}</span>
                  </Button>
                </li>
              );
            })}
          </ol>
          {statuses[t]?.status && statuses[t].status !== "verified" && <span className="trial-end">{statuses[t].status.replace("_", " ")}</span>}
        </div>
      ))}
    </div>
  );
}

function readHash(): Record<string, string> {
  return Object.fromEntries(new URLSearchParams(window.location.hash.slice(1)));
}
function writeHash(h: Record<string, string | null>) {
  const p = new URLSearchParams(Object.entries(h).filter(([, v]) => v) as [string, string][]);
  window.history.replaceState(null, "", `#${p}`);
}

function RunView({ id }: { id: string }) {
  const [poll, setPoll] = useState(2000);
  const run = usePoll<RunDetail>(`/api/runs/${id}`, poll);
  const [op, setOp] = useState<string | null>(() => readHash().op ?? null);
  const [pick, setPick] = useState<string | null>(() => readHash().a ?? null);
  const first = useRef(true);
  useEffect(() => { if (first.current) { first.current = false; return; } setOp(null); setPick(null); }, [id]);
  useEffect(() => { if (run.data) setPoll(run.data.running ? 2000 : 20000); }, [run.data?.running]);

  const d = run.data;
  const ops = d ? Object.keys(d.attempts) : [];
  const curOp = op && ops.includes(op) ? op : ops[0] ?? null;
  const trials = d && curOp ? d.attempts[curOp] : {};
  const flat = Object.entries(trials).flatMap(([t, as]) => as.map((a) => `${t}/${a.attempt}`));
  const sel = pick && flat.includes(pick) ? pick : flat.at(-1) ?? null;
  const [t, a] = sel ? sel.split("/") : [null, null];
  useEffect(() => { writeHash({ run: id, op: curOp, a: pick }); }, [id, curOp, pick]);
  const det = usePoll<AttemptDetail>(curOp && t && a ? `/api/runs/${id}/${curOp}/${t}/${a}` : null);
  const lastDecision = d?.decisions.length;
  useEffect(() => { det.reload(); }, [lastDecision]);

  if (run.error) return <p className="error" role="alert">{run.error}</p>;
  if (!d) return <p className="note pad">Loading run.</p>;
  return (
    <div className="run">
      <header className="run-head">
        <div className="run-title">
          <h1>{curOp ?? "Waiting for the first attempt"}</h1>
          <p className="dim">{d.id}{d.mode ? `, ${d.mode === "replay" ? "replayed recording" : `live, ${d.model ?? "model"}`}` : ""}</p>
          {d.running && <span className="live">Running</span>}
        </div>
        <dl className="spend">
          <div><dt>Model calls</dt><dd>{d.model_calls.calls}</dd></div>
          <div><dt>Tokens</dt><dd>{(d.model_calls.tokens_in + d.model_calls.tokens_out).toLocaleString("en-US")}</dd></div>
          <div><dt>Retries</dt><dd>{d.model_calls.retries}</dd></div>
        </dl>
      </header>
      {ops.length > 1 && (
        <ListBox aria-label="Op" orientation="horizontal" layout="grid" selectionMode="single" className="op-pick"
          selectedKeys={curOp ? [curOp] : []} onSelectionChange={(k) => { const v = [...(k as Set<string>)][0]; if (v) { setOp(v); setPick(null); } }}>
          {ops.map((o) => <ListBoxItem key={o} id={o}>{o}</ListBoxItem>)}
        </ListBox>
      )}
      {curOp && <AttemptSequence trials={trials} statuses={d.trials[curOp] ?? {}} selected={sel} onSelect={setPick} />}
      {d.running && flat.length === 0 && <p className="note pad">The model is writing the first kernel. Each attempt appears here once its audit finishes.</p>}
      {det.error && <p className="error" role="alert">Could not load this attempt: {det.error}</p>}
      {det.data && det.data.op === curOp && sel === `${det.data.trial}/${det.data.attempt}` && (
        <>
          <Certificate d={det.data} />
          {d.writable ? (
            <DecisionBar run={id} op={curOp} trial={det.data.trial} attempt={det.data.attempt} verdict={det.data.witness.verdict}
              decisions={d.decisions} onDecided={run.reload} />
          ) : <p className="readonly">Evaluation run: read-only, because its results are published evidence. Start a new run to approve or revise.</p>}
        </>
      )}
      {d.log && (
        <Disclosure className="disc runlog">
          <Heading level={3}><Button slot="trigger">Run log</Button></Heading>
          <DisclosurePanel><pre><code>{d.log}</code></pre></DisclosurePanel>
        </Disclosure>
      )}
    </div>
  );
}

export default function App() {
  const [all, setAll] = useState(() => !!readHash().run && !/^ui-/.test(readHash().run));
  const status = usePoll<Status>("/api/status", 60000);
  const ops = usePoll<Op[]>("/api/ops");
  const recs = usePoll<Recording[]>("/api/recordings", 60000);
  const runs = usePoll<RunRow[]>(`/api/runs${all ? "?all=1" : ""}`, 5000);
  const [sel, setSel] = useState<string | null>(() => readHash().run ?? null);
  const current = sel ?? runs.data?.[0]?.id ?? null;

  return (
    <div className="app">
      <header className="top">
        <span className="mark"><span className="mark-sq" aria-hidden="true" />KernelWitness</span>
        <StatusLine s={status.data} />
        <NewRun ops={ops.data ?? []} recs={recs.data ?? []} status={status.data}
          onStarted={(id) => { setSel(id); runs.reload(); }} />
      </header>
      <nav className="rail" aria-label="Runs">
        <div className="rail-h"><h2>Runs</h2>{runs.data && <span className="dim">{runs.data.length}</span>}</div>
        <Switch isSelected={all} onChange={setAll} className="switch"><span className="track" aria-hidden="true" />Include evaluation runs</Switch>
        {runs.data && runs.data.length > 0 ? (
          <ListBox aria-label="Runs" selectionMode="single" selectedKeys={current ? [current] : []} className="runs"
            onSelectionChange={(k) => { const v = [...(k as Set<string>)][0]; if (v) setSel(v); }}>
            {runs.data.map((r) => (
              <ListBoxItem key={r.id} id={r.id} textValue={r.id}>
                <span className="r-op">{r.ops.length > 2 ? `${r.ops.length} ops` : r.ops.join(", ") || "starting"}</span>
                <span className="r-meta">{r.running ? "Running" : `${r.verified} of ${r.trials} verified`}, {ago(r.modified)}</span>
                <span className="r-id">{r.id}</span>
              </ListBoxItem>
            ))}
          </ListBox>
        ) : <p className="note">No runs yet. Start one with New run: ask the configured model for any op, or replay an earlier recording.</p>}
      </nav>
      <main className="main">
        {current ? <RunView id={current} /> : (
          <div className="empty">
            <h1>Nothing audited yet</h1>
            <p>Start a run to watch the model write a kernel and the audit decide whether to trust it. Without a configured model, replay a recording from an earlier run.</p>
          </div>
        )}
      </main>
    </div>
  );
}
