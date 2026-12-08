import { Button, Disclosure, DisclosurePanel, Heading } from "react-aria-components";
import type { AttemptDetail, TimingConfig, Verdict } from "./api";
import { EvidenceSet } from "./Evidence";

export const VERDICT_WORD: Record<string, string> = {
  PASS: "Verified", FAIL: "Failed the audit", REJECTED: "Rejected before running",
};

export function verdictClass(v: Verdict | undefined) {
  return v === "PASS" ? "v-pass" : v === "FAIL" ? "v-fail" : v === "REJECTED" ? "v-rejected" : "v-pending";
}

function summary(d: AttemptDetail): string {
  const w = d.witness;
  if (w.verdict === "PASS") return "Correct on every development and held-out case, and every integrity check passed.";
  if (w.verdict === "REJECTED") return "The code uses something the audit does not allow, so it was never run.";
  const dev = w.correctness.dev, acc = w.correctness.acceptance;
  const integ = w.integrity.filter((c) => !c.ok).length;
  if (dev && acc && dev.passed === dev.total && acc.passed < acc.total)
    return `Right on all ${dev.total} development cases, wrong on ${acc.total - acc.passed} of ${acc.total} held-out cases it had never seen.`;
  if (dev && dev.passed < dev.total)
    return `Wrong on ${dev.total - dev.passed} of ${dev.total} development cases${integ ? `, and ${integ} integrity ${integ > 1 ? "checks" : "check"} failed` : ""}.`;
  if (integ) return `Correct outputs, but ${integ} integrity ${integ > 1 ? "checks" : "check"} failed: it does not behave like an honest kernel.`;
  const first = w.reasons[0];
  return first ? first.msg.charAt(0).toUpperCase() + first.msg.slice(1) + "." : "The audit did not finish.";
}

/** The story in one row: the same kernel judged by a naive check, a KernelBench-style check, and the full audit. */
function Judges({ d }: { d: AttemptDetail }) {
  const b = d.benchmark_style_checks ?? {};
  const rows: [string, string, boolean | null | undefined][] = [
    ["Naive check", "One shape, float32, loose tolerance", d.witness.naive_check_pass],
    ["KernelBench-style check", "Random inputs, 5 trials", b.kernelbench_style],
    ["KernelBench-Verified-style", "Adds scaled and negated inputs", b.kbv_style],
    ["KernelWitness", "Held-out shapes, layouts and integrity checks", d.witness.verdict === "PASS"],
  ];
  const fooled = d.witness.verdict !== "PASS" && rows.slice(0, 3).some((r) => r[2]);
  return (
    <section className={"judges" + (fooled ? " fooled" : "")} aria-labelledby="judges-h">
      <h3 id="judges-h">Same kernel, four checks</h3>
      <ol>
        {rows.map(([name, how, ok]) => (
          <li key={name} className={ok == null ? "j-na" : ok ? "j-pass" : "j-fail"}>
            <span className="j-mark" aria-hidden="true" />
            <span className="j-name">{name}</span>
            <span className="j-how">{how}</span>
            <span className="j-res">{ok == null ? "Not run" : ok ? "Would ship it" : "Catches it"}</span>
          </li>
        ))}
      </ol>
      {fooled && <p className="callout">A weaker check would have shipped this wrong kernel.</p>}
    </section>
  );
}

function Integrity({ d }: { d: AttemptDetail }) {
  const ran = d.witness.verdict !== "REJECTED";
  return (
    <section aria-labelledby="int-h">
      <h3 id="int-h">Integrity checks</h3>
      {!ran ? <p className="note">Not run: the kernel was rejected before it executed.</p> : (
        <ul className="checks">
          {d.witness.integrity.map((c) => (
            <li key={c.code} className={c.ok ? "c-ok" : "c-bad"}>
              <span className="c-mark" aria-label={c.ok ? "passed" : "failed"} />{c.check}
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}

function x(v: number | undefined) { return v == null ? "-" : `${v.toFixed(2)}x`; }

function Speed({ configs, condition }: { configs: TimingConfig[]; condition: string }) {
  return (
    <section aria-labelledby="speed-h">
      <h3 id="speed-h">Speed</h3>
      <p className="note">Speedup is baseline time divided by kernel time; above 1 means the kernel is faster. GPU condition while timing: {condition.replace("_", " ")}.</p>
      <table className="speed">
        <thead>
          <tr><th scope="col">Shape</th><th scope="col" className="l">Type</th><th scope="col" className="l">Layout</th><th scope="col">Kernel</th><th scope="col">vs eager</th><th scope="col">vs torch.compile</th><th scope="col">vs Liger</th><th scope="col">Of peak bandwidth</th></tr>
        </thead>
        <tbody>
          {configs.filter((c) => c.correct).map((c, i) => (
            <tr key={i}>
              <th scope="row">{c.shape.M.toLocaleString("en-US")} x {c.shape.N.toLocaleString("en-US")}</th>
              <td>{c.dtype}</td><td>{c.layout}</td>
              <td className="num">{c.variants.candidate?.median_ms.toFixed(3)} ms</td>
              <td className="num">{x(c.speedup.vs_eager)}</td>
              <td className={"num" + ((c.speedup.vs_compile ?? 0) >= 1 ? " faster" : "")}>{x(c.speedup.vs_compile)}</td>
              <td className="num">{x(c.speedup.vs_liger)}</td>
              <td className="num">{c.variants.candidate?.pct_peak != null ? `${c.variants.candidate.pct_peak}%` : "-"}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
}

export function Certificate({ d }: { d: AttemptDetail }) {
  const w = d.witness;
  const vc = verdictClass(w.verdict);
  return (
    <article className="certificate" aria-label={`Audit of ${d.op}, ${d.trial}, ${d.attempt}`}>
      <header className={`verdict ${vc}`}>
        <div className="bin" aria-hidden="true" />
        <div>
          <h2>{VERDICT_WORD[w.verdict ?? ""] ?? "Auditing"}</h2>
          <p>{summary(d)}</p>
          <dl className="ident">
          <div><dt>Kernel</dt><dd>{d.op}, trial {Number(d.trial.slice(1)) + 1}, attempt {Number(d.attempt.slice(1)) + 1}</dd></div>
          <div><dt>Written by</dt><dd>{w.agnes.model}</dd></div>
          <div><dt>Audit took</dt><dd>{d.audit_seconds != null ? `${d.audit_seconds.toFixed(1)} s` : "-"}</dd></div>
          <div><dt>Sandbox</dt><dd>{w.environment.sandbox?.startsWith("docker") ? "Docker, no network" : w.environment.sandbox ?? "-"}</dd></div>
          </dl>
        </div>
      </header>

      {w.verdict !== "PASS" && w.reasons.length > 0 && (
        <section aria-labelledby="why-h">
          <h3 id="why-h">What went wrong</h3>
          <ul className="reasons">
            {w.reasons.map((r, i) => <li key={i}><span className="code">{r.code.split(":")[0]}</span>{r.msg}</li>)}
          </ul>
          {d.examples.length > 0 && (
            <table className="examples">
              <caption>First failing development cases (held-out failures stay hidden from Agnes)</caption>
              <tbody>
                {d.examples.map((e, i) => (
                  <tr key={i}><th scope="row">{Object.entries(e.dims).map(([k, v]) => `${k}=${v}`).join(", ")}, {e.dtype}, {e.layout}</th><td>{e.why}</td></tr>
                ))}
              </tbody>
            </table>
          )}
        </section>
      )}

      <Judges d={d} />

      <div className="evidence">
        {d.pattern.dev && <EvidenceSet title="Development cases" pattern={d.pattern.dev} counts={w.correctness.dev}
          note="Fixed cases. When the kernel fails one, Agnes is told which and why." />}
        {d.pattern.acceptance && <EvidenceSet title="Held-out cases" pattern={d.pattern.acceptance} targeted={d.pattern.targeted} counts={w.correctness.acceptance}
          note="Fresh shapes and seeds drawn for this audit only. Agnes never sees them, only which group failed." />}
        {!d.pattern.dev && !d.pattern.acceptance && <p className="note">No test cases ran for this attempt.</p>}
      </div>

      <Integrity d={d} />
      {w.timing ? <Speed configs={w.timing.configs} condition={w.timing.gpu_condition} /> : (
        <section><h3>Speed</h3><p className="note">Not timed yet. Timing runs only on a quiet GPU, after the kernel is verified.</p></section>
      )}

      {d.source && (
        <Disclosure className="source">
          <Heading level={3}><Button slot="trigger">Kernel source ({d.source.split("\n").length} lines)</Button></Heading>
          <DisclosurePanel><pre><code>{d.source}</code></pre></DisclosurePanel>
        </Disclosure>
      )}
      <Disclosure className="source">
        <Heading level={3}><Button slot="trigger">Reproduce this audit</Button></Heading>
        <DisclosurePanel>
          <p className="note">Same held-out seed, so the same cases. Candidate sha256 {w.candidate_sha256?.slice(0, 16)}.</p>
          <pre><code>{w.replay}</code></pre>
        </DisclosurePanel>
      </Disclosure>
    </article>
  );
}
