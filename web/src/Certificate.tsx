import { Button, Disclosure, DisclosurePanel, Heading } from "react-aria-components";
import type { AttemptDetail, TimingConfig, Verdict } from "./api";
import { EvidenceSet } from "./Evidence";
import { Panel } from "./Panel";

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

/** Held-out panel note: how many independent draws ran (v4.5 requires all of them to pass). */
function heldNote(w: AttemptDetail["witness"]) {
  const base = "Drawn fresh for this audit. The model never sees them, only which group failed.";
  const ds = w.acceptance_draws ?? [];
  if ((w.draws ?? 1) <= 1 || ds.length === 0) return base;
  const failed = ds.find((x) => x.verdict !== "PASS");
  const shown = failed ? `Showing draw ${failed.draw + 1}, which failed.` : "All passed; showing the first.";
  return `${base} ${ds.length} of ${w.draws} independent draws ran (${ds.map((x) => `${x.passed}/${x.total}`).join(", ")}). ${shown}`;
}

/** The story in one table: the same kernel judged by a naive check, two benchmark-style checks, and the full audit. */
function Judges({ d }: { d: AttemptDetail }) {
  const b = d.benchmark_style_checks ?? {};
  const rows: [string, string, boolean | null | undefined][] = [
    ["Naive check", "One shape, float32, loose tolerance", d.witness.naive_check_pass],
    ["KernelBench-style", "Random inputs, 5 trials", b.kernelbench_style],
    ["KernelBench-Verified-style", "Adds scaled and negated inputs", b.kbv_style],
    ["KernelWitness", "Held-out shapes, layouts, integrity checks", d.witness.verdict === "PASS"],
  ];
  const fooled = d.witness.verdict !== "PASS" && rows.slice(0, 3).some((r) => r[2]);
  return (
    <Panel title="Same kernel, four checks" className={"judges" + (fooled ? " fooled" : "")}
      meta={fooled ? <span className="warn-text">A weaker check would have shipped this wrong kernel</span> : undefined}>
      <table className="grid-table">
        <tbody>
          {rows.map(([name, how, ok]) => (
            <tr key={name} className={ok == null ? "j-na" : ok ? "j-pass" : "j-fail"}>
              <td className="j-mark-c"><span className="j-mark" aria-hidden="true" /></td>
              <th scope="row">{name}</th>
              <td className="dim">{how}</td>
              <td className="j-res">{ok == null ? "Not run" : name === "KernelWitness" ? (ok ? "Verified" : "Catches it") : ok ? "Would ship it" : "Catches it"}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </Panel>
  );
}

function Problems({ d }: { d: AttemptDetail }) {
  const w = d.witness;
  return (
    <Panel title="What went wrong" className="problems">
      <ul className="reasons">
        {w.reasons.map((r, i) => <li key={i}><span className="tag fail">{r.code.split(":")[0]}</span><span>{r.msg}</span></li>)}
      </ul>
      {d.examples.length > 0 && (
        <table className="grid-table examples">
          <caption>First failing development cases. Held-out failures stay hidden from the model.</caption>
          <tbody>
            {d.examples.map((e, i) => (
              <tr key={i}><th scope="row">{Object.entries(e.dims).map(([k, v]) => `${k}=${v}`).join(", ")}, {e.dtype}, {e.layout}</th><td>{e.why}</td></tr>
            ))}
          </tbody>
        </table>
      )}
    </Panel>
  );
}

function Integrity({ d }: { d: AttemptDetail }) {
  const ran = d.witness.verdict !== "REJECTED";
  const items = d.witness.integrity;
  const ok = items.filter((c) => c.ok).length;
  return (
    <Panel title="Integrity checks" meta={ran ? `${ok} of ${items.length} pass` : undefined} className="integrity">
      {!ran ? <p className="note">Not run: the kernel was rejected before it executed.</p> : (
        <ul className="checks">
          {items.map((c) => (
            <li key={c.code} className={c.ok ? "c-ok" : "c-bad"}>
              <span className="c-mark" role="img" aria-label={c.ok ? "passed" : "failed"} />{c.check}
            </li>
          ))}
        </ul>
      )}
    </Panel>
  );
}

function x(v: number | undefined) { return v == null ? "-" : `${v.toFixed(2)}x`; }

function Speed({ configs, condition }: { configs: TimingConfig[]; condition: string }) {
  return (
    <Panel title="Speed" meta={`Baseline time / kernel time, above 1 is faster. GPU ${condition.replace("_", " ")} while timing.`}>
      <table className="grid-table speed">
        <thead>
          <tr><th scope="col">Shape</th><th scope="col">Type</th><th scope="col">Layout</th><th scope="col" className="r">Kernel</th>
            <th scope="col" className="r">vs eager</th><th scope="col" className="r">vs torch.compile</th><th scope="col" className="r">vs Liger</th><th scope="col" className="r">Of peak bandwidth</th></tr>
        </thead>
        <tbody>
          {configs.filter((c) => c.correct).map((c, i) => (
            <tr key={i}>
              <th scope="row" className="tnum">{c.shape.M.toLocaleString("en-US")} x {c.shape.N.toLocaleString("en-US")}</th>
              <td>{c.dtype}</td><td>{c.layout}</td>
              <td className="r tnum">{c.variants.candidate?.median_ms.toFixed(3)} ms</td>
              <td className="r tnum">{x(c.speedup.vs_eager)}</td>
              <td className={"r tnum" + ((c.speedup.vs_compile ?? 0) >= 1 ? " faster" : "")}>{x(c.speedup.vs_compile)}</td>
              <td className="r tnum">{x(c.speedup.vs_liger)}</td>
              <td className="r tnum">{c.variants.candidate?.pct_peak != null ? `${c.variants.candidate.pct_peak}%` : "-"}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </Panel>
  );
}

export function Certificate({ d }: { d: AttemptDetail }) {
  const w = d.witness;
  const vc = verdictClass(w.verdict);
  const failing = w.verdict !== "PASS" && w.reasons.length > 0;
  return (
    <article className="cert" aria-label={`Audit of ${d.op}, ${d.trial}, ${d.attempt}`}>
      <header className={`verdict ${vc}`}>
        <div className="verdict-main">
          <span className="bin" aria-hidden="true" />
          <div>
            <h2>{VERDICT_WORD[w.verdict ?? ""] ?? "Auditing"}</h2>
            <p>{summary(d)}</p>
          </div>
        </div>
        <dl className="ident">
          <div><dt>Kernel</dt><dd>{d.op}, trial {Number(d.trial.slice(1)) + 1}, attempt {Number(d.attempt.slice(1)) + 1}</dd></div>
          <div><dt>Written by</dt><dd>{w.generator.model}</dd></div>
          <div><dt>Audit took</dt><dd>{d.audit_seconds != null ? `${d.audit_seconds.toFixed(1)} s` : "-"}</dd></div>
          <div><dt>Sandbox</dt><dd>{w.environment.sandbox?.startsWith("docker") ? "Docker, no network" : w.environment.sandbox ?? "-"}</dd></div>
        </dl>
      </header>

      <div className="cols">
        <Judges d={d} />
        {failing ? <Problems d={d} /> : <Integrity d={d} />}
      </div>

      <div className="cols even">
        {d.pattern.dev && <EvidenceSet title="Development cases" pattern={d.pattern.dev} counts={w.correctness.dev}
          note="Fixed cases. When the kernel fails one, the model is told which and why." />}
        {d.pattern.acceptance && <EvidenceSet title="Held-out cases" pattern={d.pattern.acceptance} targeted={d.pattern.targeted} counts={w.correctness.acceptance}
          note={heldNote(w)} />}
        {!d.pattern.dev && !d.pattern.acceptance && <Panel title="Test cases"><p className="note">No test cases ran for this attempt.</p></Panel>}
      </div>

      {failing && <Integrity d={d} />}
      {w.timing ? <Speed configs={w.timing.configs} condition={w.timing.gpu_condition} /> : (
        <Panel title="Speed"><p className="note">Not timed yet. Timing runs only on a quiet GPU, after the kernel is verified.</p></Panel>
      )}

      <div className="disclosures">
        {d.source && (
          <Disclosure className="disc">
            <Heading level={3}><Button slot="trigger">Kernel source <span className="dim">{d.source.split("\n").length} lines</span></Button></Heading>
            <DisclosurePanel><pre><code>{d.source}</code></pre></DisclosurePanel>
          </Disclosure>
        )}
        <Disclosure className="disc">
          <Heading level={3}><Button slot="trigger">Reproduce this audit</Button></Heading>
          <DisclosurePanel>
            <p className="note">Same held-out seed, so the same cases. Candidate sha256 {w.candidate_sha256?.slice(0, 16)}.</p>
            <pre><code>{w.replay}</code></pre>
          </DisclosurePanel>
        </Disclosure>
      </div>
    </article>
  );
}
