import { Tab, TabList, TabPanel, Tabs } from "react-aria-components";
import type { Pattern } from "./api";
import { Panel } from "./Panel";

const AXES: { key: string; label: string }[] = [
  { key: "shape", label: "Shape" },
  { key: "dtype", label: "Data type" },
  { key: "dist", label: "Values" },
  { key: "layout", label: "Memory layout" },
];

const VALUE_NAMES: Record<string, string> = {
  float32: "float32", float16: "float16", bfloat16: "bfloat16",
  normal: "Normal", scaled3: "Normal x 3", tiny: "Normal x 0.01", negated: "All negative", huge: "Normal x 200",
  large: "Normal x 60", uniform: "Uniform, -1 to 1", zeros: "All zeros", constant_rows: "Constant rows",
  masked: "Masked entries (-inf)",
  contiguous: "Contiguous", transposed: "Transposed", sliced: "Sliced", strided2: "Strided, no unit stride",
};

export function valueName(axis: string, v: string): string {
  if (axis === "shape") {
    const m = v.match(/^(\d+)x(\d+)$/);
    if (m) return `${Number(m[1]).toLocaleString("en-US")} x ${Number(m[2]).toLocaleString("en-US")}`;
  }
  return VALUE_NAMES[v] ?? v;
}

function parse(cell: string): [number, number] {
  const [p, t] = cell.split("/").map(Number);
  return [p || 0, t || 0];
}

/** One mark per test case, in run order: green passed, red failed. Long groups wrap into even rows of at most 45. */
function Strip({ passed, total, label }: { passed: number; total: number; label: string }) {
  const w = 3, gap = 1, h = 12, rowGap = 3;
  const rows = Math.max(1, Math.ceil(total / 45));
  const perRow = Math.ceil(total / rows);
  return (
    <svg className="strip" width={Math.min(total, perRow) * (w + gap)} height={rows * (h + rowGap) - rowGap} role="img"
      aria-label={`${label}: ${passed} of ${total} cases pass`}>
      {Array.from({ length: total }, (_, i) => (
        <rect key={i} x={(i % perRow) * (w + gap)} y={Math.floor(i / perRow) * (h + rowGap)} width={w} height={h}
          className={i < passed ? "die pass" : "die fail"} style={{ animationDelay: `${Math.min(i, 60) * 6}ms` }} />
      ))}
    </svg>
  );
}

function worstAxis(p: Pattern): string {
  let best = "shape", worst = 2;
  for (const { key } of AXES) {
    for (const cell of Object.values(p[key] ?? {})) {
      const [ok, n] = parse(cell);
      if (n && ok / n < worst) { worst = ok / n; best = key; }
    }
  }
  return best;
}

export function EvidenceSet({ title, note, pattern, targeted, counts }: { title: string; note: string; pattern: Pattern; targeted?: Pattern | null; counts: { passed: number; total: number } | null }) {
  const total = counts?.total ?? 0;
  const passed = counts?.passed ?? 0;
  const axes = AXES.filter((a) => pattern[a.key]);
  return (
    <Panel title={title} className={"evidence-set" + (passed < total ? " has-fail" : "")}
      meta={<span className="count"><strong>{passed}</strong> of {total} pass</span>}>
      <p className="note">{note}</p>
      <Tabs defaultSelectedKey={worstAxis(pattern)}>
        <TabList aria-label={`${title}, grouped by`} className="axis-tabs">
          {axes.map((a) => <Tab key={a.key} id={a.key}>{a.label}</Tab>)}
        </TabList>
        {axes.map((a) => (
          <TabPanel key={a.key} id={a.key} className="axis-panel">
            <table className="tally">
              <tbody>
                {Object.entries(pattern[a.key]).map(([v, cell]) => {
                  const [ok, n] = parse(cell);
                  return (
                    <tr key={v} className={ok < n ? "has-fail" : undefined}>
                      <th scope="row">{valueName(a.key, v)}</th>
                      <td><Strip passed={ok} total={n} label={valueName(a.key, v)} /></td>
                      <td className="num">{ok}/{n}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </TabPanel>
        ))}
      </Tabs>
      {targeted && Object.keys(targeted).length > 0 && (
        <table className="tally targeted">
          <caption>Extra held-out cases aimed at known weak spots</caption>
          <tbody>
            {Object.entries(targeted).flatMap(([axis, cells]) => Object.entries(cells).map(([v, cell]) => {
              const [ok, n] = parse(cell);
              return (
                <tr key={axis + v} className={ok < n ? "has-fail" : undefined}>
                  <th scope="row">{valueName(axis, v)}</th>
                  <td><Strip passed={ok} total={n} label={valueName(axis, v)} /></td>
                  <td className="num">{ok}/{n}</td>
                </tr>
              );
            }))}
          </tbody>
        </table>
      )}
    </Panel>
  );
}
