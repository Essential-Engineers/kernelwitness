import { useState } from "react";
import { Button, Label, TextArea, TextField } from "react-aria-components";
import { api, type Decision, type Verdict } from "./api";

const DONE: Record<string, string> = { approve: "Approved", reject: "Rejected", revise: "Sent back to Agnes" };

export function DecisionBar({ run, op, trial, attempt, verdict, decisions, onDecided }: {
  run: string; op: string; trial: string; attempt: string; verdict: Verdict; decisions: Decision[]; onDecided: () => void;
}) {
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const label = `${op}/${trial}/${attempt}`;
  const mine = decisions.filter((d) => d.attempt === label);
  const exported = mine.filter((d) => d.export).at(-1)?.export ?? [];

  async function decide(decision: string) {
    setBusy(decision); setErr(null);
    try {
      await api(`/api/runs/${run}/${op}/${trial}/${attempt}/decision`, { decision, note });
      setNote(""); onDecided();
    } catch (e) { setErr((e as Error).message); } finally { setBusy(null); }
  }

  return (
    <footer className="decision" aria-label="Decision">
      <TextField value={note} onChange={setNote} className="note-field">
        <Label>Note for the decision log. To send it back, say what Agnes should change.</Label>
        <TextArea rows={2} />
      </TextField>
      <div className="decide-actions">
        <Button className="btn primary" isDisabled={verdict !== "PASS" || !!busy} onPress={() => decide("approve")}>
          {busy === "approve" ? "Exporting" : "Approve and export"}
        </Button>
        <Button className="btn" isDisabled={!note.trim() || !!busy} onPress={() => decide("revise")}>Send back to Agnes</Button>
        <Button className="btn danger" isDisabled={!!busy} onPress={() => decide("reject")}>Reject</Button>
      </div>
      {verdict !== "PASS" && <p className="hint">Only a verified kernel can be approved.</p>}
      {err && <p className="error" role="alert">{err}</p>}
      {mine.length > 0 && (
        <ul className="log">
          {mine.map((d, i) => (
            <li key={i}><time>{d.time.slice(11, 16)}</time> {DONE[d.decision]}{d.new_trial ? ` as trial ${Number(d.new_trial.slice(1)) + 1}` : ""}{d.note ? `: ${d.note}` : ""}</li>
          ))}
        </ul>
      )}
      {exported.length > 0 && (
        <p className="downloads">
          Exported as a PyTorch op:{" "}
          {exported.map((f) => <a key={f} href={`/files/${run}/${f}`} download>{f.split("/").at(-1)}</a>)}
        </p>
      )}
    </footer>
  );
}
