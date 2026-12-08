import { useEffect, useState } from "react";
import {
  Button, Dialog, DialogTrigger, Heading, Label, ListBox, ListBoxItem, Modal, ModalOverlay, NumberField, Group, Input,
  Popover, Radio, RadioGroup, Select, SelectValue, Text,
} from "react-aria-components";
import { api, type Op, type Recording, type Status } from "./api";

export function NewRun({ ops, recs, status, onStarted }: { ops: Op[]; recs: Recording[]; status: Status | null; onStarted: (id: string) => void }) {
  const [op, setOp] = useState<string>("swiglu");
  const [mode, setMode] = useState<string>(status?.agnes_key ? "record" : "replay");
  const [rec, setRec] = useState<string>("demo");
  const [trials, setTrials] = useState(1);
  const [repairs, setRepairs] = useState(4);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => { if (status) setMode(status.agnes_key ? "record" : "replay"); }, [status?.agnes_key]);
  const recOp = recs.find((r) => r.id === rec)?.op;
  const opName = mode === "replay" && recOp ? recOp : op;
  const task = ops.find((o) => o.name === opName)?.task;

  return (
    <DialogTrigger defaultOpen={new URLSearchParams(window.location.hash.slice(1)).get("new") === "1"}>
      <Button className="btn primary">New run</Button>
      <ModalOverlay className="overlay" isDismissable>
        <Modal className="modal">
          <Dialog className="dialog">
            {({ close }) => (
              <form onSubmit={async (e) => {
                e.preventDefault();
                setBusy(true); setErr(null);
                try {
                  const r = await api<{ run: string }>("/api/runs", { op: opName, trials, repairs, mode, recording: mode === "replay" ? rec : null });
                  onStarted(r.run); close();
                } catch (x) { setErr((x as Error).message); } finally { setBusy(false); }
              }}>
                <Heading slot="title">New run</Heading>
                <p className="note">Agnes writes a kernel for the op, the audit checks it in the sandbox, and failures go back to Agnes with the evidence.</p>

                <RadioGroup value={mode} onChange={setMode} className="field">
                  <Label>Where the kernels come from</Label>
                  <Radio value="record" isDisabled={!status?.agnes_key}>Ask Agnes now, and keep a recording</Radio>
                  <Radio value="live" isDisabled={!status?.agnes_key}>Ask Agnes now, no recording</Radio>
                  <Radio value="replay">Replay a recording (no network)</Radio>
                  {!status?.agnes_key && <Text slot="description">No Agnes API key on this machine, so only replay is available. Add AGNES_API_KEY to .env to call Agnes.</Text>}
                </RadioGroup>

                {mode === "replay" ? (
                  <Select selectedKey={rec} onSelectionChange={(k) => k && setRec(String(k))} className="field">
                    <Label>Recording</Label>
                    <Button className="select-btn"><SelectValue /></Button>
                    <Popover className="popover"><ListBox items={recs}>{(r) => <ListBoxItem id={r.id}>{r.label}</ListBoxItem>}</ListBox></Popover>
                  </Select>
                ) : null}

                {!(mode === "replay" && recOp) && (
                  <Select selectedKey={op} onSelectionChange={(k) => k && setOp(String(k))} className="field">
                    <Label>Op</Label>
                    <Button className="select-btn"><SelectValue /></Button>
                    <Popover className="popover">
                      <ListBox items={ops}>{(o) => <ListBoxItem id={o.name} textValue={o.name}><strong>{o.name}</strong> <span className="dim">{o.title}</span></ListBoxItem>}</ListBox>
                    </Popover>
                  </Select>
                )}
                {task && <pre className="task" aria-label="Task given to Agnes">{task}</pre>}

                {mode !== "replay" && (
                  <div className="row">
                    <NumberField value={trials} onChange={setTrials} minValue={1} maxValue={5} className="field num-field">
                      <Label>Independent tries</Label>
                      <Group><Button slot="decrement">-</Button><Input /><Button slot="increment">+</Button></Group>
                    </NumberField>
                    <NumberField value={repairs} onChange={setRepairs} minValue={0} maxValue={8} className="field num-field">
                      <Label>Repairs per try</Label>
                      <Group><Button slot="decrement">-</Button><Input /><Button slot="increment">+</Button></Group>
                    </NumberField>
                  </div>
                )}
                {mode === "replay" && rec === "demo" && <p className="note">The shipped demo uses a fixed held-out seed so the recorded repair matches. Normally every audit draws fresh held-out cases.</p>}
                {err && <p className="error" role="alert">{err}</p>}
                <div className="actions">
                  <Button className="btn" onPress={close}>Cancel</Button>
                  <Button type="submit" className="btn primary" isDisabled={busy}>{busy ? "Starting" : "Start run"}</Button>
                </div>
              </form>
            )}
          </Dialog>
        </Modal>
      </ModalOverlay>
    </DialogTrigger>
  );
}
