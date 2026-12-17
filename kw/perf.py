"""Performance repair: make a verified kernel faster without giving up verification.

usage:
  python -m kw.perf <verified attempt dir> [<more> ...] --run runs/perf-1 [--rounds 4] [--configs default]
                    [--mode record|live|replay] [--wait-min 120]

Per op, starting from a verified kernel (the incumbent):
  r0: the incumbent is timed in the sandbox (vs eager, torch.compile, max-autotune, Liger where it has the op).
  r1..: the model gets its own code plus the timing table (per config: ms, speed vs torch.compile, GB/s, % of the
        960 GB/s peak), and is asked for an incremental edit. The new version goes through the FULL audit
        (dev + fresh held-out acceptance + integrity). If it fails, it gets one correctness repair with the usual
        dev-only feedback. If it passes, it is timed interleaved with the incumbent in the same process.
  Accepted only if: verified, timing valid on a quiet GPU, at least one config "faster" than the incumbent beyond
  the noise band (3 blocks agree, > 3%), and no config more than 5% slower. Stop after --patience (default 3)
  rounds without an accepted improvement or after --rounds (default 5). (an earlier plan said 2; a failed audit of a faster
  version is common on the first try, so 3 gives the repair a fair chance.)
Everything is kept: runs/<id>/<op>/r<k>/{prompt.json, response.md, candidate.py, audit.json, timing.json}, and
runs/<id>/perf.json with the per-op history. Rounds already on disk are not redone (resumable).
"""
import argparse
import hashlib
import json
import os
import pathlib
import shutil
import statistics
import sys
import time

from kw import llm as A
from kw import measure as M
from kw import prompts as P
from kw import report as R
from kw import sandbox as SB
from kw import spec as S
from kw.orchestrator import versions

from kw import paths

ROOT = paths.import_root()
REGRESSION_FLOOR = 0.95

PERF_FACTS = ("Facts: this op is memory-bound, so its speed limit is DRAM bandwidth (960 GB/s on this GPU); "
              "80-90% of peak is close to the limit. 'transposed' means a 2-D input has strides (1, M): the elements "
              "of one row are M apart in memory and consecutive rows are adjacent. Global loads are fast when "
              "neighbouring threads of a program read neighbouring addresses.\n"
              "Triton idioms for 2-D tiles (API usage, not the solution): one program can own a block of rows:\n"
              "  rows = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)\n"
              "  cols = start + tl.arange(0, BLOCK_N)\n"
              "  ptrs = x_ptr + rows[:, None] * stride_xm + cols[None, :] * stride_xn\n"
              "  mask = (rows[:, None] < M) & (cols[None, :] < N)\n"
              "  x = tl.load(ptrs, mask=mask, other=0.0).to(tl.float32)   # shape [BLOCK_M, BLOCK_N]\n"
              "  tl.max(x, axis=1), tl.sum(x, axis=1)                    # per-row reductions, shape [BLOCK_M]\n"
              "  x - row_max[:, None]                                    # broadcast back\n"
              "Triton picks the thread mapping of a tile itself, so which dimension is contiguous in memory matters.")


def timing_table(t):
    lines = ["| shape | dtype | layout | your kernel ms | torch.compile ms | speed vs torch.compile | your GB/s | % of peak |",
             "|---|---|---|---|---|---|---|---|"]
    for c in t["configs"]:
        if not c.get("correct"):
            lines.append(f"| {c['shape']} | {c['dtype']} | {c['layout']} | WRONG at this shape | | | | |")
            continue
        v = c["variants"]
        lines.append(f"| {c['shape']['M']}x{c['shape']['N']} | {c['dtype']} | {c['layout']} | "
                     f"{v['candidate']['median_ms']:.4f} | {v['compile']['median_ms']:.4f} | "
                     f"{c['speedup']['vs_compile']:.2f}x | {v['candidate']['gbps']} | {v['candidate'].get('pct_peak', '?')}% |")
    return "\n".join(lines)


def worst_config(t):
    ok = [c for c in t["configs"] if c.get("correct")]
    return min(ok, key=lambda c: c["speedup"]["vs_compile"]) if ok else None


def perf_messages(spec, tv, code, t, history):
    msgs = P.initial_prompt(spec, tv[0], tv[1])
    w = worst_config(t)
    text = ["Your kernel (the code you wrote above) is verified correct. Now make it faster without breaking correctness.",
            "Timing on an NVIDIA RTX 6000 Ada: medians of 90 interleaved runs per config, L2 cache flushed before each:",
            timing_table(t)]
    if w:
        text.append(f"Slowest relative to torch.compile: {w['shape']['M']}x{w['shape']['N']} {w['dtype']} "
                    f"{w['layout']} at {w['speedup']['vs_compile']:.2f}x.")
    text.append(PERF_FACTS)
    if history:
        text.append("Earlier attempts to speed it up, and what happened:\n" + "\n".join(history[-3:]))
    text.append("Make a focused change to your kernel to speed up the slow configs (keep what already works). "
                "All hard requirements still apply: every shape, dtype and layout must stay correct. A new version "
                "is accepted only if it passes the full correctness audit again AND is measurably faster without "
                "being slower elsewhere. First write at most 5 short lines: why the slow configs are slow and what "
                "you will change. Then reply with the complete code in one ```python block, with brief comments only.")
    return msgs + [{"role": "assistant", "content": f"```python\n{code}```"},
                   {"role": "user", "content": "\n\n".join(text)}]


def wait_for_quiet(max_minutes, log):
    """Poll the GPU gate until it is quiet; returns the gate dict or None on timeout."""
    deadline = time.time() + max_minutes * 60
    while True:
        g = M.idle_gate()
        if g["condition"] != "contended":
            return g
        if time.time() > deadline:
            return None
        log(f"    GPU busy (utilization {g['util_samples'][-3:]}); waiting")
        time.sleep(120)


def timed(adir, incumbent, config_set, wait_min, log, allow_contended=False, out_name="timing.json"):
    """Time a verified attempt dir in the sandbox; retries once if another job disturbed the run."""
    for _ in range(2):
        if not allow_contended and wait_for_quiet(wait_min, log) is None:
            return None
        try:
            t = M.measure(adir, allow_contended=allow_contended, config_set=config_set, incumbent=incumbent,
                          out_name=out_name)
        except SystemExit as e:  # the gate refused at the last moment, or the sandbox failed
            log(f"    timing refused/failed: {str(e)[:300]}")
            continue
        if t["valid"] or not t.get("disturbed_configs"):
            return t
        log("    another job disturbed the timing; re-timing")
    return t if "t" in locals() else None


def accept(t):
    """(accepted?, reason) for a candidate timed against the incumbent."""
    if not t or not t["valid"] or t["contended"]:
        return False, "timing not valid on a quiet GPU"
    rows = [c for c in t["configs"] if c.get("correct")]
    if len(rows) < len(t["configs"]):
        return False, "wrong at a timed shape"
    faster = [c for c in rows if c.get("vs_incumbent_blocks") and M.verdict_from_blocks(c["vs_incumbent_blocks"]) == "faster"]
    worse = [c for c in rows if c["speedup"]["vs_incumbent"] < REGRESSION_FLOOR]
    if worse:
        w = min(worse, key=lambda c: c["speedup"]["vs_incumbent"])
        return False, f"slower on {w['shape']} {w['dtype']} {w['layout']} ({w['speedup']['vs_incumbent']:.2f}x of the previous best)"
    if not faster:
        return False, "no config faster beyond the noise band"
    best = max(faster, key=lambda c: c["speedup"]["vs_incumbent"])
    return True, f"faster on {len(faster)} config(s), best {best['speedup']['vs_incumbent']:.2f}x on {best['layout']} {best['dtype']}"


def geomean(xs):
    xs = [x for x in xs if x and x > 0]
    return round(statistics.geometric_mean(xs), 3) if xs else None


def summary_row(t):
    if not t:
        return None
    rows = [c for c in t["configs"] if c.get("correct")]
    return {"vs_compile": {f"{c['layout']}/{c['dtype']}/{c['shape']['M']}x{c['shape']['N']}": c["speedup"]["vs_compile"] for c in rows},
            "vs_compile_geomean": geomean([c["speedup"]["vs_compile"] for c in rows]),
            "vs_liger_geomean": geomean([c["speedup"].get("vs_liger") for c in rows]),
            "pct_peak": {f"{c['layout']}/{c['dtype']}/{c['shape']['M']}x{c['shape']['N']}": c["variants"]["candidate"].get("pct_peak") for c in rows},
            "gpu_condition": t["gpu_condition"], "valid": t["valid"]}


def audit_attempt(spec_ref, adir, code):
    (adir / "candidate.py").write_text(code)
    return SB.audit(spec_ref, adir / "candidate.py", adir / "audit.json")


def ask(client, msgs, adir, tag):
    (adir / "prompt.json").write_text(json.dumps(msgs, indent=1))
    r = client.chat(msgs, tag=tag, thinking=getattr(client, "thinking", None))
    (adir / "response.md").write_text(r["content"])
    (adir / "call.json").write_text(json.dumps({k: v for k, v in r.items() if k != "content"}, indent=1))
    return r["content"]


def perf_op(client, src, rundir, rounds, config_set, wait_min, tv, log, allow_contended=False, patience=3):
    src = pathlib.Path(src)
    audit0 = json.loads((src / "audit.json").read_text())
    spec_ref = audit0["spec"]
    spec = S.load_spec(spec_ref)
    odir = rundir / spec.name
    r0 = odir / "r0"
    r0.mkdir(parents=True, exist_ok=True)
    for f in ("candidate.py", "audit.json"):
        if not (r0 / f).exists():
            shutil.copy(src / f, r0 / f)
    (r0 / "source.txt").write_text(str(src))
    if not (r0 / "timing.json").exists() and (src / "timing.json").exists():  # reuse a valid quiet timing
        ts = json.loads((src / "timing.json").read_text())
        if ts.get("valid") and not ts.get("contended"):
            shutil.copy(src / "timing.json", r0 / "timing.json")
    t0 = json.loads((r0 / "timing.json").read_text()) if (r0 / "timing.json").exists() else None
    if not t0:
        log(f"[{spec.name}] r0: timing the verified starting kernel ({src})")
        t0 = timed(r0, None, config_set, wait_min, log, allow_contended)
        if not t0:
            return {"op": spec.name, "status": "gpu_busy", "source": str(src)}
    best_dir, best_t = r0, t0
    hist, rounds_log, misses, seen = [], [], 0, {hashlib.sha256((r0 / "candidate.py").read_bytes()).hexdigest()}
    for k in range(1, rounds + 1):
        rdir = odir / f"r{k}"
        rdir.mkdir(exist_ok=True)
        best_code = (best_dir / "candidate.py").read_text()
        msgs = perf_messages(spec, tv, best_code, best_t, hist)
        try:
            if (rdir / "audit.json").exists():
                audit = json.loads((rdir / "audit.json").read_text())
                log(f"  {spec.name} r{k}: resumed, {audit.get('verdict')}")
            else:
                reply = ask(client, msgs, rdir, f"perf/{spec.name}/r{k}")
                code = P.extract_code(reply)
                if not code:
                    audit = {"verdict": "FAIL", "reasons": [{"code": "model:no_code", "msg": "no code block"}]}
                    (rdir / "audit.json").write_text(json.dumps(audit))
                elif hashlib.sha256(code.encode()).hexdigest() in seen:
                    (rdir / "candidate.py").write_text(code)
                    audit = {"verdict": "FAIL", "reasons": [{"code": "model:repeated_code", "msg": "unchanged code"}]}
                    (rdir / "audit.json").write_text(json.dumps(audit))
                else:
                    audit = audit_attempt(spec_ref, rdir, code)
                    if audit.get("verdict") in ("FAIL", "REJECTED"):  # one correctness repair, dev-only feedback
                        log(f"  {spec.name} r{k}: faster version failed the audit "
                            f"({sorted({r['code'] for r in audit.get('reasons', [])})}); one correctness repair")
                        fix_dir = rdir / "fix"
                        fix_dir.mkdir(exist_ok=True)
                        fmsgs = P.repair_messages(msgs + [{"role": "assistant", "content": reply}], audit)
                        code2 = P.extract_code(ask(client, fmsgs, fix_dir, f"perf/{spec.name}/r{k}/fix"))
                        if code2:
                            audit2 = audit_attempt(spec_ref, fix_dir, code2)
                            if audit2.get("verdict") == "PASS":
                                for f in ("prompt.json", "response.md", "call.json"):
                                    shutil.copy(fix_dir / f, rdir / f"fix_{f}")
                                shutil.copy(fix_dir / "candidate.py", rdir / "candidate.py")
                                shutil.copy(fix_dir / "audit.json", rdir / "audit.json")
                                audit = audit2
        except A.LLMUnavailable as e:
            log(f"  {spec.name} r{k}: MODEL API UNAVAILABLE ({e}); stopping this op, resume later")
            return {"op": spec.name, "status": "model_unavailable", "rounds": rounds_log}
        if (rdir / "candidate.py").exists():
            seen.add(hashlib.sha256((rdir / "candidate.py").read_bytes()).hexdigest())
        entry = {"round": k, "verdict": audit.get("verdict"),
                 "codes": sorted({r["code"] for r in audit.get("reasons", [])})}
        if audit.get("verdict") == "PASS":
            t = (json.loads((rdir / "timing.json").read_text()) if (rdir / "timing.json").exists()
                 else timed(rdir, best_dir / "candidate.py", config_set, wait_min, log, allow_contended))
            ok, why = accept(t)
            entry.update({"accepted": ok, "why": why, "timing": summary_row(t)})
            hist.append(f"- round {k}: verified; {'ACCEPTED' if ok else 'not accepted'}: {why}")
            if ok:
                best_dir, best_t, misses = rdir, t, 0
            else:
                misses += 1
        else:
            entry.update({"accepted": False, "why": "failed the audit"})
            hist.append(f"- round {k}: the faster version failed the correctness/integrity audit "
                        f"({', '.join(entry['codes'])}); stay correct first")
            misses += 1
        rounds_log.append(entry)
        log(f"  {spec.name} r{k}: {entry['verdict']} {'ACCEPTED' if entry['accepted'] else 'rejected'}: {entry['why']}")
        if misses >= patience:
            break
    # final: time the best alone (no incumbent) so its numbers are comparable with r0
    final_t = best_t
    if best_dir != r0:
        # standalone timing of the best kernel into its own file: timing.json keeps the accept-time evidence
        ft = timed(best_dir, None, config_set, wait_min, log, allow_contended, out_name="timing_final.json")
        if ft:
            final_t = ft
        R.write(best_dir)
    return {"op": spec.name, "status": "done", "source": str(src), "best": str(best_dir),
            "start": summary_row(t0), "final": summary_row(final_t), "rounds": rounds_log}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("attempts", nargs="+", help="verified attempt dirs (audit.json verdict PASS)")
    ap.add_argument("--run", required=True)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--patience", type=int, default=3, help="stop after this many rounds without an accepted gain")
    ap.add_argument("--configs", default="default", choices=sorted(M.CONFIGS))
    ap.add_argument("--mode", choices=["live", "record", "replay"], default="record")
    ap.add_argument("--replay-from", default=None)
    ap.add_argument("--thinking", choices=["on", "off"], default=None,
                    help="send enable_thinking (vLLM/SGLang); default: send nothing. The published runs used off")
    ap.add_argument("--wait-min", type=float, default=120, help="max minutes to wait for a quiet GPU per timing")
    ap.add_argument("--allow-contended", action="store_true", help="plumbing tests only: results are not valid")
    a = ap.parse_args()
    if not SB.docker_available():
        sys.exit(f"sandbox image {SB.IMAGE} not found")
    A.load_env(paths.env_file())
    rundir = pathlib.Path(a.run)
    rundir.mkdir(parents=True, exist_ok=True)
    rec = pathlib.Path(a.replay_from) if a.mode == "replay" else rundir / "recording"
    client = A.LLMClient(mode=a.mode, record_dir=rec)
    client.thinking = {"on": True, "off": False}.get(a.thinking)
    tv = versions(sys.executable)
    pj = rundir / "perf.json"
    run = json.loads(pj.read_text()) if pj.exists() else {"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "ops": {}, "ledger": []}
    run.update({"model": client.model, "torch": tv[0], "triton": tv[1], "rounds": a.rounds, "configs": a.configs, "thinking": a.thinking or "not sent",
                "contended_allowed": a.allow_contended})
    client.ledger.extend(run.get("ledger", []))
    for src in a.attempts:
        res = perf_op(client, src, rundir, a.rounds, a.configs, a.wait_min, tv, print, a.allow_contended, a.patience)
        run["ops"][res["op"]] = res
        run["ledger"] = client.ledger
        run["tokens_in"] = sum(e["tokens_in"] for e in client.ledger)
        run["tokens_out"] = sum(e["tokens_out"] for e in client.ledger)
        pj.write_text(json.dumps(run, indent=1))
        s, f = res.get("start") or {}, res.get("final") or {}
        print(f"[{res['op']}] {res['status']}: vs torch.compile geomean {s.get('vs_compile_geomean')} -> "
              f"{f.get('vs_compile_geomean')}")
    print(f"done: {rundir}")


if __name__ == "__main__":
    os.environ.setdefault("PYTHONNOUSERSITE", "1")
    main()
