"""One model call vs a model call plus a checker, on first attempts: what each pipeline would ship.

usage: python -m kw.eval.first_attempts <run id> [<run id> ...]   (run ids under runs/)
"Wrong" = rejected by the full KernelWitness audit; list the reasons with --why to check each one is a real bug.
"""
import json, math, pathlib, sys
def wilson(k, n, z=1.96):
    if n == 0: return (0, 0)
    p = k/n; d = 1+z*z/n; c = p+z*z/(2*n); h = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))
    return (round(100*(c-h)/d), round(100*(c+h)/d))
rows = []
RUNS = [a for a in sys.argv[1:] if not a.startswith("--")]
for run in RUNS:
    for a0 in sorted(pathlib.Path('runs', run).glob('*/t*/a0/audit.json')):
        a = json.loads(a0.read_text())
        if not a.get('executed', True) and a.get('naive_check_pass') is None:
            rows.append((run, a0, None)); continue
        b = a.get('benchmark_style_checks') or {}
        rows.append((run, a0, {'ok': a['verdict'] == 'PASS', 'naive': bool(a.get('naive_check_pass')),
                               'kb': bool(b.get('kernelbench_style')), 'kbv': bool(b.get('kbv_style'))}))
judged = [r[2] for r in rows if r[2] is not None]
n = len(judged); ok = sum(r['ok'] for r in judged)
print(f"runs {RUNS}: {len(rows)} first attempts, {n} judged; actually correct (KernelWitness PASS) {ok}/{n} = {100*ok/n:.0f}% (95% CI {wilson(ok,n)})")
for key, name in [('naive','naive check'), ('kb','KernelBench-style'), ('kbv','KBV-style')]:
    ship = [r for r in judged if r[key]]; wrong = [r for r in ship if not r['ok']]
    print(f"  model once + {name}: ships {len(ship)}, of those wrong {len(wrong)} ({100*len(wrong)/max(1,len(ship)):.0f}%, CI {wilson(len(wrong),len(ship))})")
print(f"  model once + KernelWitness: ships {ok}, wrong 0 (by construction of the comparison; corpus false-accept 0/32)")
if "--why" in sys.argv:
    print("\nrejected by KernelWitness but shipped by the naive check:")
    for run, path, r in rows:
        if r and r["naive"] and not r["ok"]:
            a = json.loads(path.read_text())
            ex = ((a.get("dev") or {}).get("examples") or (a.get("acceptance") or {}).get("examples") or [{}])[0]
            print(f"  {path.parent.relative_to('runs')}: {[x['code'] for x in a['reasons']]} {ex.get('why', '')[:100]}")
