"""Audit one kernel file in the sandbox: python -m kw.audit --spec softmax path/to/kernel.py [--out audit.json]

The file must define kernel_fn with the spec's arguments (see kw/specs/<op>.py and corpus/<op>/good_reference.py).
Exit status: 0 if the kernel is verified, 1 if it fails or is rejected, 2 on an infrastructure error.
"""
import argparse
import json
import pathlib
import sys

from kw import sandbox as SB


def main():
    ap = argparse.ArgumentParser(prog="python -m kw.audit", description=__doc__.split("\n")[0])
    ap.add_argument("candidate", help="kernel file defining kernel_fn")
    ap.add_argument("--spec", required=True, help="built-in op name (kw/specs) or path to a spec .py")
    ap.add_argument("--out", default="audit.json", help="where to write the full audit (default audit.json)")
    ap.add_argument("--acceptance-seed", type=int, default=None, help="fixed held-out seed (default: fresh per audit)")
    ap.add_argument("--draws", type=int, default=None, help=f"independent held-out draws a kernel must pass (default {SB.DEFAULT_DRAWS}; 1 = verifier v4.4)")
    ap.add_argument("--no-docker", action="store_true", help="run unsandboxed: only for code you wrote yourself")
    a = ap.parse_args()
    docker = not a.no_docker
    if docker and not SB.docker_available():
        sys.exit(f"sandbox image {SB.IMAGE} not found: build it with `docker build -t {SB.IMAGE} docker`")
    extra = ("--acceptance-seed", str(a.acceptance_seed)) if a.acceptance_seed is not None else ()
    res = SB.audit(a.spec, pathlib.Path(a.candidate), pathlib.Path(a.out), sandbox=docker, extra_worker_args=extra,
                   draws=a.draws)
    pathlib.Path(a.out).write_text(json.dumps(res, indent=1))
    corr = {k: (res.get(k) or {}) for k in ("dev", "acceptance")}
    if corr["dev"]:
        draws = res.get("acceptance_draws") or []
        held = ", ".join(f"{x['passed']}/{x['total']}" for x in draws) or "-"
        print(f"{res.get('verdict')}: development {corr['dev'].get('passed')}/{corr['dev'].get('total')}, "
              f"held-out {held} ({len(draws)} of {res.get('draws')} draws run)")
    else:
        print(f"{res.get('verdict')}: the kernel was not run")
    for r in res.get("reasons", [])[:10]:
        print(f"  {r.get('code')}: {r.get('msg', '')[:200]}")
    print(f"full audit: {a.out}")
    sys.exit({"PASS": 0, "FAIL": 1, "REJECTED": 1}.get(res.get("verdict"), 2))


if __name__ == "__main__":
    main()
