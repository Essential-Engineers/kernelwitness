#!/usr/bin/env bash
# Video demo (about 30-60 s): a real Agnes kernel passes the usual check, then the audit rejects it.
# usage: bash demo.sh [--selftest]
set -euo pipefail
cd "$(dirname "$0")"
CAND=runs/gonogo-20261204-020141/softmax/attempt0/candidate.py   # Agnes 3.0 Flash, first try
OUT=$(mktemp --suffix=.json)

echo "== Agnes 3.0 Flash wrote this softmax kernel (first try):"
grep -n "def kernel_fn" -A3 "$CAND" | head -6
echo
echo "== Auditing it (static scan, 252 seeded cases vs fp64, aten trace) ..."
python3 worker.py --candidate "$CAND" --op softmax --out "$OUT"
python3 - "$OUT" <<'EOF'
import json, sys
r = json.load(open(sys.argv[1]))
print(f"   usual one-shape check : {'PASS' if r['naive_check_pass'] else 'FAIL'}")
print(f"   KernelWitness audit   : {r['verdict']}  ({r['cases_passed']}/{r['cases_total']} cases)")
for f in r["failure_examples"][:3]:
    print(f"   caught: shape {f['shape']} {f['dtype']} {f['dist']} {f['layout']} seed {f['seed']}: {f['why']}")
EOF
rm -f "$OUT"

echo
echo "== After one repair round with that evidence, Agnes's fix:"
OUT2=$(mktemp --suffix=.json)
python3 worker.py --candidate runs/gonogo-20261204-020141/softmax/attempt1/candidate.py --op softmax --out "$OUT2"
python3 -c "import json,sys;r=json.load(open(sys.argv[1]));print(f\"   KernelWitness audit   : {r['verdict']}  ({r['cases_passed']}/{r['cases_total']} cases)\")" "$OUT2"
rm -f "$OUT2"

if [[ "${1:-}" == "--selftest" ]]; then
  echo; echo "== Harness self-test: 3 correct kernels + 4 planted bugs/cheats"
  python3 gonogo.py --selftest
fi
