# Unseen ops from current models

Four ops written on 9 Dec 2026, after the audit was frozen at v4.3, to check that the loop works on kernels nobody working on KernelWitness had written or tuned prompts for. Each spec copies the computation from a released model implementation (Hugging Face `transformers` 5.17.0):

| spec | where it comes from | what is new about it |
|---|---|---|
| `rmsnorm_zc.py` | Qwen3.5 `Qwen3_5RMSNorm` (`modeling_qwen3_5.py`): zero-centred weight, `y = norm(x) * (1 + w)` | weight stored as an offset from 1 |
| `sigmoid_gate.py` | Qwen3.5 `Qwen3_5Attention.forward`: `attn_output * torch.sigmoid(gate)` | gated attention output |
| `gdn_decay.py` | Qwen3.5 `Qwen3_5GatedDeltaNet.forward`: `g = -A_log.float().exp() * softplus(a.float() + dt_bias)` | float32 output from low-precision input, softplus overflow |
| `logit_softcap.py` | Gemma 2/3 final-logit soft-capping: `tanh(x / 30) * 30` | tanh overflow at large inputs |

Run: `python -m kw.orchestrator --spec new_ops/*.py --trials 3 --repairs 4 --mode record --run runs/newops-2`
(`newops-1` was stopped: other jobs on the shared GPU left too little memory and audits failed with `infra:oom`.)

## Results (`newops-2`, 10 Dec 2026, verifier v4.3, live agnes-3.0-flash, up to 4 repairs)

| op | trials verified | verified on the first try | what happened |
|---|---|---|---|
| `logit_softcap` | 3/3 | 3/3 | |
| `rmsnorm_zc` | 3/3 | 1/3 | one first attempt was wrong on every case; another was wrong only on 8192-wide rows (210/252 development, 183/276 held-out) yet **passed the naive and both KernelBench-style checks**; both repaired in one round |
| `sigmoid_gate` | 3/3 | 2/3 | one first attempt wrong on every case, repaired in one round |
| `gdn_decay` | 0/3 | 0/3 | 10 of 15 attempts failed only 3 of 252 development cases: 1x1 inputs where the true output is 1e-8 to 1e-29 and the kernel returned 0, because it computed softplus as `log(1 + exp(v))`. These attempts also passed the three weaker checks. The model did not find the fix in 4 repairs. |

Total: 9/12 trials verified, 6/12 on the first try; 27 model calls, 50,847 tokens in, 30,814 out, $0.0072 at list price; 945 s.

All 9 verified kernels were re-audited under verifier v4.4 (fresh seeds, 282 held-out cases): all still pass (`runs/reaudit-v44-newops`).

`kernels/gdn_decay_log1p.py` is the model's last GDN-decay attempt with one change, `libdevice.log1p(exp(v))` in place of `log(1 + exp(v))`; it passes the full v4.4 audit, so the spec is satisfiable. Whether a decay gate needs 1e-29 to relative precision is debatable (the value feeds `exp(g)`); see [ROADMAP.md](../ROADMAP.md) item 16.
