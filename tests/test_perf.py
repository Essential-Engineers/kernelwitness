"""Perf-repair acceptance rule and the GPU gate classification (no GPU needed)."""
from kw import measure as M
from kw import perf as PF


def _cfg(layout, vs_inc, verdict, correct=True):
    return {"shape": {"M": 16384, "N": 4096}, "dtype": "float16", "layout": layout, "correct": correct,
            "speedup": {"vs_compile": 1.0, "vs_incumbent": vs_inc}, "vs_incumbent_verdict": verdict,
            "vs_incumbent_blocks": {"faster": [vs_inc] * 3, "slower": [vs_inc] * 3,
                                    "within noise": [0.99, 1.0, 1.02]}[verdict],
            "variants": {"candidate": {"median_ms": 1.0, "gbps": 500, "pct_peak": 50}, "compile": {"median_ms": 1.0}}}


def _timing(*cfgs, valid=True, contended=False):
    return {"valid": valid, "contended": contended, "configs": list(cfgs), "gpu_condition": "idle"}


def test_accepts_real_gain_without_regression():
    ok, why = PF.accept(_timing(_cfg("contiguous", 1.0, "within noise"), _cfg("transposed", 3.0, "faster")))
    assert ok and "transposed" in why


def test_rejects_regression_elsewhere():
    ok, why = PF.accept(_timing(_cfg("contiguous", 0.9, "slower"), _cfg("transposed", 3.0, "faster")))
    assert not ok and "slower" in why


def test_rejects_gain_inside_noise_band():
    ok, _ = PF.accept(_timing(_cfg("contiguous", 1.02, "within noise"), _cfg("transposed", 1.02, "within noise")))
    assert not ok


def test_rejects_contended_or_invalid_or_wrong():
    good = (_cfg("contiguous", 1.0, "within noise"), _cfg("transposed", 3.0, "faster"))
    assert not PF.accept(_timing(*good, contended=True))[0]
    assert not PF.accept(_timing(*good, valid=False))[0]
    assert not PF.accept(_timing(_cfg("contiguous", 1.0, "within noise", correct=False), good[1]))[0]
    assert not PF.accept(None)[0]


def _gate(monkeypatch, utils, others):
    states = iter([{"util_pct": u, "other_processes": others, "temp_c": 50, "sm_clock_mhz": 2000, "power_w": 80,
                    "mem_used_mib": 1000} for u in utils])
    monkeypatch.setattr(M, "gpu_state", lambda: next(states))
    monkeypatch.setattr(M.time, "sleep", lambda s: None)
    return M.idle_gate(seconds=len(utils) * 0.5)["condition"]


def test_gate_idle_quiet_shared_contended(monkeypatch):
    assert _gate(monkeypatch, [0, 1, 2, 0], []) == "idle"
    assert _gate(monkeypatch, [3, 2, 4, 3], ["123, /usr/bin/python3, 800 MiB"]) == "quiet_shared"
    assert _gate(monkeypatch, [3, 2, 40, 3], []) == "contended"        # one spike above 10%
    assert _gate(monkeypatch, [8, 9, 7, 9], ["1, x, 1 MiB"]) == "contended"  # median above 5%


def test_noise_band_verdicts():
    assert M.verdict_from_blocks([0.36, 0.38, 0.40]) == "slower"   # spread > 3% but all clearly slower
    assert M.verdict_from_blocks([1.5, 1.6, 1.45]) == "faster"
    assert M.verdict_from_blocks([0.98, 1.05, 1.01]) == "within noise"
