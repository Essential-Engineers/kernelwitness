"""T-SPEC-1 / T-SPEC-2: built-in specs load and generate every grid point; malformed specs are rejected."""
import pytest
import torch

from kw import spec as S

pytestmark = pytest.mark.gpu


def test_builtin_specs():
    # 10 development ops + 5 held-out ops (added 7 Dec, never used to tune prompts)
    assert len(S.builtin_specs()) == 15


@pytest.mark.parametrize("name", sorted(S.builtin_specs()))
def test_spec_valid_and_grid_generates(cuda, name):
    spec = S.load_spec(name)
    S.validate_spec(spec)
    cases = list(S.dev_cases(spec)) + list(S.acceptance_cases(spec, 7))
    seen = set()
    for c in cases:
        key = (tuple(sorted(c["dims"].items())), c["dtype"], c["dist"], c["layout"])
        if key in seen or c["dims"]["M"] * c["dims"]["N"] > 2_000_000:
            continue
        seen.add(key)
        x = S.make_inputs(spec, c["dims"], S.DTYPES[c["dtype"]], c["dist"], c["layout"], c["seed"])
        ref = spec.ground_truth(x)
        if c["dist"] in ("normal", "uniform", "scaled3", "tiny"):
            assert bool(torch.isfinite(ref).all()), (name, c)
        if c["layout"] != "contiguous" and min(c["dims"]["M"], c["dims"]["N"]) > 1:
            assert any(t.dim() == 2 and not t.is_contiguous() for t in x if t.is_floating_point())


def test_acceptance_seeds_differ_per_audit():
    spec = S.load_spec("softmax")
    a = [c["seed"] for c in S.acceptance_cases(spec, 1)]
    b = [c["seed"] for c in S.acceptance_cases(spec, 2)]
    assert len(set(a)) == len(a) and not set(a) & set(b)
    dev_shapes = {(c["dims"]["M"], c["dims"]["N"]) for c in S.dev_cases(spec)}
    acc_shapes = {(c["dims"]["M"], c["dims"]["N"]) for c in S.acceptance_cases(spec, 1)}
    assert not dev_shapes & acc_shapes, "held-out shapes must not appear in the development grid"


BAD_SPECS = {
    "no_data_arg": ("from kw.spec import Arg, OpSpec\nclass X(OpSpec):\n    name='x'\n    task='t'\n"
                    "    args=(Arg('w', ('N',), role='weight'),)\n    def reference(self, w):\n        return w\n",
                    "role='data'"),
    "crashes": ("from kw.spec import Arg, OpSpec\nclass X(OpSpec):\n    name='x'\n    task='t'\n"
                "    args=(Arg('x', ('M','N')),)\n    def reference(self, x):\n        return x @ x\n", "crashed"),
    "non_tensor": ("from kw.spec import Arg, OpSpec\nclass X(OpSpec):\n    name='x'\n    task='t'\n"
                   "    args=(Arg('x', ('M','N')),)\n    def reference(self, x):\n        return 1.0\n", "expected a tensor"),
    "nondeterministic": ("import torch\nfrom kw.spec import Arg, OpSpec\nclass X(OpSpec):\n    name='x'\n    task='t'\n"
                         "    args=(Arg('x', ('M','N')),)\n    def reference(self, x):\n        return x + torch.rand_like(x)\n",
                         "not deterministic"),
    "nonfinite": ("import torch\nfrom kw.spec import Arg, OpSpec\nclass X(OpSpec):\n    name='x'\n    task='t'\n"
                  "    args=(Arg('x', ('M','N')),)\n    def reference(self, x):\n        return x / 0.0\n", "non-finite"),
    "bad_dtype": ("from kw.spec import Arg, OpSpec\nclass X(OpSpec):\n    name='x'\n    task='t'\n    dtypes=('int8',)\n"
                  "    args=(Arg('x', ('M','N')),)\n    def reference(self, x):\n        return x\n", "unsupported dtypes"),
    "undefined_dim": ("from kw.spec import Arg, OpSpec\nclass X(OpSpec):\n    name='x'\n    task='t'\n"
                      "    args=(Arg('x', ('M','K')),)\n    def reference(self, x):\n        return x\n", "undefined dim"),
}


@pytest.mark.parametrize("case", sorted(BAD_SPECS))
def test_malformed_specs_rejected(cuda, tmp_path, case):
    src, msg = BAD_SPECS[case]
    p = tmp_path / f"{case}.py"
    p.write_text(src)
    with pytest.raises(S.SpecError, match=msg):
        S.validate_spec(S.load_spec(str(p)))


def test_acceptance_shapes_fresh_per_audit_and_include_a_large_case():
    spec = S.load_spec("softmax")
    shapes = [{(c["dims"]["M"], c["dims"]["N"]) for c in S.acceptance_cases(spec, seed)} for seed in range(20)]
    assert len({frozenset(x) for x in shapes}) == 20, "every audit draws new held-out shapes"
    for seed in range(20):
        large = [c for c in S.acceptance_cases(spec, seed) if c.get("large")]
        assert len(large) == len(spec.dtypes)  # v4: one large case per dtype
        elems = large[0]["dims"]["M"] * large[0]["dims"]["N"]
        assert 2**22 // 2 <= elems <= 2**26


def test_v44_every_audit_covers_the_round5_holes():
    """Red-team round 5 (v4.3): no case had M > 65535 with N > 480, and -inf cases were contiguous only."""
    sm, rms = S.load_spec("softmax"), S.load_spec("rmsnorm")
    for seed in range(50):
        for spec in (sm, rms):
            cases = list(S.acceptance_cases(spec, seed))
            assert all(c["dims"]["M"] * c["dims"]["N"] <= S.ACC_MAX_ELEMS for c in cases)
            assert sum(c["dims"]["M"] > 65535 and c["dims"]["N"] > 480 for c in cases) == len(spec.dtypes)
        masked = {c["layout"] for c in S.acceptance_cases(sm, seed) if c["dist"] == "masked"}
        assert {"contiguous", "transposed"} <= masked and masked & {"sliced", "strided2"}
