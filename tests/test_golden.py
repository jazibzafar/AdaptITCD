"""Golden test: the IO/config redesign must not change what gets built or how it trains.

The files in tests/golden/ were recorded with the pre-redesign code (step 0 of
docs/io_config_redesign.md) in the `dl4rest` env (torch 2.14.1). Numbers are only comparable
within one torch version; the test refuses to compare across versions. For every backbone x method x {scratch, pretrained} this checks the
state dict right after build + adaptation (exact), the optimizer param groups (exact), and the
losses/LRs of the first training steps (tight tolerance; CPU float math).

Record (only when a change of behaviour is intended, and say so in the commit):
    GOLDEN_RECORD=1 pytest tests/test_golden.py
"""

import json
import math
import os

import pytest
from golden_observe import GOLDEN_ARCHS, GOLDEN_METHODS, golden_path, observe

RECORD = os.environ.get("GOLDEN_RECORD") == "1"
LOSS_RTOL = 1e-5

CASES = [
    pytest.param(a, m, p, marks=pytest.mark.slow) if a != "resnet50" else (a, m, p)
    for a in GOLDEN_ARCHS
    for m in GOLDEN_METHODS
    for p in (False, True)
]


def _close(a: float, b: float, rtol: float) -> bool:
    return math.isclose(a, b, rel_tol=rtol, abs_tol=1e-9)


def _diff_prefixes(got: dict, want: dict) -> list[str]:
    """Module prefixes whose keys or values differ (for a readable failure)."""
    out = []
    for p in sorted(set(got) | set(want)):
        if got.get(p) != want.get(p):
            out.append(
                p
                if p in got and p in want
                else f"{p} (only in {'new' if p in got else 'golden'})"
            )
    return out


@pytest.mark.parametrize("arch,method,pretrained", CASES)
def test_matches_golden(arch, method, pretrained, tmp_path):
    got = observe(arch, method, pretrained, str(tmp_path))
    path = golden_path(arch, method, pretrained)

    if RECORD:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(got, f, indent=1, sort_keys=True)
        pytest.skip(f"recorded {os.path.basename(path)}")

    if not os.path.exists(path):
        pytest.fail(f"no golden file {path}; record with GOLDEN_RECORD=1")
    with open(path) as f:
        want = json.load(f)
    # Inits and CPU kernels differ between torch versions, so a mismatch there says nothing about
    # the code. Re-record from the unchanged pre-redesign commit in the new env instead.
    assert got["torch"] == want["torch"], (
        f"golden recorded with torch {want['torch']}, running {got['torch']}: "
        "re-record from the pre-redesign code in this env (see module docstring)"
    )

    # 1. State dict after build + adaptation: exact.
    g_state, w_state = got["state"], want["state"]
    assert g_state["num_keys"] == w_state["num_keys"], (
        "number of state-dict keys changed"
    )
    assert g_state["keys_sha"] == w_state["keys_sha"], (
        "state-dict key layout changed in: "
        f"{_diff_prefixes(g_state['prefixes'], w_state['prefixes'])}"
    )
    assert g_state["values_sha"] == w_state["values_sha"], (
        "initial weights changed in: "
        f"{_diff_prefixes(g_state['prefixes'], w_state['prefixes'])}"
    )

    # 2. Optimizer param groups: exact membership, LR and weight decay.
    assert got["param_groups"] == want["param_groups"]

    # 3. First training steps: LRs exact, losses within LOSS_RTOL.
    assert len(got["train"]) == len(want["train"])
    for i, (g, w) in enumerate(zip(got["train"], want["train"])):
        assert g["lrs"] == w["lrs"], f"step {i}: learning rates differ"
        assert set(g["losses"]) == set(w["losses"]), f"step {i}: loss names differ"
        bad = {
            k: (g["losses"][k], w["losses"][k])
            for k in w["losses"]
            if not _close(g["losses"][k], w["losses"][k], LOSS_RTOL)
        }
        assert not bad, f"step {i}: losses differ (new, golden): {bad}"
