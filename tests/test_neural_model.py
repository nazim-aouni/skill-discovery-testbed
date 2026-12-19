"""Model-side checks of models/training/sd_neural.py (needs torch; skipped without it)."""
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models" / "training"))
import sd_neural as S  # noqa: E402
from neural_tokens import PREFIX_LEN, Vocab  # noqa: E402
from sortenv import algorithms as A  # noqa: E402
from sortenv.machine import replay  # noqa: E402

DEV = torch.device("cpu")


def tiny(vocab, seed=0):
    torch.manual_seed(seed)
    return S.GPT(vocab.size, d=32, layers=2, heads=4).to(DEV).eval()


def test_kv_cache_matches_full_forward():
    v = Vocab(8)
    m = tiny(v)
    x = (4, 2, 3, 1, 5)
    toks = torch.tensor([v.encode(5, A.run(A.EXPERTS["merge"], x), 2)])
    with torch.no_grad():
        full = m(toks)
        cache = m.new_cache(1, toks.shape[1], DEV, torch.float32)
        inc = [m(toks[:, :PREFIX_LEN], cache, 0)]
        for p in range(PREFIX_LEN, toks.shape[1]):
            inc.append(m(toks[:, p:p + 1], cache, p))
        inc = torch.cat(inc, 1)
    assert torch.allclose(full, inc, atol=1e-4)


def test_rollout_well_formed_and_logprobs_consistent():
    v = Vocab(8)
    m = tiny(v, 1)
    rng = np.random.default_rng(0)
    xs = [tuple(int(t) for t in rng.permutation(6) + 1) for _ in range(6)]
    g = torch.Generator().manual_seed(0)
    ro = S.rollout(m, v, xs, 6, rng.integers(0, 3, size=6), DEV, 1.0, False, 30, g, None, record=True)
    for x, ops in zip(xs, ro["ops"]):
        assert replay(x, ops).well_formed
    tt, dd, ll = (torch.from_numpy(ro[k]) for k in ("tokens", "decision", "legal"))
    with torch.no_grad():
        lp = S.decision_logprobs(m, tt, dd, ll, 1.0, DEV, None)
    assert torch.isfinite(lp).all()
    assert (lp[~dd[:, 1:]] == 0).all() and (lp[dd[:, 1:]] <= 0).all()
    # greedy rollout picks the arg-max of the masked distribution at every decision
    ro_g = S.rollout(m, v, xs, 6, 0, DEV, 1.0, True, 30, None, None, record=True)
    tt, dd, ll = (torch.from_numpy(ro_g[k]) for k in ("tokens", "decision", "legal"))
    with torch.no_grad():
        logits = m(tt[:, :-1]).masked_fill(~ll[:, 1:], float("-inf"))
    assert (logits.argmax(-1)[dd[:, 1:]] == tt[:, 1:][dd[:, 1:]]).all()


def test_imitation_interrupt_and_resume(tmp_path, monkeypatch):
    cfg = S.smoke_config()
    cfg["train"]["steps"] = 6
    out = tmp_path / "imit"
    out.mkdir()
    log = S.log_to(out / "run.log")
    S._STOP["flag"] = True                       # stop after the first step
    with pytest.raises(S.Interrupted):
        S.cmd_imitate(cfg, out, DEV, log)
    assert (out / "ckpt_last.pt").exists() and S.get_status(out)["step"] == 1
    S._STOP["flag"] = False
    S.cmd_imitate(cfg, out, DEV, log)            # resumes at step 1 and finishes
    assert (out / "model.pt").exists() and not (out / "ckpt_last.pt").exists()
    assert "resumed from ckpt_last.pt at step 1/6" in (out / "run.log").read_text()
    assert (out / "eval_final.json").exists()
