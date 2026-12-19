"""Neural learners for the sorting environment (Tier N), comparison-oracle mode.

Subcommands (all write into --out, never overwrite an existing directory):
  smoke     tiny end-to-end run to check the installation (CPU or GPU)
  imitate   train a decoder-only transformer on expert trajectories (N1)
  rl        GRPO-style policy-gradient fine-tuning from an imitation checkpoint (N4)
  bestofn   sample N trajectories per input and keep statistics (N2)

The learner sees n and comparison outcomes only (D12). Sequences are
[BOS_n, a_1, (o_1), a_2, (o_2), ..., STOP], where a_t is an operation token and
o_t an outcome token appended by the environment after a comparison.
Evaluation outputs (greedy trajectories per input) are saved as JSON and scored
with sortenv (closure, distances, benchmarks) by scripts/score_neural.py.
"""
from __future__ import annotations

import argparse
import datetime as dt
import itertools
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

ENV_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENV_DIR))
from sortenv import algorithms as A  # noqa: E402
from sortenv.machine import CMP, MOV, SWAP, Machine, replay  # noqa: E402
from sortenv.reward import COST_MODELS, PHIS  # noqa: E402

N_MAX = 8


class Vocab:
    def __init__(self, n_max: int = N_MAX):
        cells = range(2 * n_max)
        self.actions = [(k, i, j) for k in (CMP, SWAP, MOV) for i, j in itertools.permutations(cells, 2)]
        self.actions.append(("STOP",))
        self.n_actions = len(self.actions)
        self.a_index = {a: t for t, a in enumerate(self.actions)}
        self.LT = self.n_actions
        self.GT = self.n_actions + 1
        self.bos0 = self.n_actions + 2           # BOS_n = bos0 + n
        self.PAD = self.bos0 + n_max + 1
        self.size = self.PAD + 1
        self.kind = np.array([a[0] for a in self.actions])
        self.ai = np.array([a[1] if len(a) > 1 else 0 for a in self.actions])
        self.aj = np.array([a[2] if len(a) > 1 else 0 for a in self.actions])
        self.is_stop = np.array([len(a) == 1 for a in self.actions])

    def legal(self, cells: list, n: int) -> np.ndarray:
        """Legal operations for an n-element machine with the given cell contents."""
        nonempty = np.zeros(2 * N_MAX, dtype=bool)
        nonempty[: 2 * n] = [c is not None for c in cells]
        in_range = (self.ai < 2 * n) & (self.aj < 2 * n)
        mask = in_range.copy()
        cmp_ok = nonempty[self.ai] & nonempty[self.aj]
        mov_ok = nonempty[self.aj]
        mask &= np.where(self.kind == CMP, cmp_ok, True)
        mask &= np.where(self.kind == MOV, mov_ok, True)
        mask[self.is_stop] = True
        return mask

    def encode_trajectory(self, n: int, ops: list) -> tuple[list, list]:
        """Tokens and a parallel list marking positions whose NEXT token is an action."""
        toks = [self.bos0 + n]
        for op in ops:
            toks.append(self.a_index[op[:3]])
            if op[0] == CMP:
                toks.append(self.LT if op[3] == "<" else self.GT)
        toks.append(self.a_index[("STOP",)])
        return toks


class Block(nn.Module):
    def __init__(self, d: int, h: int, dropout: float):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.h, self.drop = h, dropout

    def forward(self, x, pad_mask):
        b, t, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(d, dim=2)
        q = q.view(b, t, self.h, d // self.h).transpose(1, 2)
        k = k.view(b, t, self.h, d // self.h).transpose(1, 2)
        v = v.view(b, t, self.h, d // self.h).transpose(1, 2)
        causal = torch.ones(t, t, dtype=torch.bool, device=x.device).tril()
        attn = causal[None, None] & pad_mask[:, None, None, :]
        if hasattr(F, "scaled_dot_product_attention"):
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn,
                                               dropout_p=self.drop if self.training else 0.0)
        else:  # torch < 2.0
            att = (q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
            att = att.masked_fill(~attn, float("-inf")).softmax(-1)
            y = att @ v
        x = x + self.proj(y.transpose(1, 2).reshape(b, t, d))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, vocab_size: int, d: int, layers: int, heads: int, block: int, dropout: float):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, d)
        self.pos = nn.Embedding(block, d)
        self.blocks = nn.ModuleList([Block(d, heads, dropout) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab_size, bias=False)
        self.block = block

    def forward(self, idx, pad_mask):
        t = idx.shape[1]
        x = self.tok(idx) + self.pos(torch.arange(t, device=idx.device))[None]
        for blk in self.blocks:
            x = blk(x, pad_mask)
        return self.head(self.ln(x))


def log_to(path: Path):
    f = open(path, "a", encoding="utf-8")

    def log(msg: str):
        line = f"[{dt.datetime.now().isoformat(timespec='seconds')}] {msg}"
        print(line, flush=True)
        f.write(line + "\n")
        f.flush()
    return log


def manifest(out: Path, cfg: dict, extra: dict | None = None):
    info = {"timestamp": dt.datetime.now().isoformat(timespec="seconds"), "python": sys.version,
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "platform": platform.platform(), "config": cfg}
    if extra:
        info.update(extra)
    (out / "manifest.json").write_text(json.dumps(info, indent=2))


def inputs_for(n: int, count: int | None, rng: np.random.Generator) -> list:
    if count is None:
        return [tuple(p) for p in itertools.permutations(range(1, n + 1))]
    return [tuple(int(v) for v in rng.permutation(n) + 1) for _ in range(count)]


def pad(seqs: list, pad_id: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    t = max(len(s) for s in seqs)
    idx = torch.full((len(seqs), t), pad_id, dtype=torch.long)
    for b, s in enumerate(seqs):
        idx[b, : len(s)] = torch.tensor(s, dtype=torch.long)
    idx = idx.to(device)
    return idx, idx != pad_id


def reward_of(x, ops, cost_model: str, phi: str) -> float:
    res = replay(x, ops)
    if not res.valid:
        return 0.0
    return PHIS[phi](COST_MODELS[cost_model](res.comparisons, res.writes))


@torch.no_grad()
def rollout(model, vocab: Vocab, xs: list, n: int, device, tau: float, greedy: bool,
            t_max: int, gen: torch.Generator | None = None):
    """Generate one trajectory per input. Returns ops lists, token lists,
    positions of action decisions and the legal masks used at those positions."""
    model.eval()
    B = len(xs)
    machines = [Machine(x) for x in xs]
    toks = [[vocab.bos0 + n] for _ in range(B)]
    dec_pos = [[] for _ in range(B)]
    dec_mask = [[] for _ in range(B)]
    done = [False] * B
    for _ in range(t_max + 1):
        active = [b for b in range(B) if not done[b]]
        if not active:
            break
        idx, pm = pad([toks[b] for b in active], vocab.PAD, device)
        logits = model(idx, pm)
        last = pm.sum(1) - 1
        lg = logits[torch.arange(len(active), device=device), last][:, : vocab.n_actions].float()
        masks = np.stack([vocab.legal(machines[b].cells, n) for b in active])
        if len(machines[active[0]].ops) >= t_max:
            pass
        mt = torch.from_numpy(masks).to(device)
        lg = lg.masked_fill(~mt, float("-inf"))
        if greedy:
            choice = lg.argmax(-1)
        else:
            probs = torch.softmax(lg / tau, -1)
            choice = torch.multinomial(probs, 1, generator=gen).squeeze(-1)
        choice = choice.tolist()
        for r, b in enumerate(active):
            a = vocab.actions[choice[r]]
            if len(machines[b].ops) >= t_max:
                a = ("STOP",)
                choice[r] = vocab.a_index[a]
            dec_pos[b].append(len(toks[b]) - 1)
            dec_mask[b].append(masks[r])
            toks[b].append(choice[r])
            if a[0] == "STOP":
                done[b] = True
                continue
            kind, i, j = a
            m = machines[b]
            if kind == CMP:
                lt = m.less(i, j)
                toks[b].append(vocab.LT if lt else vocab.GT)
            elif kind == SWAP:
                m.swap(i, j)
            else:
                m.move(i, j)
    return [m.ops for m in machines], toks, dec_pos, dec_mask


def sequence_logprobs(model, vocab: Vocab, toks, dec_pos, dec_mask, device, tau: float):
    """Sum of log pi_tau(a_t) over decisions, and per-decision log-probs (with grad)."""
    idx, pm = pad(toks, vocab.PAD, device)
    logits = model(idx, pm)[:, :, : vocab.n_actions].float() / tau
    out = []
    for b in range(len(toks)):
        pos = torch.tensor(dec_pos[b], device=device)
        tgt = idx[b, pos + 1]
        mk = torch.from_numpy(np.stack(dec_mask[b])).to(device)
        lg = logits[b, pos].masked_fill(~mk, float("-inf"))
        out.append(torch.log_softmax(lg, -1).gather(1, tgt[:, None]).squeeze(1))
    return out


def evaluate(model, vocab, cfg, device, sets: dict, out: Path, tag: str, log):
    """Greedy trajectories for every evaluation input; saved for scoring."""
    res = {}
    for name, (n, xs) in sets.items():
        trajs = []
        for s in range(0, len(xs), cfg["eval_batch"]):
            ops, *_ = rollout(model, vocab, xs[s: s + cfg["eval_batch"]], n, device, 1.0, True, cfg["t_max"][n])
            trajs.extend(ops)
        rewards = [reward_of(x, o, cfg["cost_model"], cfg["phi"]) for x, o in zip(xs, trajs)]
        valid = [replay(x, o).valid for x, o in zip(xs, trajs)]
        res[name] = {"n": n, "R": float(np.mean(rewards)), "valid": float(np.mean(valid)),
                     "inputs": [list(x) for x in xs], "trajectories": [[list(op) for op in o] for o in trajs]}
        log(f"eval[{tag}] {name}: R={np.mean(rewards):.5f} valid={np.mean(valid):.3f}")
    (out / f"eval_{tag}.json").write_text(json.dumps(res))
    return res


def eval_sets(cfg, rng):
    sets = {}
    for spec in cfg["eval"]:
        sets[spec["name"]] = (spec["n"], inputs_for(spec["n"], spec.get("count"), rng))
    return sets


def build_model(cfg, vocab, device):
    m = cfg["model"]
    return GPT(vocab.size, m["d"], m["layers"], m["heads"], m["block"], m["dropout"]).to(device)


def cmd_imitate(cfg, out: Path, device, log):
    seed = int(cfg["seed"])
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    vocab = Vocab()
    data = []
    for n in cfg["train_n"]:
        xs = inputs_for(n, cfg["train_count"].get(n), rng)
        for x in xs:
            for e in cfg["experts"]:
                data.append(vocab.encode_trajectory(n, A.run(A.EXPERTS[e], x)))
    log(f"imitation data: {len(data)} sequences, max len {max(map(len, data))}")
    model = build_model(cfg, vocab, device)
    log(f"parameters: {sum(p.numel() for p in model.parameters())}")
    tr = cfg["train"]
    opt = torch.optim.AdamW(model.parameters(), lr=tr["lr"], weight_decay=tr["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=tr["lr"], total_steps=tr["steps"], pct_start=0.05)
    action_ids = torch.zeros(vocab.size, dtype=torch.bool)
    action_ids[: vocab.n_actions] = True
    action_ids = action_ids.to(device)
    t0 = time.time()
    for step in range(1, tr["steps"] + 1):
        model.train()
        batch = [data[k] for k in rng.integers(len(data), size=tr["batch"])]
        idx, pm = pad(batch, vocab.PAD, device)
        logits = model(idx[:, :-1], pm[:, :-1])
        tgt = idx[:, 1:].clone()
        tgt[~action_ids[tgt]] = -100       # loss on operation tokens only
        loss = F.cross_entropy(logits.reshape(-1, vocab.size).float(), tgt.reshape(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % tr["log_every"] == 0:
            log(f"step {step} loss {loss.item():.5f} ({time.time() - t0:.0f}s)")
    torch.save({"model": model.state_dict(), "cfg": cfg}, out / "model.pt")
    evaluate(model, vocab, cfg, device, eval_sets(cfg, np.random.default_rng(seed + 1)), out, "final", log)


def load(path: Path, device):
    ck = torch.load(path, map_location=device)
    vocab = Vocab()
    model = build_model(ck["cfg"], vocab, device)
    model.load_state_dict(ck["model"])
    return model, vocab, ck["cfg"]


def cmd_rl(cfg, out: Path, device, log):
    seed = int(cfg["seed"])
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    model, vocab, _ = load(Path(cfg["init_checkpoint"]), device)
    ref, _, _ = load(Path(cfg["init_checkpoint"]), device)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    rl = cfg["rl"]
    opt = torch.optim.AdamW(model.parameters(), lr=rl["lr"], weight_decay=0.0)
    curve = []
    sets = eval_sets(cfg, np.random.default_rng(seed + 1))
    evaluate(model, vocab, cfg, device, sets, out, "start", log)
    t0 = time.time()
    for it in range(1, rl["iterations"] + 1):
        n = int(rng.choice(rl["n_values"]))
        xs0 = inputs_for(n, rl["inputs_per_iter"], rng)
        xs = [x for x in xs0 for _ in range(rl["group"])]
        ops, toks, dpos, dmask = rollout(model, vocab, xs, n, device, rl["tau"], False, cfg["t_max"][n], gen)
        r = np.array([reward_of(x, o, cfg["cost_model"], cfg["phi"]) for x, o in zip(xs, ops)])
        rg = r.reshape(-1, rl["group"])
        adv = ((rg - rg.mean(1, keepdims=True)) / (rg.std(1, keepdims=True) + 1e-6)).reshape(-1)
        model.train()
        lps = sequence_logprobs(model, vocab, toks, dpos, dmask, device, rl["tau"])
        with torch.no_grad():
            lrefs = sequence_logprobs(ref, vocab, toks, dpos, dmask, device, rl["tau"])
        pg, kl, cnt = 0.0, 0.0, 0
        for b in range(len(xs)):
            pg = pg - float(adv[b]) * lps[b].sum()
            d = lrefs[b] - lps[b]
            kl = kl + (torch.exp(d) - d - 1).sum()
            cnt += len(lps[b])
        loss = (pg + rl["beta"] * kl) / cnt
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        curve.append({"iter": it, "n": n, "mean_reward": float(r.mean()), "valid": float((r > 0).mean()),
                      "kl_per_token": float(kl.item() / cnt)})
        if it % rl["log_every"] == 0:
            log(f"iter {it} n={n} mean r {r.mean():.5f} valid {(r > 0).mean():.3f} "
                f"kl/tok {kl.item() / cnt:.4f} ({time.time() - t0:.0f}s)")
        if it % rl["eval_every"] == 0 and it < rl["iterations"]:
            evaluate(model, vocab, cfg, device, sets, out, f"iter{it}", log)
    (out / "curve.json").write_text(json.dumps(curve))
    torch.save({"model": model.state_dict(), "cfg": _ckcfg(cfg)}, out / "model.pt")
    evaluate(model, vocab, cfg, device, sets, out, "final", log)


def _ckcfg(cfg):
    ck = torch.load(Path(cfg["init_checkpoint"]), map_location="cpu")["cfg"]
    return ck


def cmd_bestofn(cfg, out: Path, device, log):
    """For each input, sample N trajectories at temperature tau; keep counts per distinct trajectory."""
    seed = int(cfg["seed"])
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    model, vocab, _ = load(Path(cfg["checkpoint"]), device)
    res = {}
    for spec in cfg["sample"]:
        n, N, tau = spec["n"], spec["N"], spec["tau"]
        xs = inputs_for(n, spec.get("count"), np.random.default_rng(seed + n))
        per_input = []
        for x in xs:
            counts = {}
            for s in range(0, N, cfg["eval_batch"]):
                ops, *_ = rollout(model, vocab, [x] * min(cfg["eval_batch"], N - s), n, device, tau, False,
                                  cfg["t_max"][n], gen)
                for o in ops:
                    key = json.dumps([list(op) for op in o])
                    counts[key] = counts.get(key, 0) + 1
            per_input.append({"x": list(x), "counts": counts})
        res[f"n{n}_N{N}_tau{tau}"] = {"n": n, "N": N, "tau": tau, "per_input": per_input}
        log(f"best-of-N n={n} N={N} tau={tau}: {len(xs)} inputs")
    (out / "bestofn.json").write_text(json.dumps(res))


def cmd_smoke(cfg, out: Path, device, log):
    cfg = json.loads(json.dumps(cfg))
    cfg["train"]["steps"] = 30
    cfg["train"]["log_every"] = 10
    cfg["eval"] = [{"name": "n4", "n": 4}]
    cmd_imitate(cfg, out, device, log)
    rcfg = {**cfg, "init_checkpoint": str(out / "model.pt"),
            "rl": {"lr": 1e-5, "iterations": 3, "n_values": [4], "inputs_per_iter": 4, "group": 4,
                   "tau": 1.0, "beta": 0.02, "log_every": 1, "eval_every": 100}}
    sub = out / "rl"
    sub.mkdir()
    cmd_rl(rcfg, sub, device, log)
    log("SMOKE OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["smoke", "imitate", "rl", "bestofn"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--override", nargs="*", default=[], help="key=value (yaml) top-level overrides")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    for kv in args.override:
        k, v = kv.split("=", 1)
        cfg[k] = yaml.safe_load(v)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log = log_to(out / "run.log")
    log(f"command={args.command} device={device}")
    manifest(out, cfg)
    try:
        {"smoke": cmd_smoke, "imitate": cmd_imitate, "rl": cmd_rl, "bestofn": cmd_bestofn}[args.command](
            cfg, out, device, log)
        log("DONE")
    except Exception as e:  # keep the traceback in the run log
        import traceback
        log("FAILED: " + repr(e))
        log(traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
