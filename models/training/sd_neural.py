"""Neural learners for the sorting environment (Tier N), comparison-oracle mode. Version 2.

Subcommands (each writes into --out; an existing --out is RESUMED, a finished one is skipped):
  smoke     tiny end-to-end run (imitation -> RL -> best-of-N) to check the installation
  imitate   train a decoder-only transformer on expert trajectories (N1)
  rl        GRPO-style policy-gradient fine-tuning from an imitation checkpoint (N4)
  bestofn   sample N trajectories per input and keep counts (N2, model-relative reachability)

Changes from version 1 (kept as sd_neural_v1.py for the earlier configs; the neural model implementation):
  * split action tokens [op][cell_i][cell_j] + index-shift augmentation (neural_tokens.py),
    so lengths n > n_max can be evaluated (OOD) with trained cell tokens;
  * rotary position encoding (RoPE) instead of learned absolute positions;
  * causal attention without a padding mask (right padding), so PyTorch can use its
    memory-efficient attention kernels; KV cache during rollouts;
  * disjoint train / held-out (IID) / OOD input splits, saved with the run (splits.json.gz)
    and reused by RL and best-of-N runs from that checkpoint;
  * mixed precision (bf16 on Ampere+, fp16 + grad scaler on T4), gradient accumulation,
    length-bucketed micro-batches;
  * resumable runs: checkpoint every few minutes and on SIGTERM/SIGINT (exit code 3),
    per-set evaluation files, status.json with the phase of the run.

The learner sees only the array's cell range and comparison outcomes (D12).
Evaluation outputs (greedy trajectories per input) are scored by scripts/score_neural.py.
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import json
import math
import os
import platform
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

HERE = Path(__file__).resolve().parent
ENV_DIR = HERE.parent
sys.path.insert(0, str(ENV_DIR))
sys.path.insert(0, str(HERE))
from sortenv import algorithms as A  # noqa: E402
from sortenv.machine import replay  # noqa: E402
from sortenv.reward import COST_MODELS, PHIS  # noqa: E402
from neural_tokens import (PREFIX_LEN, RolloutState, Vocab, array_hash, eval_inputs,  # noqa: E402
                           make_splits, max_tokens, splits_from_json, splits_to_json, t_max_for)

VERSION = "2.0"
EXIT_INTERRUPTED = 3

_STOP = {"flag": False}


def _on_signal(signum, frame):
    if _STOP["flag"] and signum == signal.SIGINT:   # second Ctrl-C: stop immediately
        raise KeyboardInterrupt
    _STOP["flag"] = True


def stop_requested() -> bool:
    return _STOP["flag"]


class Interrupted(Exception):
    pass


class Rotary(nn.Module):
    def __init__(self, dh: int, base: float):
        super().__init__()
        self.register_buffer("inv", 1.0 / (base ** (torch.arange(0, dh, 2).float() / dh)), persistent=False)

    def forward(self, pos: torch.Tensor):
        f = torch.outer(pos.float(), self.inv)
        return f.cos(), f.sin()


def apply_rope(x, cos, sin):
    x1, x2 = x[..., 0::2], x[..., 1::2]
    c, s = cos[None, None].to(x.dtype), sin[None, None].to(x.dtype)
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2)


class KVCache:
    def __init__(self, layers, batch, heads, length, dh, device, dtype):
        self.k = torch.empty(layers, batch, heads, length, dh, device=device, dtype=dtype)
        self.v = torch.empty_like(self.k)
        self.length = length


class Block(nn.Module):
    def __init__(self, d: int, h: int, dropout: float):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.h, self.drop = h, dropout

    def forward(self, x, cos, sin, cache: KVCache | None = None, layer: int = 0, pos0: int = 0):
        b, t, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(d, dim=2)
        q = q.view(b, t, self.h, d // self.h).transpose(1, 2)
        k = k.view(b, t, self.h, d // self.h).transpose(1, 2)
        v = v.view(b, t, self.h, d // self.h).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        drop = self.drop if self.training else 0.0
        if cache is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=drop)
        else:
            cache.k[layer, :, :, pos0:pos0 + t] = k.to(cache.k.dtype)
            cache.v[layer, :, :, pos0:pos0 + t] = v.to(cache.v.dtype)
            kk = cache.k[layer, :, :, :pos0 + t].to(q.dtype)
            vv = cache.v[layer, :, :, :pos0 + t].to(q.dtype)
            if t == 1:      # one new token attends to every cached position
                y = F.scaled_dot_product_attention(q, kk, vv)
            else:           # prefill from position 0
                assert pos0 == 0, "multi-token cache writes only at position 0"
                y = F.scaled_dot_product_attention(q, kk, vv, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).reshape(b, t, d))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    """Decoder-only transformer with rotary positions (no maximum length)."""

    def __init__(self, vocab_size: int, d: int, layers: int, heads: int, dropout: float = 0.0,
                 rope_base: float = 10000.0):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, d)
        self.rot = Rotary(d // heads, rope_base)
        self.blocks = nn.ModuleList([Block(d, heads, dropout) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab_size, bias=False)
        self.d, self.heads, self.layers = d, heads, layers

    def forward(self, idx, cache: KVCache | None = None, pos0: int = 0):
        t = idx.shape[1]
        cos, sin = self.rot(torch.arange(pos0, pos0 + t, device=idx.device))
        x = self.tok(idx)
        for li, blk in enumerate(self.blocks):
            x = blk(x, cos, sin, cache, li, pos0)
        return self.head(self.ln(x))

    def new_cache(self, batch, length, device, dtype):
        return KVCache(self.layers, batch, self.heads, length, self.d // self.heads, device, dtype)


def build_model(cfg, vocab: Vocab, device):
    m = cfg["model"]
    return GPT(vocab.size, m["d"], m["layers"], m["heads"], m.get("dropout", 0.0),
               m.get("rope_base", 10000.0)).to(device)


def amp_dtype(cfg, device):
    p = cfg.get("precision", "auto")
    if device.type != "cuda" or p == "fp32":
        return None
    if p == "bf16" or (p == "auto" and torch.cuda.get_device_capability(device)[0] >= 8):
        return torch.bfloat16
    return torch.float16


def autocast(device, dtype):
    if dtype is None:
        return torch.autocast(device_type=device.type, enabled=False)
    return torch.autocast(device_type=device.type, dtype=dtype)


def grad_scaler(dtype):
    enabled = dtype == torch.float16
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):  # older torch
        return torch.cuda.amp.GradScaler(enabled=enabled)


def log_to(path: Path):
    f = open(path, "a", encoding="utf-8")

    def log(msg: str):
        line = f"[{dt.datetime.now().isoformat(timespec='seconds')}] {msg}"
        print(line, flush=True)
        f.write(line + "\n")
        f.flush()
    return log


def write_json(path: Path, obj, gz: bool = False):
    tmp = path.with_name(path.name + ".tmp")
    data = json.dumps(obj).encode()
    tmp.write_bytes(gzip.compress(data) if gz else data)
    os.replace(tmp, path)


def read_json(path: Path):
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)


def save_atomic(obj, path: Path):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def set_status(out: Path, phase: str, **extra):
    write_json(out / "status.json", {"phase": phase, "time": dt.datetime.now().isoformat(timespec="seconds"),
                                     **extra})


def get_status(out: Path) -> dict:
    f = out / "status.json"
    return json.loads(f.read_text()) if f.exists() else {}


def manifest(out: Path, cfg: dict, extra: dict | None = None):
    info = {"timestamp": dt.datetime.now().isoformat(timespec="seconds"), "sd_neural_version": VERSION,
            "python": sys.version, "torch": torch.__version__, "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "platform": platform.platform(), "config": cfg}
    if extra:
        info.update(extra)
    (out / "manifest.json").write_text(json.dumps(info, indent=2))


def reward_of(x, ops, cost_model: str, phi: str) -> float:
    res = replay(x, ops)
    if not res.valid:
        return 0.0
    return PHIS[phi](COST_MODELS[cost_model](res.comparisons, res.writes))


def n_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def rollout(model, vocab: Vocab, xs: list, n: int, shifts, device, tau: float, greedy: bool,
            t_max: int, gen: torch.Generator | None, amp, record: bool = False):
    """Generate one episode per input with a KV cache (lock-step, one token per step).

    Returns dict(ops, and if record: tokens (B, L), decision (B, L), legal (B, L, V)).
    decision[:, p] marks token positions sampled by the model; legal[:, p] is the mask
    used for that sample (all True at non-decision positions).
    """
    model.eval()
    st = RolloutState(vocab, xs, n, shifts, t_max)
    B, L = len(xs), max_tokens(t_max)
    cache = model.new_cache(B, L, device, amp if amp is not None else torch.float32)
    with autocast(device, amp):
        logits = model(torch.from_numpy(st.prefix).to(device), cache, 0)[:, -1]
    pos = PREFIX_LEN
    legal_steps, dec_steps = [], []
    while True:
        legal, dec = st.masks()
        lg = logits.float().masked_fill(~torch.from_numpy(legal).to(device), float("-inf"))
        if greedy:
            choice = lg.argmax(-1)
        else:
            choice = torch.multinomial(torch.softmax(lg / tau, -1), 1, generator=gen).squeeze(-1)
        choice = choice.cpu().numpy()
        st.step(choice)
        if record:
            legal = legal.copy()
            legal[~dec] = True
            legal_steps.append(legal)
            dec_steps.append(dec)
        if st.done:
            break
        if pos >= L:
            raise RuntimeError("token budget exceeded (t_max inconsistent with max_tokens)")
        with autocast(device, amp):
            logits = model(torch.from_numpy(choice).to(device)[:, None], cache, pos)[:, -1]
        pos += 1
    out = {"ops": st.ops}
    if record:
        toks = st.tokens()
        dec = np.zeros(toks.shape, dtype=bool)
        dec[:, PREFIX_LEN:] = np.stack(dec_steps, axis=1)
        legal = np.ones(toks.shape + (vocab.size,), dtype=bool)
        legal[:, PREFIX_LEN:] = np.stack(legal_steps, axis=1)
        out.update(tokens=toks, decision=dec, legal=legal)
    return out


def decision_logprobs(model, toks, dec, legal, tau: float, device, amp):
    """Per-position log pi_tau(token) at decision positions (0 elsewhere), with grad."""
    with autocast(device, amp):
        logits = model(toks[:, :-1])
    logits = logits.float() / tau
    logits = logits.masked_fill(~legal[:, 1:], float("-inf"))
    lp = torch.log_softmax(logits, -1).gather(-1, toks[:, 1:, None]).squeeze(-1)
    return torch.where(dec[:, 1:], lp, torch.zeros_like(lp))


def evaluate(model, vocab, cfg, device, amp, sets: list, out: Path, tag: str, log, seed: int, splits):
    """Greedy trajectories for every evaluation input; one file per set, merged at the end.

    Resumable: sets already written under eval_<tag>_parts/ are skipped.
    """
    parts = out / f"eval_{tag}_parts"
    parts.mkdir(exist_ok=True)
    res = {}
    for spec in sets:
        name, n = spec["name"], int(spec["n"])
        f = parts / f"{name}.json"
        if f.exists():
            res[name] = json.loads(f.read_text())
            continue
        if stop_requested():
            raise Interrupted
        xs = eval_inputs(splits, spec, seed)
        t_max = t_max_for(n, cfg["t_max"])
        bs = int(spec.get("batch", cfg.get("eval_batch", 128)))
        shift = int(spec.get("shift", cfg.get("eval_shift", 0)))
        t0, trajs = time.time(), []
        for s in range(0, len(xs), bs):
            trajs.extend(rollout(model, vocab, xs[s:s + bs], n, shift, device, 1.0, True, t_max, None, amp)["ops"])
            if stop_requested():
                raise Interrupted
        rewards = [reward_of(x, o, cfg["cost_model"], cfg["phi"]) for x, o in zip(xs, trajs)]
        valid = [replay(x, o).valid for x, o in zip(xs, trajs)]
        d = {"n": n, "split": spec["split"], "shift": shift, "R": float(np.mean(rewards)),
             "valid": float(np.mean(valid)), "inputs": [list(x) for x in xs],
             "trajectories": [[list(op) for op in o] for o in trajs]}
        write_json(f, d)
        res[name] = d
        log(f"eval[{tag}] {name} (n={n}, {spec['split']}, {len(xs)} inputs): R={d['R']:.5f} "
            f"valid={d['valid']:.3f} ({time.time() - t0:.0f}s)")
    write_json(out / f"eval_{tag}.json", res)
    return res


class SeqData:
    """Canonical (shift 0) token sequences stored flat; shifted and padded per micro-batch."""

    def __init__(self, toks: np.ndarray, offsets: np.ndarray, ns: np.ndarray):
        self.toks, self.offsets, self.ns = toks, offsets, ns
        self.lens = np.diff(offsets)

    def __len__(self):
        return len(self.ns)

    def batch(self, ids, vocab: Vocab, rng: np.random.Generator | None):
        L = int(self.lens[ids].max())
        arr = np.full((len(ids), L), vocab.PAD, dtype=np.int64)
        for r, k in enumerate(ids):
            arr[r, :self.lens[k]] = self.toks[self.offsets[k]:self.offsets[k + 1]]
        if rng is not None:  # index-shift augmentation, b ~ U{0, ..., N_ABS - n}
            b = rng.integers(0, vocab.n_abs - self.ns[ids] + 1)
            arr = vocab.shift(arr, b)
        return arr


def build_dataset(cfg, splits, vocab: Vocab, out: Path, log) -> SeqData:
    cache = out / "dataset.npz"
    if cache.exists():
        z = np.load(cache)
        log(f"imitation data: loaded {len(z['ns'])} sequences from dataset.npz (hash {z['hash']})")
        return SeqData(z["toks"], z["offsets"], z["ns"])
    t0, chunks, ns, offsets = time.time(), [], [], [0]
    for n in sorted(int(k) for k in cfg["data"]["train"]):
        for x in splits[n]["train"]:
            for e in cfg["experts"]:
                t = np.asarray(vocab.encode(n, A.run(A.EXPERTS[e], x), 0), dtype=np.int16)
                chunks.append(t)
                ns.append(n)
                offsets.append(offsets[-1] + len(t))
        log(f"  n={n}: {len(splits[n]['train'])} inputs x {len(cfg['experts'])} experts ({time.time() - t0:.0f}s)")
    toks, offsets, ns = np.concatenate(chunks), np.asarray(offsets, np.int64), np.asarray(ns, np.int16)
    h = array_hash(toks, offsets, ns)
    np.savez(cache, toks=toks, offsets=offsets, ns=ns, hash=h)
    lens = np.diff(offsets)
    log(f"imitation data: {len(ns)} sequences, {len(toks)} tokens, max len {lens.max()}, "
        f"mean len {lens.mean():.0f}, hash {h}")
    return SeqData(toks, offsets, ns)


class _ChunkCache:
    """Micro-batch g (global count): length-bucketed chunks, shuffled per epoch.

    Deterministic in (seed, g), so a resumed run sees exactly the batches it would have seen.
    Sequences are sorted by length with a random tie-break, cut into chunks of micro_batch
    sequences (little padding), and the chunk order is reshuffled every epoch.
    """

    def __init__(self, data: SeqData, mb: int, seed: int):
        rng0 = np.random.default_rng([seed, 31337])
        order = np.argsort(data.lens + rng0.random(len(data)), kind="stable")
        self.chunks = [order[i:i + mb] for i in range(0, len(order), mb)]
        self.seed = seed

    def get(self, g: int) -> np.ndarray:
        epoch, k = divmod(g, len(self.chunks))
        perm = np.random.default_rng([self.seed, 4242, epoch]).permutation(len(self.chunks))
        return self.chunks[perm[k]]


def cmd_imitate(cfg, out: Path, device, log):
    seed = int(cfg["seed"])
    torch.manual_seed(seed)
    vocab = Vocab(cfg["n_abs"])
    amp = amp_dtype(cfg, device)
    # splits: created once, then always read back
    sp_file = out / "splits.json.gz"
    if sp_file.exists():
        splits = splits_from_json(read_json(sp_file)["splits"])
    else:
        splits = make_splits(cfg["data"]["train"], cfg["eval"], seed)
        write_json(sp_file, {"seed": seed, "splits": splits_to_json(splits)}, gz=True)
    for n, s in sorted(splits.items()):
        log(f"split n={n}: train {len(s['train'])}, heldout {len(s['heldout'])}, ood {len(s['ood'])}")
    model = build_model(cfg, vocab, device)
    log(f"parameters: {n_params(model)} (vocab {vocab.size}, N_ABS {vocab.n_abs}, precision {amp})")
    tr = cfg["train"]
    steps, batch, mb = int(tr["steps"]), int(tr["batch"]), int(tr.get("micro_batch", tr["batch"]))
    assert batch % mb == 0, "batch must be a multiple of micro_batch"
    accum = batch // mb

    if not (out / "model.pt").exists():
        data = build_dataset(cfg, splits, vocab, out, log)
        chunks = _ChunkCache(data, mb, seed)
        opt = torch.optim.AdamW(model.parameters(), lr=tr["lr"], weight_decay=tr["weight_decay"])
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=tr["lr"], total_steps=steps,
                                                    pct_start=tr.get("warmup", 0.05))
        scaler = grad_scaler(amp)
        start = 0
        ck = out / "ckpt_last.pt"
        if ck.exists():
            st = torch.load(ck, map_location=device, weights_only=False)
            model.load_state_dict(st["model"])
            opt.load_state_dict(st["opt"])
            sched.load_state_dict(st["sched"])
            scaler.load_state_dict(st["scaler"])
            start = st["step"]
            log(f"resumed from ckpt_last.pt at step {start}/{steps}")

        def checkpoint(step):
            save_atomic({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                         "scaler": scaler.state_dict(), "step": step}, ck)
            set_status(out, "train", step=step, steps=steps)

        set_status(out, "train", step=start, steps=steps)
        t0, t_ck, ema = time.time(), time.time(), None
        shift_aug = bool(cfg["data"].get("shift_augment", True))
        for step in range(start, steps):
            model.train()
            tot = 0.0
            for a in range(accum):
                g = step * accum + a
                ids = chunks.get(g)
                rng = np.random.default_rng([seed, 99, g]) if shift_aug else None
                arr = data.batch(ids, vocab, rng)
                x = torch.from_numpy(arr).to(device)
                tgt = x[:, 1:].clone()
                tgt[~torch.from_numpy(vocab.target_mask(arr)[:, 1:]).to(device)] = -100   # loss on decisions only
                with autocast(device, amp):
                    logits = model(x[:, :-1])
                loss = F.cross_entropy(logits.float().reshape(-1, vocab.size), tgt.reshape(-1), ignore_index=-100)
                scaler.scale(loss / accum).backward()
                tot += loss.item() / accum
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            ema = tot if ema is None else 0.98 * ema + 0.02 * tot
            done = step + 1
            if done % tr.get("log_every", 100) == 0 or done == steps:
                el = time.time() - t0
                eta = el / (done - start) * (steps - done)
                log(f"step {done}/{steps} loss {tot:.5f} (ema {ema:.5f}) lr {sched.get_last_lr()[0]:.2e} "
                    f"{el:.0f}s elapsed, eta {eta / 60:.1f} min")
            if stop_requested():
                checkpoint(done)
                log(f"interrupted at step {done}; checkpoint saved")
                raise Interrupted
            if time.time() - t_ck > 60 * float(tr.get("ckpt_minutes", 15)):
                checkpoint(done)
                t_ck = time.time()
        save_atomic({"model": model.state_dict(), "cfg": cfg, "version": VERSION}, out / "model.pt")
        set_status(out, "eval")
        if ck.exists():
            ck.unlink()           # optimizer state no longer needed
        log("training finished; model.pt saved")
    else:
        model.load_state_dict(torch.load(out / "model.pt", map_location=device, weights_only=False)["model"])
        log("model.pt exists; skipping to evaluation")
    set_status(out, "eval")
    evaluate(model, vocab, cfg, device, amp, cfg["eval"], out, "final", log, seed, splits)


def load_policy(path: Path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck["cfg"]
    vocab = Vocab(cfg["n_abs"])
    model = build_model(cfg, vocab, device)
    model.load_state_dict(ck["model"])
    return model, vocab, cfg


def splits_for_checkpoint(path: Path):
    """Splits of the imitation run that produced this checkpoint (follows RL chains)."""
    d = Path(path).resolve().parent
    for _ in range(5):
        f = d / "splits.json.gz"
        if f.exists():
            j = read_json(f)
            return splits_from_json(j["splits"]), int(j["seed"])
        cfgf = d / "config.yaml"
        if not cfgf.exists():
            break
        nxt = yaml.safe_load(cfgf.read_text()).get("init_checkpoint")
        if not nxt:
            break
        d = Path(nxt).resolve().parent
    raise FileNotFoundError(f"no splits.json.gz found for checkpoint {path}")


def cmd_rl(cfg, out: Path, device, log):
    seed = int(cfg["seed"])
    torch.manual_seed(seed)
    init = Path(cfg["init_checkpoint"])
    model, vocab, icfg = load_policy(init, device)
    ref, _, _ = load_policy(init, device)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    splits, data_seed = splits_for_checkpoint(init)
    # environment settings are those of the imitation run
    for k in ("n_abs", "t_max", "cost_model", "phi", "model"):
        cfg.setdefault(k, icfg[k])
    amp = amp_dtype(cfg, device)
    rl = cfg["rl"]
    opt = torch.optim.AdamW(model.parameters(), lr=rl["lr"], weight_decay=0.0)
    scaler = grad_scaler(amp)
    gen = torch.Generator(device=device)
    curve, start = [], 0
    ck = out / "ckpt_last.pt"
    if (out / "model.pt").exists():
        model.load_state_dict(torch.load(out / "model.pt", map_location=device, weights_only=False)["model"])
        log("model.pt exists; skipping to final evaluation")
        start = None
    elif ck.exists():
        st = torch.load(ck, map_location=device, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        scaler.load_state_dict(st["scaler"])
        start, curve = st["iter"], st["curve"]
        log(f"resumed from ckpt_last.pt at iteration {start}/{rl['iterations']}")
    log(f"parameters: {n_params(model)}, precision {amp}, init {init}")

    if start is not None:
        if start == 0:
            set_status(out, "eval_start")
            evaluate(model, vocab, cfg, device, amp, cfg.get("eval_start", cfg["eval"]), out, "start", log,
                     data_seed, splits)

        def checkpoint(it):
            save_atomic({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                         "iter": it, "curve": curve}, ck)
            write_json(out / "curve.json", curve)
            set_status(out, "train", iteration=it, iterations=rl["iterations"])

        set_status(out, "train", iteration=start, iterations=rl["iterations"])
        G, mb = int(rl["group"]), int(rl.get("micro_batch", 32))
        t0 = time.time()
        for it in range(start + 1, rl["iterations"] + 1):
            rng = np.random.default_rng([seed, 2027, it])
            gen.manual_seed(seed * 1_000_003 + it)
            n = int(rng.choice(rl["n_values"]))
            pool = splits[n]["train"]
            xs0 = [pool[k] for k in rng.choice(len(pool), size=rl["inputs_per_iter"], replace=len(pool) < rl["inputs_per_iter"])]
            xs = [x for x in xs0 for _ in range(G)]
            if rl.get("shift_augment", True):
                sh = np.repeat(rng.integers(0, vocab.n_abs - n + 1, size=len(xs0)), G)  # one shift per group
            else:
                sh = np.zeros(len(xs), dtype=np.int64)
            ro = rollout(model, vocab, xs, n, sh, device, rl["tau"], False, t_max_for(n, cfg["t_max"]), gen, amp,
                         record=True)
            r = np.array([reward_of(x, o, cfg["cost_model"], cfg["phi"]) for x, o in zip(xs, ro["ops"])])
            rg = r.reshape(-1, G)
            adv = ((rg - rg.mean(1, keepdims=True)) / (rg.std(1, keepdims=True) + 1e-6)).reshape(-1)
            # episode lengths (STOP position + 1) for trimming micro-batches
            toks, dec, legal = ro["tokens"], ro["decision"], ro["legal"]
            lens = np.array([int(np.nonzero(dec[b])[0].max()) + 1 for b in range(len(xs))])
            cnt = int(dec.sum())
            model.train()
            kl_sum, order = 0.0, np.argsort(lens)
            for s in range(0, len(xs), mb):
                ids = order[s:s + mb]
                Lb = int(lens[ids].max())
                tt = torch.from_numpy(toks[ids, :Lb]).to(device)
                dd = torch.from_numpy(dec[ids, :Lb]).to(device)
                ll = torch.from_numpy(legal[ids, :Lb]).to(device)
                lp = decision_logprobs(model, tt, dd, ll, rl["tau"], device, amp)
                with torch.no_grad():
                    lref = decision_logprobs(ref, tt, dd, ll, rl["tau"], device, amp)
                a = torch.as_tensor(adv[ids], dtype=torch.float32, device=device)
                pg = -(a * lp.sum(1)).sum()
                dlt = (lref - lp)
                kl = ((torch.exp(dlt) - dlt - 1) * dd[:, 1:]).sum()
                loss = (pg + rl["beta"] * kl) / cnt
                scaler.scale(loss).backward()
                kl_sum += kl.item()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            curve.append({"iter": it, "n": n, "mean_reward": float(r.mean()), "valid": float((r > 0).mean()),
                          "kl_per_token": kl_sum / cnt, "mean_ops": float(np.mean([len(o) for o in ro["ops"]]))})
            if it % rl.get("log_every", 10) == 0:
                el = time.time() - t0
                log(f"iter {it} n={n} mean r {r.mean():.5f} valid {(r > 0).mean():.3f} "
                    f"kl/tok {kl_sum / cnt:.4f} ({el:.0f}s, {el / (it - start):.1f}s/iter)")
            if stop_requested():
                checkpoint(it)
                log(f"interrupted at iteration {it}; checkpoint saved")
                raise Interrupted
            if it % rl.get("ckpt_every", 25) == 0:
                checkpoint(it)
            if it % rl.get("eval_every", 250) == 0 and it < rl["iterations"]:
                set_status(out, "eval_mid", iteration=it)
                evaluate(model, vocab, cfg, device, amp, cfg.get("eval_mid", cfg["eval"]), out, f"iter{it}", log,
                         data_seed, splits)
        write_json(out / "curve.json", curve)
        save_atomic({"model": model.state_dict(), "cfg": {**icfg, "init_checkpoint": str(init)},
                     "version": VERSION}, out / "model.pt")
        if ck.exists():
            ck.unlink()
        log("RL finished; model.pt saved")
    set_status(out, "eval")
    evaluate(model, vocab, cfg, device, amp, cfg["eval"], out, "final", log, data_seed, splits)


def cmd_bestofn(cfg, out: Path, device, log):
    """For each input, sample N trajectories at temperature tau; keep counts per distinct trajectory.

    One file per sampling spec under bestofn_parts/ (resumable), merged into bestofn.json.
    """
    seed = int(cfg["seed"])
    gen = torch.Generator(device=device)
    ckp = Path(cfg["checkpoint"])
    model, vocab, icfg = load_policy(ckp, device)
    splits, data_seed = splits_for_checkpoint(ckp)
    for k in ("n_abs", "t_max", "cost_model", "phi"):
        cfg.setdefault(k, icfg[k])
    amp = amp_dtype(cfg, device)
    parts = out / "bestofn_parts"
    parts.mkdir(exist_ok=True)
    res = {}
    for spec in cfg["sample"]:
        n, N, tau = int(spec["n"]), int(spec["N"]), float(spec["tau"])
        key = f"n{n}_{spec['split']}_N{N}_tau{tau}"
        f = parts / f"{key}.json"
        if f.exists():
            res[key] = json.loads(f.read_text())
            continue
        xs = eval_inputs(splits, spec, data_seed)
        bs = int(cfg.get("eval_batch", 256))
        per_input = []
        t0 = time.time()
        for xi, x in enumerate(xs):
            gen.manual_seed(seed * 1_000_003 + n * 10_007 + xi)
            counts = {}
            for s in range(0, N, bs):
                k = min(bs, N - s)
                ops = rollout(model, vocab, [x] * k, n, 0, device, tau, False, t_max_for(n, cfg["t_max"]), gen,
                              amp)["ops"]
                for o in ops:
                    kk = json.dumps([list(op) for op in o])
                    counts[kk] = counts.get(kk, 0) + 1
            per_input.append({"x": list(x), "counts": counts})
            if stop_requested():
                raise Interrupted
        res[key] = {"n": n, "N": N, "tau": tau, "split": spec["split"], "per_input": per_input}
        write_json(f, res[key])
        log(f"best-of-N n={n} N={N} tau={tau}: {len(xs)} inputs ({time.time() - t0:.0f}s)")
    write_json(out / "bestofn.json", res)


def smoke_config() -> dict:
    return {
        "seed": 0, "experts": ["bubble", "insertion", "selection", "merge"], "cost_model": "cmp+writes",
        "phi": "inverse", "n_abs": 8, "t_max": {"coef": 1.25, "min": 40}, "precision": "auto",
        "data": {"shift_augment": True, "train": {4: {"mode": "all"}, 5: {"mode": "fraction", "train": 0.8},
                                                  6: {"mode": "sample", "train": 50, "heldout": 20}}},
        "model": {"d": 64, "layers": 2, "heads": 4, "dropout": 0.0},
        "train": {"steps": 30, "batch": 32, "micro_batch": 16, "lr": 1e-3, "weight_decay": 0.01,
                  "log_every": 10, "ckpt_minutes": 0.01},
        "eval_batch": 64,
        "eval": [{"name": "n4_all", "n": 4, "split": "all"}, {"name": "n5_iid", "n": 5, "split": "heldout"},
                 {"name": "n8_ood", "n": 8, "split": "ood", "count": 16}],
    }


def cmd_smoke(cfg, out: Path, device, log):
    cfg = smoke_config()
    (out / "imitate").mkdir(exist_ok=True)
    cmd_imitate(cfg, out / "imitate", device, log)
    rcfg = {"seed": 0, "init_checkpoint": str(out / "imitate" / "model.pt"),
            "eval": [{"name": "n4_all", "n": 4, "split": "all"}],
            "rl": {"lr": 1e-5, "iterations": 4, "n_values": [4, 5], "inputs_per_iter": 4, "group": 4,
                   "tau": 1.0, "beta": 0.02, "micro_batch": 8, "log_every": 1, "eval_every": 2, "ckpt_every": 2}}
    (out / "rl").mkdir(exist_ok=True)
    cmd_rl(rcfg, out / "rl", device, log)
    bcfg = {"seed": 0, "checkpoint": str(out / "imitate" / "model.pt"), "eval_batch": 32,
            "sample": [{"n": 5, "split": "heldout", "count": 3, "N": 40, "tau": 1.0}]}
    (out / "bestofn").mkdir(exist_ok=True)
    cmd_bestofn(bcfg, out / "bestofn", device, log)
    log("SMOKE OK")


COMMANDS = {"smoke": cmd_smoke, "imitate": cmd_imitate, "rl": cmd_rl, "bestofn": cmd_bestofn}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=list(COMMANDS))
    ap.add_argument("--config", help="YAML config (not needed for smoke)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--override", nargs="*", default=[], help="key=value (yaml) overrides; nested: rl.tau=2")
    args = ap.parse_args()
    out = Path(args.out)
    if (out / "status.json").exists() and get_status(out).get("phase") == "done":
        print(f"{out} is already finished; nothing to do")
        return 0
    if (out / "config.yaml").exists():           # resume with the saved config
        cfg = yaml.safe_load((out / "config.yaml").read_text())
        resumed = True
    else:
        cfg = yaml.safe_load(Path(args.config).read_text()) if args.config else {}
        for kv in args.override:          # key=value, nested keys with dots: rl.tau=2
            k, v = kv.split("=", 1)
            d, *path = k.split(".")
            node, key = (cfg, d) if not path else (cfg.setdefault(d, {}), path[-1])
            for p in path[:-1]:
                node = node.setdefault(p, {})
            node[key] = yaml.safe_load(v)
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        resumed = False
    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log = log_to(out / "run.log")
    log(f"command={args.command} device={device} {'RESUMED' if resumed else 'new run'} (sd_neural {VERSION})")
    if not resumed:
        manifest(out, cfg)
    try:
        COMMANDS[args.command](cfg, out, device, log)
        set_status(out, "done")
        log("DONE")
        return 0
    except Interrupted:
        log("INTERRUPTED (resumable: run the same command again)")
        return EXIT_INTERRUPTED
    except Exception as e:  # keep the traceback in the run log
        import traceback
        log("FAILED: " + repr(e))
        log(traceback.format_exc())
        set_status(out, "failed", error=repr(e))
        raise


if __name__ == "__main__":
    sys.exit(main())
