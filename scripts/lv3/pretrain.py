#!/usr/bin/env python
"""LayoutLMv3 pretraining: torchrun DDP, bf16 autocast, fused AdamW, atomic resumable checkpoints.

    torchrun --standalone --nproc_per_node=8 scripts/lv3/pretrain.py --config configs/lv3/pretrain_base.yaml \
        --set batch.micro=32 --set data.codes_dir=data/corpus/codes/<name>

Resume: re-run the same command; the latest valid checkpoint in <run_dir>/checkpoints is picked up automatically.
The data position is restored at shard granularity only: the loader restarts with a shuffle seed derived from the
resumed step (seed * 1_000_003 + step), so a resumed run sees a fresh epoch order (some pages may repeat, some wait).
"""
from __future__ import annotations

import argparse
import contextlib
import functools
import faulthandler
import json
import logging
import os
import signal
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import yaml  # noqa: E402
from torch.nn.parallel import DistributedDataParallel as DDP  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from lv3.attention import encoder_layer_forward  # noqa: E402
from lv3.data import PretrainStream, ValStream, collate, to_device  # noqa: E402
from lv3.init_xlmr import init_from_xlmr  # noqa: E402
from lv3.modeling import LayoutLMv3ForPretraining, build_config  # noqa: E402
from lv3.trainutil import (entropy_bits, find_latest_valid, git_info, load_config, lr_factor, param_groups,  # noqa: E402
                           restore_rng_state, rng_state, save_checkpoint, to_namespace)

logger = logging.getLogger("lv3.pretrain")
KEYS = ["loss", "mlm_loss", "mim_loss", "wpa_loss", "mlm_correct", "n_mlm", "mim_correct", "n_mim", "wpa_correct", "n_wpa"]
STOP = {"signal": 0}


def _on_signal(signum, _frame) -> None:
    STOP["signal"] = signum


def setup_dist() -> tuple[int, int, int, torch.device]:
    if "RANK" in os.environ:
        rank, world, local = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"]), int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local)
        dist.init_process_group("nccl")
    else:
        rank, world, local = 0, 1, 0
        if torch.cuda.is_available():
            torch.cuda.set_device(0)
    return rank, world, local, torch.device("cuda", local) if torch.cuda.is_available() else torch.device("cpu")


@functools.cache
def pad_id(tokenizer_dir: str) -> int:
    """<pad> id of the text tokenizer (1 for XLM-R)."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(ROOT / tokenizer_dir)).pad_token_id


def build_model(cfg, device: torch.device, ckpt: Path | None) -> LayoutLMv3ForPretraining:
    vocab_dir = ROOT / cfg.data.vocab_dir
    orig_ids = np.load(vocab_dir / "orig_ids.npy")
    # pad id = padding_idx of the 1D position ids (RoBERTa: positions start at pad + 1), so it must match the text model
    config = build_config(len(orig_ids), hidden_dropout_prob=cfg.model.hidden_dropout,
                          attention_probs_dropout_prob=cfg.model.attention_dropout, pad_token_id=pad_id(cfg.data.tokenizer_dir))
    model = LayoutLMv3ForPretraining(config, backend=cfg.model.backend, gradient_checkpointing=cfg.model.grad_ckpt,
                                     mlm_chunk=cfg.model.mlm_chunk)
    if ckpt is not None:
        model.load_state_dict(torch.load(ckpt / "model.pt", map_location="cpu"), strict=True)
    else:
        report = init_from_xlmr(model.layoutlmv3, orig_ids, cfg.data.xlmr)
        logger.info("copied %d tensors from XLM-R; RANDOMLY INITIALIZED backbone tensors: %s",
                    len(report["copied"]), report["random"])
        logger.info("randomly initialized heads/tokens: mask_token, mlm_dense/norm/bias, mim_*, wpa_*")
    return model.to(device)


def make_loader(cfg, rank: int, world: int, seed: int) -> DataLoader:
    d = cfg.data
    ds = PretrainStream(ROOT / d.shard_dir, ROOT / d.codes_dir, ROOT / d.tokenizer_dir, rank, world, seed,
                        shuffle_buffer=d.shuffle_buffer, mim_ratio=d.mim_ratio, min_chars=d.min_chars)
    if world > 1:  # shards still being published could differ between ranks: use rank 0's list everywhere
        obj = [ds.shards]
        dist.broadcast_object_list(obj, src=0)
        ds.shards = obj[0]
    return DataLoader(ds, batch_size=cfg.batch.micro, num_workers=d.workers, collate_fn=functools.partial(collate, pad_id=pad_id(d.tokenizer_dir)), pin_memory=True,
                      persistent_workers=True, prefetch_factor=d.prefetch)


@torch.no_grad()
def validate(model: LayoutLMv3ForPretraining, cfg, device, rank: int, world: int) -> dict:
    """Fixed-seed masks, first ``eval.samples`` val pages, eager layers, dropout off."""
    d = cfg.data
    ds = ValStream(ROOT / d.shard_dir, ROOT / d.codes_dir, ROOT / d.tokenizer_dir, cfg.eval.samples, rank, world,
                   mim_ratio=d.mim_ratio, min_chars=d.min_chars)
    loader = DataLoader(ds, batch_size=cfg.batch.micro, num_workers=cfg.eval.workers,
                        collate_fn=functools.partial(collate, pad_id=pad_id(d.tokenizer_dir)), pin_memory=True)
    saved_fn, model.layer_fn = model.layer_fn, encoder_layer_forward
    model.eval()
    sums = torch.zeros(7, dtype=torch.float64, device=device)  # mlm/mim/wpa loss*n, correct x3, pages
    cnt = torch.zeros(3, dtype=torch.float64, device=device)
    for batch in loader:
        b = to_device(batch, device)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            out = model(**b)
        for i, k in enumerate(("mlm", "mim", "wpa")):
            sums[i] += out[f"{k}_loss"].double() * out[f"n_{k}"]
            sums[3 + i] += out[f"{k}_correct"]
            cnt[i] += out[f"n_{k}"]
        sums[6] += b["input_ids"].shape[0]
    if world > 1:
        dist.all_reduce(sums)
        dist.all_reduce(cnt)
    model.train()
    model.layer_fn = saved_fn
    s, c = sums.tolist(), cnt.clamp(min=1).tolist()
    res = {f"val_{k}_loss": s[i] / c[i] for i, k in enumerate(("mlm", "mim", "wpa"))}
    res.update({f"val_{k}_acc": s[3 + i] / c[i] for i, k in enumerate(("mlm", "mim", "wpa"))})
    res["val_pages"] = int(s[6])
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/lv3/pretrain_base.yaml"))
    ap.add_argument("--set", action="append", default=[], help="section.key=value override (repeatable)")
    args = ap.parse_args()
    raw = load_config(args.config, args.set)
    cfg = to_namespace(raw)
    rank, world, local, device = setup_dist()
    logging.basicConfig(level=logging.INFO if rank == 0 else logging.WARNING,
                        format=f"%(asctime)s r{rank} %(name)s %(levelname)s %(message)s", stream=sys.stdout)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    accum, rem = divmod(cfg.batch.global_size, world * cfg.batch.micro)
    if rem or accum < 1:
        raise ValueError("batch.global_size must be a multiple of world_size * batch.micro")

    run_dir = Path(cfg.run.run_dir or os.environ.get("RUN_DIR", ROOT / "runs/lv3_pretrain"))
    ckpt_root = Path(getattr(cfg.ckpt, "dir", None) or run_dir / "checkpoints")
    if rank == 0:
        run_dir.mkdir(parents=True, exist_ok=True)
        ckpt_root.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.resolved.yaml").write_text(yaml.safe_dump(raw))
        (run_dir / "git.json").write_text(json.dumps(git_info(ROOT), indent=2))
    ckpt = find_latest_valid(ckpt_root, world)
    meta = json.loads((ckpt / "meta.json").read_text()) if ckpt else {}
    start = meta.get("step", 0)
    if not ckpt:
        logger.warning("no valid checkpoint in %s: starting from step 0", ckpt_root)
        torch.manual_seed(cfg.run.seed)  # reproducible random init of the non-XLM-R parts
    model = build_model(cfg, device, ckpt)
    if cfg.model.compile:
        model.enable_compile()
    ddp = DDP(model, device_ids=[local] if device.type == "cuda" else None, gradient_as_bucket_view=True,
              static_graph=cfg.train.static_graph, broadcast_buffers=False, bucket_cap_mb=cfg.train.bucket_cap_mb) if world > 1 else model
    o = cfg.optim
    optimizer = torch.optim.AdamW(param_groups(model, o.weight_decay), lr=o.lr, betas=(o.beta1, o.beta2), eps=o.eps,
                                  fused=device.type == "cuda")
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: lr_factor(s, o.warmup_steps, o.total_steps))
    if ckpt:
        state = torch.load(ckpt / "optim.pt", map_location="cpu")
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        restore_rng_state(torch.load(ckpt / f"rng_rank{rank:02d}.pt", weights_only=False))
        logger.info("resumed from %s at step %d", ckpt, start)
    data_seed = cfg.run.seed * 1_000_003 + start
    loader_iter = iter(make_loader(cfg, rank, world, data_seed))
    for sig in (signal.SIGTERM, signal.SIGUSR1):
        signal.signal(sig, _on_signal)
    faulthandler.register(signal.SIGUSR2, all_threads=True)  # `kill -USR2 <pid>` dumps every thread's stack

    params = [p for p in model.parameters() if p.requires_grad]
    acc = torch.zeros(len(KEYS), dtype=torch.float64, device=device)
    hist = torch.zeros(8192, dtype=torch.float64, device=device)
    jsonl = open(run_dir / "metrics.jsonl", "a") if rank == 0 else None
    t_log, t_start100, step = time.perf_counter(), None, start
    model.train()

    def checkpoint(step_done: int) -> None:
        save_checkpoint(ckpt_root, step_done, model, optimizer, scheduler,
                        {"data_seed": data_seed, "global_batch": cfg.batch.global_size, "config": raw,
                         "git": git_info(ROOT)}, rank, cfg.ckpt.keep_last, cfg.ckpt.keep_every)

    if start == 0 and getattr(cfg.ckpt, "save_step0", False):
        checkpoint(0)  # the initial weights (XLM-R text + seeded random init), for a no-pretraining control
    stop_at = getattr(cfg.train, "stop_step", None) or o.total_steps  # stop early; the lr schedule still uses total_steps
    while step < stop_at:
        for i in range(accum):
            b = to_device(next(loader_iter), device)
            sync = ddp.no_sync() if (world > 1 and i < accum - 1) else contextlib.nullcontext()
            with sync:
                with torch.autocast(device.type, dtype=torch.bfloat16):
                    out = ddp(**b)
                # per-page sum of the three NLL sums, averaged over the global batch (DDP averages the ranks)
                loss = out["loss_sum"] / cfg.batch.micro
                (loss / accum).backward()
            acc += torch.stack([out[k].detach().double() for k in KEYS])
            hist += torch.bincount(b["image_codes"].flatten(), minlength=8192)
        gnorm = torch.nn.utils.clip_grad_norm_(params, o.clip or float("inf"), foreach=True)  # inf: norm only
        if not torch.isfinite(gnorm):  # grads are identical on all ranks after DDP's all-reduce: all ranks stop
            raise RuntimeError(f"non-finite grad norm at step {step + 1}; resume from the last checkpoint")
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1

        if step % cfg.train.log_every == 0:
            if world > 1:
                dist.all_reduce(acc)
                dist.all_reduce(hist)
            if device.type == "cuda":
                torch.cuda.synchronize()
            now = time.perf_counter()
            a = dict(zip(KEYS, acc.tolist()))
            n_micro = cfg.train.log_every * accum * world
            ent = entropy_bits(hist)
            rec = {"step": step, "type": "train", **{k: a[k] / n_micro for k in KEYS[:4]},
                   "mlm_acc": a["mlm_correct"] / max(a["n_mlm"], 1), "mim_acc": a["mim_correct"] / max(a["n_mim"], 1),
                   "wpa_acc": a["wpa_correct"] / max(a["n_wpa"], 1), "mim_target_entropy_bits": ent,
                   "grad_norm": float(gnorm), "lr": scheduler.get_last_lr()[0],
                   "samples_per_s": cfg.batch.global_size * cfg.train.log_every / (now - t_log),
                   "gpu_mem_gb": torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0}
            acc.zero_(), hist.zero_()
            t_log = now
            if rank == 0:
                logger.info(json.dumps(rec))
                jsonl.write(json.dumps(rec) + "\n"), jsonl.flush()
            if not np.isfinite(rec["loss"]):
                raise RuntimeError(f"non-finite loss at step {step}")
            if step >= cfg.train.entropy_check_after and ent < cfg.train.min_entropy_bits:
                raise RuntimeError(f"MIM target entropy {ent:.2f} bits < {cfg.train.min_entropy_bits} at step {step}: "
                                   "image-code / tokenizer mismatch")
            if step - start == 100:
                t_start100 = now
            if step - start == 2100 and t_start100 and rank == 0:
                tput = cfg.batch.global_size * 2000 / (now - t_start100)
                (run_dir / "throughput.json").write_text(json.dumps({"samples_per_s_steps_100_2100": tput}))
                logger.info("sustained throughput over steps 100-2100: %.0f samples/s", tput)
        if step % cfg.eval.every == 0:
            res = {"step": step, "type": "val", **validate(model, cfg, device, rank, world)}
            if rank == 0:
                logger.info(json.dumps(res))
                jsonl.write(json.dumps(res) + "\n"), jsonl.flush()
        if step % cfg.ckpt.every == 0:
            checkpoint(step)
        if step % cfg.train.stop_check_every == 0:
            flag = torch.tensor([float(STOP["signal"] != 0)], device=device)
            if world > 1:
                dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            if flag.item():
                logger.warning("stop signal received: checkpointing at step %d", step)
                if step % cfg.ckpt.every:
                    checkpoint(step)
                break
    else:
        if step % cfg.ckpt.every:  # finished without a stop signal: keep the final step
            checkpoint(step)
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
