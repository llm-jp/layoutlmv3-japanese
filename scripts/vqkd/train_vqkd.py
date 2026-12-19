"""VQ-KD training (BEiT v2 App. D recipe) with torchrun DDP.

    torchrun --standalone --nproc_per_node=8 scripts/vqkd/train_vqkd.py --teacher dit --teacher-layer 16 \
        --out-dir runs/vqkd_dit_l16

Recipe: README.md "3. VQ-KD tokenizer". Epoch = ``n_train // global_batch`` optimizer steps drawn from an infinite shuffled
stream (all ranks stay in lock-step; shards are reshuffled every pass).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import _common  # noqa: F401  (sys.path bootstrap)
import numpy as np
import torch
import torch.distributed as dist
from _common import atomic_torch_save, barrier, setup_dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from vqkd.data import TrainAugment, VQKDEvalStream, VQKDTrainStream, to_unit_float
from vqkd.model import VQKD
from vqkd.teachers import TEACHERS, build_teacher


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--teacher", choices=sorted(TEACHERS), required=True)
    p.add_argument("--teacher-layer", type=int, default=None, help="hidden_states index: 16 (default for the released model) or none = last (24)")
    p.add_argument("--data-root", default=str(_common.ROOT / "data/vqkd"))
    p.add_argument("--out-dir", required=True)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--global-batch", type=int, default=512)
    p.add_argument("--n-train", type=int, default=1_281_167, help="pages per epoch = steps_per_epoch * batch")
    p.add_argument("--max-samples", type=int, default=None, help="use only the first N pages (90 %% NDL / 10 %% pdfa)")
    p.add_argument("--val-pages", type=int, default=50_000)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--warmup-epochs", type=float, default=5)
    p.add_argument("--warmup-start-lr", type=float, default=1e-6)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--workers", type=int, default=8, help="DataLoader workers per rank")
    p.add_argument("--chunk", type=int, default=8,
                   help="pages per worker item; a rank batch is built from per-rank-batch/chunk items of many workers")
    p.add_argument("--crop-p", type=float, default=0.5, help="probability of RandomResizedCrop (else full squash)")
    p.add_argument("--crop-min-scale", type=float, default=0.35)
    p.add_argument("--dead-threshold", type=float, default=0.1,
                   help="re-initialize codes whose EMA usage count is below this (0 = none, as in BEiT v2)")
    p.add_argument("--shuffle-buffer", type=int, default=1000)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--keep-every", type=int, default=10, help="also keep a model-only snapshot every N epochs")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def lr_at(step: int, steps_per_epoch: int, a: argparse.Namespace) -> float:
    """Linear warm-up from ``warmup_start_lr`` to ``lr``, then cosine to ``min_lr`` (official schedule)."""
    warm = int(a.warmup_epochs * steps_per_epoch)
    total = a.epochs * steps_per_epoch
    if step < warm:
        return a.warmup_start_lr + (a.lr - a.warmup_start_lr) * step / max(warm, 1)
    t = (step - warm) / max(total - warm, 1)
    return a.min_lr + 0.5 * (a.lr - a.min_lr) * (1 + math.cos(math.pi * min(t, 1.0)))


def make_optimizer(model: VQKD, a: argparse.Namespace) -> torch.optim.Optimizer:
    """AdamW(0.9, 0.99); no weight decay on biases, norms (all 1-d params), cls token and pos-embed."""
    skip = model.no_weight_decay_names()
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        (no_decay if p.ndim <= 1 or name.endswith(".bias") or name in skip else decay).append(p)
    groups = [{"params": decay, "weight_decay": a.weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=a.lr, betas=(0.9, 0.99), eps=1e-8, fused=True)


def hist_stats(hist: torch.Tensor) -> tuple[float, float]:
    """(usage = fraction of codes with count > 0, perplexity = exp(entropy)) of a code histogram."""
    h = hist.double()
    p = h / h.sum().clamp(min=1)
    ent = -(p[p > 0] * p[p > 0].log()).sum()
    return float((h > 0).sum() / len(h)), float(ent.exp())


@torch.no_grad()
def validate(model: VQKD, teacher, loader: DataLoader, device: torch.device) -> dict[str, float]:
    """Mean reconstruction/commit loss and held-out code usage/perplexity over the val pages (all ranks)."""
    model.eval()
    sums = torch.zeros(3, device=device, dtype=torch.float64)  # rec*n, commit*n, n
    hist = torch.zeros(model.n_embed, device=device, dtype=torch.long)
    for batch in loader:
        x = to_unit_float(batch.to(device, non_blocking=True))
        with torch.autocast("cuda", torch.bfloat16):
            _, parts = model(x, teacher(x))
        n = x.shape[0]
        sums += torch.tensor([float(parts["rec"]) * n, float(parts["commit"]) * n, n], device=device,
                             dtype=torch.float64)
        hist += torch.bincount(parts["indices"].flatten(), minlength=model.n_embed)
    if dist.is_initialized():
        dist.all_reduce(sums)
        dist.all_reduce(hist)
    model.train()
    usage, ppl = hist_stats(hist)
    return {"val_rec": float(sums[0] / sums[2]), "val_commit": float(sums[1] / sums[2]),
            "val_pages": int(sums[2]), "val_usage": usage, "val_perplexity": ppl}


def save_state(out: Path, epoch: int, step: int, model: VQKD, opt: torch.optim.Optimizer,
               a: argparse.Namespace, keep_every: int) -> None:
    """Rank-0 atomic save of last.pt (resume state) and, every ``keep_every`` epochs, a model-only snapshot."""
    state = {"model": model.state_dict(), "optimizer": opt.state_dict(), "scaler": None, "epoch": epoch,
             "step": step, "args": vars(a),
             "rng": {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(),
                     "numpy": np.random.get_state(), "python": random.getstate()}}
    atomic_torch_save(state, out / "last.pt")
    if (epoch + 1) % keep_every == 0 or epoch + 1 == a.epochs:
        atomic_torch_save({"model": model.state_dict(), "epoch": epoch, "args": vars(a)},
                          out / f"model-epoch{epoch + 1:03d}.pt")


def main() -> None:
    a = parse_args()
    rank, world, local, device = setup_dist()
    out = Path(a.out_dir)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
    barrier()
    if a.global_batch % world:
        raise ValueError(f"global batch {a.global_batch} not divisible by world size {world}")
    per_rank = a.global_batch // world
    if per_rank % a.chunk:
        raise ValueError(f"per-rank batch {per_rank} not divisible by --chunk {a.chunk}")

    torch.manual_seed(a.seed)  # identical student init on every rank
    teacher = build_teacher(a.teacher, a.teacher_layer).to(device)
    model = VQKD(teacher.out_dim, dead_threshold=a.dead_threshold).to(device)
    opt = make_optimizer(model, a)

    start_epoch, step = 0, 0
    if (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"], strict=True)
        opt.load_state_dict(ck["optimizer"])
        start_epoch, step = ck["epoch"] + 1, ck["step"]
        if rank == 0:
            torch.set_rng_state(ck["rng"]["torch"])
            torch.cuda.set_rng_state(ck["rng"]["cuda"])
            np.random.set_state(ck["rng"]["numpy"])
            random.setstate(ck["rng"]["python"])
        else:  # per-rank RNG streams are not stored: derive fresh ones
            torch.manual_seed(a.seed + 1000 * start_epoch + rank)
        del ck
        print(f"[rank {rank}] resumed: next epoch {start_epoch}, step {step}", flush=True)
    ddp = DDP(model, device_ids=[local], broadcast_buffers=False) if world > 1 else model

    train_ds = VQKDTrainStream(a.data_root, "train", a.seed, start_epoch, a.max_samples, a.shuffle_buffer,
                               augment=TrainAugment(a.crop_p, (a.crop_min_scale, 1.0)))
    steps_per_epoch = min(a.n_train, train_ds.n_pages) // a.global_batch
    # items of `chunk` pages; DataLoader takes items from its workers round-robin, so one rank batch mixes
    # per_rank/chunk items from many workers (= many shards, both sources) instead of one worker's 1-2 shards
    loader = DataLoader(train_ds, batch_size=a.chunk, num_workers=a.workers, pin_memory=True, drop_last=True,
                        persistent_workers=a.workers > 0, prefetch_factor=max(2, -(-4 * per_rank // a.chunk // max(a.workers, 1))) if a.workers else None)  # ~4 batches in flight
    val_loader = DataLoader(VQKDEvalStream(a.data_root, "val", a.val_pages), batch_size=128,
                            num_workers=min(a.workers, 4), pin_memory=True)
    log_f = open(out / "train_log.jsonl", "a") if rank == 0 else None

    def log(rec: dict) -> None:
        if log_f:
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            print(json.dumps(rec), flush=True)

    if rank == 0:
        log({"event": "start", "args": vars(a), "world": world, "steps_per_epoch": steps_per_epoch,
             "train_pages": train_ds.n_pages,
             "start_epoch": start_epoch})
    it = iter(loader)
    acc = torch.zeros(4, device=device, dtype=torch.float64)  # loss, rec, commit, n_steps
    hist = torch.zeros(model.n_embed, device=device, dtype=torch.long)
    model.train()
    t0 = time.time()
    for epoch in range(start_epoch, a.epochs):
        for _ in range(steps_per_epoch):
            lr = lr_at(step, steps_per_epoch, a)
            for g in opt.param_groups:
                g["lr"] = lr
            x = to_unit_float(torch.cat([next(it) for _ in range(per_rank // a.chunk)]).to(device, non_blocking=True))
            with torch.autocast("cuda", torch.bfloat16):
                target = teacher(x)
                loss, parts = ddp(x, target)
            loss.backward()  # bf16 autocast: no grad scaler, no clipping
            opt.step()
            opt.zero_grad(set_to_none=True)
            acc += torch.stack([loss.detach().double(), parts["rec"].double(), parts["commit"].double(),
                                torch.ones((), device=device, dtype=torch.float64)])
            hist += torch.bincount(parts["indices"].flatten(), minlength=model.n_embed)
            step += 1
            if step % a.log_every == 0:
                if world > 1:
                    dist.all_reduce(acc)
                    dist.all_reduce(hist)
                n = acc[3].item()  # = log_every * world
                means = (acc[:3] / n).tolist()
                usage, ppl = hist_stats(hist)
                dt = time.time() - t0
                log({"event": "train", "epoch": epoch, "step": step, "loss": means[0], "rec": means[1],
                     "commit": means[2], "window_usage": usage, "window_perplexity": ppl, "lr": lr,
                     "samples_per_s": a.log_every * a.global_batch / dt,
                     "max_mem_gb": torch.cuda.max_memory_allocated(device) / 2**30})
                if not math.isfinite(means[0]):
                    raise RuntimeError(f"non-finite loss at step {step}")
                acc.zero_()
                hist.zero_()
                t0 = time.time()
        val = validate(model, teacher, val_loader, device)
        div = model.quantize.max_rank_divergence()
        log({"event": "val", "epoch": epoch, "step": step, "codebook_rank_divergence": div, **val})
        if rank == 0:
            save_state(out, epoch, step, model, opt, a, a.keep_every)
        barrier()
        t0 = time.time()
    if log_f:
        log_f.close()
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
