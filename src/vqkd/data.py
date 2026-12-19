"""Tar-shard datasets for VQ-KD training, held-out evaluation and code precomputation (DATA_FORMAT.md 1-3).

All datasets return ``uint8`` CHW tensors (3x224x224) to keep worker->main IPC 4x smaller; call
:func:`to_unit_float` on the GPU to get the float tensor in [0, 1] (exactly torchvision ``ToTensor``).
"""
from __future__ import annotations

import io
import os
import random
import tarfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image
from torch.utils.data import Dataset, IterableDataset, get_worker_info
from torchvision.transforms import InterpolationMode, RandomResizedCrop
from torchvision.transforms import functional as TF

EN_SHARE = 0.10      # English (pdfa) share when a page budget is applied (90 % NDL / 10 % pdfa)
PDFA_FIRST_SHARD = 500_000  # pdfa shard ids start here (DATA_FORMAT 1)
OUT_SIZE = 224


def to_unit_float(x: torch.Tensor) -> torch.Tensor:
    """uint8 -> float32 in [0, 1] (call on the target device)."""
    return x.float().div_(255.0)


def dist_info() -> tuple[int, int]:
    """(rank, world_size) from torch.distributed if initialized, else torchrun env vars, else (0, 1)."""
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    return int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))


def list_shards(root: str | Path, split: str) -> list[Path]:
    shards = sorted(Path(root).glob(f"{split}-*.tar"))
    if not shards:
        raise FileNotFoundError(f"no {split}-*.tar in {root}")
    return shards


def is_english(path: Path) -> bool:
    return int(path.stem.rsplit("-", 1)[1]) >= PDFA_FIRST_SHARD


def shard_rows(path: Path) -> int:
    """Number of pages in a shard: lines of its ``.idx.tsv`` (one per sample), else a tar header scan."""
    idx = path.with_suffix(".idx.tsv")
    if idx.exists():
        with open(idx, "rb") as f:
            return sum(1 for _ in f)
    return len(index_tar(path))


def select_pages(shards: list[Path], max_pages: int | None, en_share: float = EN_SHARE) -> list[tuple[Path, int]]:
    """``(shard, n_rows)``: use the first ``n_rows`` pages of each listed shard.

    Without a budget every page is used. With one, pages are taken in shard order separately per source so the
    selection is ``1 - en_share`` NDL / ``en_share`` pdfa (shards are single-source and pdfa ids sort last, so a
    plain "first N pages" would be 100 % NDL). Real row counts are used, not a nominal
    shard size (shards hold 7.8k-13.2k pages).
    """
    rows = [shard_rows(p) for p in shards]
    if max_pages is None:
        return list(zip(shards, rows))
    groups = {False: [], True: []}
    for p, n in zip(shards, rows):
        groups[is_english(p)].append((p, n))
    n_en = round(max_pages * en_share) if groups[True] and groups[False] else (max_pages if groups[True] else 0)
    out = []
    for english, quota in ((False, max_pages - n_en), (True, n_en)):
        for p, n in groups[english]:
            if quota <= 0:
                break
            out.append((p, min(n, quota)))
            quota -= out[-1][1]
    return out


def shard_order(n_shards: int, seed: int, pass_idx: int) -> list[int]:
    """Shuffled shard order of one pass over the data (identical on every worker)."""
    return np.random.default_rng([seed, pass_idx]).permutation(n_shards).tolist()


def worker_segments(plan: list[tuple[Path, int]], order: list[int], worker: int,
                    total_workers: int) -> list[tuple[Path, int, int]]:
    """``(shard, lo, hi)`` row ranges of global worker ``worker`` for one pass in shard ``order``.

    The pass (all planned rows, concatenated in ``order``) is cut into ``total_workers`` contiguous segments of
    equal size (+-1 row), so every worker reads the same number of pages per pass and all workers finish a pass
    together (strided whole-shard assignment gave some workers 2x the passes of others; code review 2026-10-31).
    """
    total = sum(n for _, n in plan)
    if total < total_workers:
        raise ValueError(f"{total} pages < {total_workers} loader workers; lower --workers or ranks")
    a, b = worker * total // total_workers, (worker + 1) * total // total_workers
    out, pos = [], 0
    for s in order:
        path, n = plan[s]
        lo, hi = max(a - pos, 0), min(b - pos, n)
        if lo < hi:
            out.append((path, lo, hi))
        pos += n
        if pos >= b:
            break
    return out


def iter_jpg_members(path: Path, keep=lambda ordinal: True, stop: int | None = None) -> Iterator[tuple[int, str, bytes]]:
    """Yield ``(row, key, jpg_bytes)`` for the .jpg members of a shard, reading data only where ``keep(row)``;
    stop scanning at row ``stop``."""
    with tarfile.open(path, "r:") as tar:
        row = -1
        for member in tar:
            if not member.name.endswith(".jpg"):
                continue
            row += 1
            if stop is not None and row >= stop:
                return
            if keep(row):
                yield row, member.name[:-4], tar.extractfile(member).read()


def decode_rgb(data: bytes) -> Image.Image:
    return Image.open(io.BytesIO(data)).convert("RGB")


def pil_to_uint8(img: Image.Image) -> torch.Tensor:
    return torch.from_numpy(np.array(img, dtype=np.uint8)).permute(2, 0, 1).contiguous()


def squash_224(img: Image.Image) -> Image.Image:
    return TF.resize(img, [OUT_SIZE, OUT_SIZE], interpolation=InterpolationMode.BICUBIC)


class TrainAugment:
    """Training view: p=0.5 RandomResizedCrop(224, scale .35-1, ratio 3/4-4/3, bicubic), else squash to 224.

    Uses the torch RNG (seeded per worker by the stream) for the crop parameters.
    """

    def __init__(self, p_crop: float = 0.5, scale: tuple[float, float] = (0.35, 1.0),
                 ratio: tuple[float, float] = (3 / 4, 4 / 3)) -> None:
        self.p_crop, self.scale, self.ratio = p_crop, scale, ratio

    def __call__(self, img: Image.Image, rng: random.Random) -> torch.Tensor:
        if rng.random() < self.p_crop:
            i, j, h, w = RandomResizedCrop.get_params(img, list(self.scale), list(self.ratio))
            img = TF.resized_crop(img, i, j, h, w, [OUT_SIZE, OUT_SIZE], interpolation=InterpolationMode.BICUBIC)
        else:
            img = squash_224(img)
        return pil_to_uint8(img)


def _worker_slot(rank: int, world: int) -> tuple[int, int]:
    """(global worker id, total workers) over ranks x DataLoader workers."""
    info = get_worker_info()
    wid, nw = (info.id, info.num_workers) if info else (0, 1)
    return rank * nw + wid, world * nw


class VQKDTrainStream(IterableDataset):
    """Infinite shuffled stream of augmented training pages (448x448 shards).

    Shards are reshuffled every pass and the pass is cut into equal row segments over ranks x workers
    (:func:`worker_segments`), so within one pass every selected page is read exactly once. The stream never
    ends: the trainer counts steps. Within a worker, a shuffle buffer of raw JPEG bytes mixes pages; the trainer
    additionally builds each batch from small chunks of many workers (``train_vqkd.py --chunk``).

    Args:
        root: directory with ``{split}-*.tar``.
        max_samples: page budget (stage-A pilot), 90/10 NDL/pdfa via :func:`select_pages`; None = all.
        start_epoch: pass offset, so a resumed run does not replay the first passes' shard order.
    """

    def __init__(self, root: str | Path, split: str = "train", seed: int = 0, start_epoch: int = 0,
                 max_samples: int | None = None, shuffle_buffer: int = 1000, rank: int | None = None,
                 world: int | None = None, augment: TrainAugment | None = None) -> None:
        r, w = dist_info()
        self.rank, self.world = (r if rank is None else rank), (w if world is None else world)
        self.plan = select_pages(list_shards(root, split), max_samples)
        self.n_pages = sum(n for _, n in self.plan)
        self.seed, self.start_epoch = seed, start_epoch
        self.shuffle_buffer = shuffle_buffer
        self.augment = augment or TrainAugment()

    def _jpgs(self, gw: int, total: int) -> Iterator[bytes]:
        pass_idx = self.start_epoch
        while True:
            order = shard_order(len(self.plan), self.seed, pass_idx)
            for path, lo, hi in worker_segments(self.plan, order, gw, total):
                for _, _, data in iter_jpg_members(path, lambda r, lo=lo: r >= lo, stop=hi):
                    yield data
            pass_idx += 1

    def __iter__(self) -> Iterator[torch.Tensor]:
        gw, total = _worker_slot(self.rank, self.world)
        rng = random.Random(f"{self.seed}/{self.start_epoch}/{gw}")
        torch.manual_seed(rng.getrandbits(62))  # crop parameters
        buf: list[bytes] = []
        for data in self._jpgs(gw, total):
            if self.shuffle_buffer == 0:  # no mixing (debugging)
                yield self.augment(decode_rgb(data), rng)
                continue
            if len(buf) < self.shuffle_buffer:
                buf.append(data)
                continue
            k = rng.randrange(len(buf))
            buf[k], data = data, buf[k]
            yield self.augment(decode_rgb(data), rng)


class VQKDEvalStream(IterableDataset):
    """Deterministic held-out pages: squash 448 -> 224 only; ``max_pages`` selects 90/10 NDL/pdfa (select_pages).

    Page with global ordinal ``n`` (position in the concatenated selection) goes to worker ``n % total_workers``;
    finite, so ranks may see slightly different counts (no collectives happen inside the eval loop).
    """

    def __init__(self, root: str | Path, split: str = "val", max_pages: int | None = None,
                 rank: int | None = None, world: int | None = None) -> None:
        r, w = dist_info()
        self.rank, self.world = (r if rank is None else rank), (w if world is None else world)
        self.plan = select_pages(list_shards(root, split), max_pages)

    def __iter__(self) -> Iterator[torch.Tensor]:
        gw, total = _worker_slot(self.rank, self.world)
        base = 0
        for path, n_rows in self.plan:
            for _, _, data in iter_jpg_members(path, lambda r, base=base: (base + r) % total == gw, stop=n_rows):
                yield pil_to_uint8(squash_224(decode_rgb(data)))
            base += n_rows


def index_tar(path: Path) -> list[tuple[str, int, int]]:
    """``(key, data_offset, size)`` of the .jpg members in sample order (one header scan, no data read)."""
    with tarfile.open(path, "r:") as tar:
        return [(m.name[:-4], m.offset_data, m.size) for m in tar if m.name.endswith(".jpg")]


class CorpusPages(Dataset):
    """Map-style reader of 224x224 corpus shards (DATA_FORMAT 1) for code precomputation.

    Item ``i`` -> ``(uint8 [3,224,224], shard_slot, row)``. A DataLoader without shuffle keeps the order, so
    codes can be written back row by row.

    Args:
        shards: tar paths to read, in the order of ``shard_slot``.
        indexes: ``index_tar`` result per shard (computed once by the caller; it also supplies the keys).
    """

    def __init__(self, shards: list[Path], indexes: list[list[tuple[str, int, int]]]) -> None:
        self.shards = shards
        self.slot = np.concatenate([np.full(len(ix), s, dtype=np.int32) for s, ix in enumerate(indexes)])
        self.row = np.concatenate([np.arange(len(ix), dtype=np.int32) for ix in indexes])
        self.offset = np.concatenate([[o for _, o, _ in ix] for ix in indexes]).astype(np.int64)
        self.size = np.concatenate([[n for _, _, n in ix] for ix in indexes]).astype(np.int64)
        self._files: dict[int, io.BufferedReader] = {}

    def __len__(self) -> int:
        return len(self.slot)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int, int]:
        s = int(self.slot[i])
        f = self._files.get(s)
        if f is None:
            if len(self._files) > 4:  # sequential access: only the current shard stays open
                for old in self._files.values():
                    old.close()
                self._files.clear()
            f = self._files[s] = open(self.shards[s], "rb")
        f.seek(int(self.offset[i]))
        img = decode_rgb(f.read(int(self.size[i])))
        if img.size != (OUT_SIZE, OUT_SIZE):
            raise ValueError(f"{self.shards[s].name} row {int(self.row[i])}: expected 224x224, got {img.size}")
        return pil_to_uint8(img), s, int(self.row[i])
