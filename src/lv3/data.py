"""Streaming pretraining data (DATA_FORMAT.md sections 1, 2, 4).

Tar shards are streamed with ``tarfile`` (mode ``r|``); the codes sidecar is loaded when a shard is opened. Each worker
owns a deterministic slice of the (per-epoch reshuffled) shard list, keeps a shuffle buffer, and does tokenization,
JPEG decoding and all masking/label computation. Pixels stay uint8 and are normalized on the GPU.
"""
from __future__ import annotations

import io
import json
import logging
import tarfile
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
from PIL import Image
from torch.utils.data import IterableDataset, get_worker_info

from data.reading_order import reorder_lines
from data.text_filters import utf8_as_cp1252

from .masking import GRID, IGNORE, BlockMaskGenerator, mask_text, wpa_labels

logger = logging.getLogger(__name__)
BOS_ID, PAD_ID, EOS_ID = 0, 1, 2
MAX_CONTENT_TOKENS = 510
IMAGE_SIZE = 224


@dataclass
class MaskCfg:
    """Masking hyper-parameters (MLM 30 % in Poisson(3) spans, MIM 40 % blockwise)."""

    mask_id: int
    rand_low: int = 4  # ids 0-3 are <s> <pad> </s> <unk>
    rand_high: int = 0  # exclusive; V' - 1 so that <mask> is never drawn
    mlm_ratio: float = 0.30
    poisson_lambda: float = 3.0
    p_mask: float = 0.8
    p_random: float = 0.1
    mim_ratio: float = 0.40
    mim_min_patches: int = 16
    bos_id: int = BOS_ID  # XLM-R defaults; _ShardStream._setup takes them from the tokenizer
    eos_id: int = EOS_ID


def mask_cfg_for(tok, mim_ratio: float) -> MaskCfg:
    """Special ids from the tokenizer. Random MLM replacements come from the ids between the leading special block and
    the vocab end, skipping <mask> when it is the last id (pruned XLM-R: ids 0-3 special, <mask> = V-1 -> [4, V-1))."""
    vocab, mask = len(tok), tok.mask_token_id
    last = mask == vocab - 1
    block = sorted(set(tok.all_special_ids) - ({mask} if last else set()))
    rand_low, rand_high = block[-1] + 1, vocab - 1 if last else vocab
    if block != list(range(rand_low)):
        raise ValueError(f"special ids not in the expected layout: {tok.all_special_ids}, mask {mask}, vocab {vocab}")
    return MaskCfg(mask_id=mask, rand_low=rand_low, rand_high=rand_high, mim_ratio=mim_ratio,
                   bos_id=tok.bos_token_id, eos_id=tok.eos_token_id)


# ---------------------------------------------------------------------------------------------- sample building
def build_sample(content_ids: np.ndarray, content_boxes: np.ndarray, image: np.ndarray, codes: np.ndarray,
                 rng: np.random.Generator, cfg: MaskCfg, block_gen: BlockMaskGenerator | None = None) -> dict:
    """Add <s>/</s> (boxes [0,0,0,0]), mask text and patches, compute WPA labels.

    Args:
        content_ids: [n] int, n <= 510. content_boxes: [n, 4] 0-1000 (each token inherits its line box).
        image: uint8 [3,224,224]. codes: [196] image-token ids.
    """
    n = len(content_ids)
    ids = np.empty(n + 2, dtype=np.int32)
    ids[0], ids[-1], ids[1:-1] = cfg.bos_id, cfg.eos_id, content_ids
    boxes = np.zeros((n + 2, 4), dtype=np.int16)
    boxes[1:-1] = content_boxes
    special = np.zeros(n + 2, dtype=bool)
    special[[0, n + 1]] = True
    masked_ids, labels, selected = mask_text(
        ids, special, rng, cfg.mask_id, cfg.rand_low, cfg.rand_high, cfg.mlm_ratio, cfg.poisson_lambda,
        cfg.p_mask, cfg.p_random)
    block_gen = block_gen or BlockMaskGenerator(mask_ratio=cfg.mim_ratio, min_num_patches=cfg.mim_min_patches)
    patch_mask = block_gen(rng)
    wpa = wpa_labels(boxes, ~special & ~selected, patch_mask)
    return {"input_ids": masked_ids, "bbox": boxes, "mlm_labels": labels, "wpa_labels": wpa,
            "patch_mask": patch_mask, "codes": codes.astype(np.int32), "image": image}


def collate(samples: list[dict], pad_multiple: int = 64, max_len: int = 512, pad_id: int = PAD_ID) -> dict[str, torch.Tensor]:
    """Pad to a multiple of ``pad_multiple`` (pad id ``pad_id``, pad box 0, attention mask 0, labels -100)."""
    longest = max(len(s["input_ids"]) for s in samples)
    if longest > max_len:   # samples are truncated (keeping </s>) when built; cutting here would drop </s>
        raise ValueError(f"sample of {longest} tokens exceeds max_len={max_len}")
    t = min(max_len, max(pad_multiple, -(-longest // pad_multiple) * pad_multiple))
    b = len(samples)
    ids = np.full((b, t), pad_id, dtype=np.int32)
    bbox = np.zeros((b, t, 4), dtype=np.int16)
    mask = np.zeros((b, t), dtype=bool)
    mlm = np.full((b, t), IGNORE, dtype=np.int32)
    wpa = np.full((b, t), IGNORE, dtype=np.int8)
    for i, s in enumerate(samples):
        n = len(s["input_ids"])
        ids[i, :n], bbox[i, :n], mask[i, :n], mlm[i, :n], wpa[i, :n] = s["input_ids"], s["bbox"], True, s["mlm_labels"], s["wpa_labels"]
    return {
        "input_ids": torch.from_numpy(ids), "bbox": torch.from_numpy(bbox), "attention_mask": torch.from_numpy(mask),
        "mlm_labels": torch.from_numpy(mlm), "wpa_labels": torch.from_numpy(wpa),
        "patch_mask": torch.from_numpy(np.stack([s["patch_mask"] for s in samples])),
        "image_codes": torch.from_numpy(np.stack([s["codes"] for s in samples])),
        "pixels": torch.from_numpy(np.stack([s["image"] for s in samples])),
    }


def to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    """Non-blocking H2D copy; ids and boxes become int64 (needed by nn.Embedding)."""
    out = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
    out["input_ids"], out["bbox"] = out["input_ids"].long(), out["bbox"].long()
    return out


# ---------------------------------------------------------------------------------------------- shards
def list_shards(shard_dir: str | Path, split: str) -> list[int]:
    """Shard numbers with a ``.done`` marker, sorted."""
    return sorted(int(p.stem.rsplit("-", 1)[1]) for p in Path(shard_dir).glob(f"{split}-*.done"))


def assign_shards(shards: list[int], epoch: int, seed: int, worker_gid: int, n_workers_total: int) -> list[int]:
    """Deterministic per-epoch shuffle, then round-robin over all (rank x worker) consumers: no overlaps."""
    perm = np.random.default_rng([seed, epoch]).permutation(len(shards))
    order = [shards[i] for i in perm]
    mine = order[worker_gid::n_workers_total]
    return mine or [order[worker_gid % len(order)]]  # fewer shards than workers: share (never for real runs)


def iter_tar(path: Path) -> Iterator[tuple[str, bytes, bytes]]:
    """Stream (key, jpg bytes, json bytes) from a tar written as ``{key}.jpg`` / ``{key}.json`` member pairs."""
    key, parts = None, {}
    with tarfile.open(path, "r|") as tf:
        for member in tf:
            if not member.isfile():
                continue
            name = member.name.rsplit("/", 1)[-1]
            stem, _, ext = name.rpartition(".")
            if stem != key:
                if key is not None and len(parts) == 2:
                    yield key, parts["jpg"], parts["json"]
                key, parts = stem, {}
            parts[ext] = tf.extractfile(member).read()
    if key is not None and len(parts) == 2:
        yield key, parts["jpg"], parts["json"]


def decode_jpeg(data: bytes) -> np.ndarray:
    """JPEG -> uint8 [3,224,224] (contiguous)."""
    with Image.open(io.BytesIO(data)) as im:
        im = im.convert("RGB")
        if im.size != (IMAGE_SIZE, IMAGE_SIZE):
            im = im.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BICUBIC)
        return np.ascontiguousarray(np.asarray(im).transpose(2, 0, 1))


# ---------------------------------------------------------------------------------------------- datasets
class _ShardStream(IterableDataset):
    """Shared shard reading / per-page processing."""

    def __init__(self, shard_dir, codes_dir, tokenizer_dir, split: str, rank: int = 0, world: int = 1,
                 mim_ratio: float = 0.40, min_chars: int = 0) -> None:
        self.shard_dir, self.codes_dir, self.tokenizer_dir = Path(shard_dir), Path(codes_dir), Path(tokenizer_dir)
        self.split, self.rank, self.world, self.mim_ratio = split, rank, world, mim_ratio
        self.min_chars = min_chars  # pages with n_chars <= min_chars (idx.tsv column 3) are skipped; 0 = keep all
        self._tok = None
        self._cfg: MaskCfg | None = None
        self._block: BlockMaskGenerator | None = None

    def _setup(self) -> None:
        if self._tok is not None:
            return
        from transformers import AutoTokenizer

        self._tok = AutoTokenizer.from_pretrained(str(self.tokenizer_dir))
        self._cfg = mask_cfg_for(self._tok, self.mim_ratio)
        self._block = BlockMaskGenerator(mask_ratio=self.mim_ratio, min_num_patches=self._cfg.mim_min_patches)

    def worker_ids(self) -> tuple[int, int]:
        info = get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        return self.rank * nw + wid, self.world * nw

    def usable_shards(self) -> list[int]:
        """Completed shards (``.done``) that also have their codes sidecar (codes may be produced progressively)."""
        return [s for s in list_shards(self.shard_dir, self.split)
                if (self.codes_dir / f"{self.split}-{s:06d}.npy").exists()
                and (self.codes_dir / f"{self.split}-{s:06d}.keys.txt").exists()]

    def read_shard(self, shard: int) -> Iterator[tuple[str, bytes, bytes, np.ndarray]]:
        name = f"{self.split}-{shard:06d}"
        codes = np.load(self.codes_dir / f"{name}.npy", mmap_mode=None)
        keys = (self.codes_dir / f"{name}.keys.txt").read_text().split()
        if codes.shape[0] != len(keys) or codes.shape[1] != GRID * GRID:
            raise ValueError(f"{name}: codes {codes.shape} vs {len(keys)} keys")
        short = set()
        if self.min_chars:
            for row in (self.shard_dir / f"{name}.idx.tsv").read_text(encoding="utf-8").splitlines():
                key, _, n_chars = row.split("\t")[:3]
                if int(n_chars) <= self.min_chars:
                    short.add(key)
        for i, (key, jpg, js) in enumerate(iter_tar(self.shard_dir / f"{name}.tar")):
            if i >= len(keys) or keys[i] != key:
                raise ValueError(f"{name}: sample {i} key {key!r} != codes key {keys[i] if i < len(keys) else None!r}")
            if key not in short:
                yield key, jpg, js, codes[i]

    def tokenize(self, record: dict) -> tuple[np.ndarray, np.ndarray]:
        """All lines of a page in one fast-tokenizer call; each piece inherits its line box; truncate to 510."""
        # Column-aware reading order (shards keep MuPDF sort=True order, which interleaves columns).
        lines = reorder_lines([ln for ln in record["lines"] if ln["text"].strip()])
        if lines and utf8_as_cp1252("".join(ln["text"] for ln in lines)):
            lines = []   # garbage text layer: keep the page for MIM, drop its text (text_filters.py)
        if not lines:
            return np.zeros(0, np.int32), np.zeros((0, 4), np.int16)
        enc = self._tok([ln["text"] for ln in lines], add_special_tokens=False, return_attention_mask=False,
                        return_token_type_ids=False)["input_ids"]
        lens = np.fromiter((len(e) for e in enc), dtype=np.int64, count=len(enc))
        ids = np.fromiter(chain.from_iterable(enc), dtype=np.int32, count=int(lens.sum()))
        boxes = np.clip(np.asarray([ln["box"] for ln in lines], dtype=np.int32), 0, 1000).astype(np.int16)
        return ids[:MAX_CONTENT_TOKENS], np.repeat(boxes, lens, axis=0)[:MAX_CONTENT_TOKENS]

    def process(self, rec: tuple[str, bytes, bytes, np.ndarray], rng: np.random.Generator) -> dict:
        _, jpg, js, codes = rec
        ids, boxes = self.tokenize(json.loads(js))
        return build_sample(ids, boxes, decode_jpeg(jpg), codes, rng, self._cfg, self._block)


class PretrainStream(_ShardStream):
    """Infinite training stream: shard split over rank x worker, per-epoch reshuffle, shuffle buffer.

    Args:
        seed: base seed (epoch order, buffer order, masks). On resume pass a seed derived from the step.
        epoch: first epoch index (each worker advances its own counter when it exhausts its shards).
        shuffle_buffer: samples kept per worker (raw jpg+json bytes, ~30 KB each).
        loop: False stops after one epoch.
    """

    def __init__(self, shard_dir, codes_dir, tokenizer_dir, rank: int = 0, world: int = 1, seed: int = 199,
                 epoch: int = 0, shuffle_buffer: int = 10_000, loop: bool = True, mim_ratio: float = 0.40,
                 min_chars: int = 0) -> None:
        super().__init__(shard_dir, codes_dir, tokenizer_dir, "train", rank, world, mim_ratio, min_chars)
        self.seed, self.epoch, self.shuffle_buffer, self.loop = seed, epoch, shuffle_buffer, loop
        # listed once here (main process) so every worker partitions the SAME list even if codes appear later
        self.shards = self.usable_shards()
        if not self.shards:
            raise FileNotFoundError(f"no completed train shards with codes in {shard_dir}")

    def __iter__(self) -> Iterator[dict]:
        self._setup()
        gid, total = self.worker_ids()
        shards = self.shards
        if len(shards) < total:
            raise ValueError(f"{len(shards)} usable train shards < {total} consumers (rank x worker)")
        buf_rng = np.random.default_rng([self.seed, 1, gid])
        buf: list = []
        counter, epoch = 0, self.epoch
        while True:
            for shard in assign_shards(shards, epoch, self.seed, gid, total):
                for rec in self.read_shard(shard):
                    if len(buf) < self.shuffle_buffer:
                        buf.append(rec)
                        continue
                    j = int(buf_rng.integers(len(buf)))
                    out, buf[j] = buf[j], rec
                    counter += 1
                    yield self.process(out, np.random.default_rng([self.seed, epoch, gid, counter]))
            epoch += 1
            if not self.loop:
                break
        for j in buf_rng.permutation(len(buf)):
            counter += 1
            yield self.process(buf[j], np.random.default_rng([self.seed, epoch, gid, counter]))


class ValStream(_ShardStream):
    """First ``n_samples`` val pages, split by sample index over rank x worker; masks seeded by the page index."""

    def __init__(self, shard_dir, codes_dir, tokenizer_dir, n_samples: int, rank: int = 0, world: int = 1,
                 seed: int = 12345, mim_ratio: float = 0.40, min_chars: int = 0) -> None:
        super().__init__(shard_dir, codes_dir, tokenizer_dir, "val", rank, world, mim_ratio, min_chars)
        self.n_samples, self.seed = n_samples, seed

    def __iter__(self) -> Iterator[dict]:
        self._setup()
        gid, total = self.worker_ids()
        g = 0
        for shard in self.usable_shards():
            for rec in self.read_shard(shard):
                if g >= self.n_samples:
                    return
                if g % total == gid:
                    yield self.process(rec, np.random.default_rng([self.seed, g]))
                g += 1
