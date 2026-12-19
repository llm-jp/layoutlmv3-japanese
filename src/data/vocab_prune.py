"""Pruning of the XLM-R SentencePiece model with exact HF-id bookkeeping.

HF/fairseq id layout of xlm-roberta-base (250002 ids) vs the SentencePiece
model (250000 pieces: 0 <unk>, 1 <s>, 2 </s>, then normal pieces):
    HF 0 <s>, 1 <pad>, 2 </s>, 3 <unk>, HF i = spm (i-1) for i in 4..250000, HF 250001 <mask>
i.e. spm ids 0,1,2 map to HF 3,0,2; spm i >= 3 maps to HF i+1; <pad> and <mask>
exist only on the HF side.  (Matches the fairseq offset used by the HF slow
tokenizer; verify_mapping() re-checks it against the real vocab.)
"""
from __future__ import annotations

import numpy as np

SPM_SPECIAL_TO_HF = {0: 3, 1: 0, 2: 2}
NORMAL = 1                 # sentencepiece_model_pb2 ModelProto.SentencePiece.NORMAL
SPACE = "▁"


def spm_to_hf(i: int) -> int:
    return SPM_SPECIAL_TO_HF.get(i, i + 1)


def hf_vocab_size(n_spm: int) -> int:
    return n_spm + 2                       # + <pad> + <mask>


def verify_mapping(pieces: list[str], hf_vocab: dict[str, int]) -> None:
    """Raise if any spm piece's HF id (by the offset rule) differs from the real tokenizer's id."""
    bad = [(i, p, spm_to_hf(i), hf_vocab.get(p)) for i, p in enumerate(pieces)
           if hf_vocab.get(p) != spm_to_hf(i)]
    if bad:
        raise AssertionError(f"{len(bad)} pieces violate the id mapping, e.g. {bad[:5]}")


def select_keep(pieces: list[str], types: list[int], counts: np.ndarray, threshold: int) -> list[int]:
    """spm indices to keep (sorted).

    Keep: every non-NORMAL piece (control/unknown/user-defined/byte...); pieces with count >= threshold;
    "▁"; and every single-character piece whose character occurs in ANY piece with count > 0
    (guarantees any seen text stays encodable even when a longer piece is pruned).
    """
    seen_chars: set[str] = set()
    for i, p in enumerate(pieces):
        if types[i] == NORMAL and counts[spm_to_hf(i)] > 0:
            seen_chars.update(p.replace(SPACE, ""))
    keep = []
    for i, p in enumerate(pieces):
        c = int(counts[spm_to_hf(i)])
        core = p.replace(SPACE, "")
        if (types[i] != NORMAL or c >= threshold or p == SPACE
                or (len(core) == 1 and core in seen_chars)):
            keep.append(i)
    return keep


def new_hf_layout(keep_spm: list[int], n_spm: int) -> np.ndarray:
    """orig_ids[V']: original HF id of each new HF id.

    New order = HF order restricted to kept ids: <s>,<pad>,</s>,<unk> first, kept normal pieces in
    original order, <mask> last, so <mask> = V'-1 and specials keep ids 0..3.
    """
    kept_hf = {spm_to_hf(i) for i in keep_spm} | {0, 1, 2, 3, n_spm + 1}
    return np.array(sorted(kept_hf), dtype=np.int64)


def prune_proto(proto, keep_spm: list[int]) -> None:
    """In place: drop every piece of a ModelProto not in keep_spm (order preserved)."""
    keep = set(keep_spm)
    kept = [p for i, p in enumerate(proto.pieces) if i in keep]
    del proto.pieces[:]
    proto.pieces.extend(kept)
