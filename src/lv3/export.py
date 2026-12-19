"""Export a pretraining checkpoint as a stock HF ``LayoutLMv3Model`` directory (safetensors + tokenizer + image config)."""
from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path

import torch
from transformers import LayoutLMv3Config, LayoutLMv3Model

from .modeling import LayoutLMv3ForPretraining

logger = logging.getLogger(__name__)
PREPROCESSOR_CONFIG = {
    "image_processor_type": "LayoutLMv3ImageProcessor", "apply_ocr": False, "do_resize": True,
    "size": {"height": 224, "width": 224}, "resample": 3, "do_rescale": True, "rescale_factor": 1 / 255,
    "do_normalize": True, "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5], "ocr_lang": None,
    "tesseract_config": "",
}


def probe_processor(out: Path) -> dict:
    """Does ``LayoutLMv3Processor`` accept the exported (XLM-R) tokenizer? Recorded, not assumed."""
    from PIL import Image
    from transformers import AutoTokenizer, LayoutLMv3ImageProcessor, LayoutLMv3Processor

    info: dict = {}
    try:
        tok = AutoTokenizer.from_pretrained(out)
        info["tokenizer_class"] = type(tok).__name__
        proc = LayoutLMv3Processor(LayoutLMv3ImageProcessor.from_pretrained(out), tok)
        enc = proc(Image.new("RGB", (64, 64)), ["a"], boxes=[[0, 0, 10, 10]], return_tensors="pt")
        return {**info, "processor_compatible": True, "keys": sorted(enc.keys())}
    except Exception as e:  # noqa: BLE001 - probing an unsupported combination; any failure is the answer
        return {**info, "processor_compatible": False, "error": f"{type(e).__name__}: {e}"[:500]}


@torch.no_grad()
def roundtrip_max_diff(ckpt_state: dict, config: LayoutLMv3Config, out: Path, seed: int = 0) -> float:
    """Max |training-model encode - reloaded HF forward| on random inputs (eval, fp32, CPU)."""
    from .synthetic import synthetic_batch

    train = LayoutLMv3ForPretraining(config).eval()
    train.load_state_dict(ckpt_state, strict=True)
    hf = LayoutLMv3Model.from_pretrained(out).eval()
    b = synthetic_batch(2, config.vocab_size, seed, length_range=(20, 60))
    ids, bbox, mask = b["input_ids"].long(), b["bbox"].long(), b["attention_mask"]
    from .modeling import normalize_pixels

    pix = normalize_pixels(b["pixels"])
    ours = train.encode(ids, bbox, mask, pix, None)
    ref = hf(input_ids=ids, bbox=bbox, attention_mask=mask.long(), pixel_values=pix).last_hidden_state
    return float((ours - ref).abs().max())


def export_hf(ckpt: Path, out: Path, tokenizer_dir: Path, verify: bool = True, tol: float = 1e-3) -> dict:
    """Write ``out/{model.safetensors,config.json,tokenizer*,preprocessor_config.json,export_report.json}``."""
    config = LayoutLMv3Config.from_pretrained(ckpt)
    state = torch.load(ckpt / "model.pt", map_location="cpu")
    prefix = "layoutlmv3."
    backbone = {k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)}
    hf = LayoutLMv3Model(config)
    hf.load_state_dict(backbone, strict=True)
    out.mkdir(parents=True, exist_ok=True)
    hf.save_pretrained(out)
    for f in tokenizer_dir.iterdir():
        if f.is_file():
            shutil.copy2(f, out / f.name)
    (out / "preprocessor_config.json").write_text(json.dumps(PREPROCESSOR_CONFIG, indent=2))
    report = {"checkpoint": str(ckpt), "step": json.loads((ckpt / "meta.json").read_text()).get("step")
              if (ckpt / "meta.json").exists() else None, **probe_processor(out)}
    if verify:
        report["roundtrip_max_abs_diff"] = roundtrip_max_diff(state, config, out)
        if report["roundtrip_max_abs_diff"] > tol:
            raise RuntimeError(f"round-trip mismatch {report['roundtrip_max_abs_diff']:.3e} > {tol}")
    (out / "export_report.json").write_text(json.dumps(report, indent=2))
    logger.info("exported %s: %s", out, report)
    return report
