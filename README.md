<div align="center" style="line-height: 1;">
<h1>LayoutLMv3-Japanese</h1>

  |
  <a href="https://huggingface.co/llm-jp/layoutlmv3-japanese" target="_blank">🤗 Model</a>
  &nbsp;|

  <br/>
</div>

LayoutLMv3-Japanese is a multimodal pre-trained model for Japanese and English Document AI, developed by LLM-jp.
It takes a page image together with the text and bounding boxes of the page and outputs contextual embeddings.
The text and boxes are provided by the user, for example from OCR or a PDF text layer. For masked image modeling
(MIM), the model is pre-trained with a vector-quantized knowledge distillation (VQ-KD) tokenizer that learns to
reconstruct the features of layer 16 of DiT-large.

This repository provides code for feature extraction, fine-tuning, pre-training, and evaluation.


## Feature Extraction

Install the following packages in a Python 3.12 virtual environment:

```bash
python -m pip install torch==2.13.0 torchvision==0.28.0 transformers==5.16.1 pillow sentencepiece protobuf
```

The following example draws a small page in memory, so it runs without any input files. Set `MODEL` to
`llm-jp/layoutlmv3-japanese` if you have access to the checkpoint on the Hugging Face Hub, or to a local export.

```python
import torch
from PIL import Image, ImageDraw
from transformers import AutoTokenizer, LayoutLMv3ImageProcessor, LayoutLMv3Model

MODEL = "llm-jp/layoutlmv3-japanese"
tokenizer = AutoTokenizer.from_pretrained(MODEL)
processor = LayoutLMv3ImageProcessor.from_pretrained(MODEL, apply_ocr=False)
model = LayoutLMv3Model.from_pretrained(MODEL).eval()

# A toy page with two text segments. For a real page, replace the image and the segments together.
image = Image.new("RGB", (320, 160), "white")
draw = ImageDraw.Draw(image)
segments = []
for xy, text in [((20, 30), "Total"), ((160, 30), "1,200")]:
    draw.text(xy, text, fill="black", font_size=24)
    segments.append((text, draw.textbbox(xy, text, font_size=24)))

# Every subword inherits the box of its segment, normalized to 0–1000.
width, height = image.size
input_ids = [tokenizer.cls_token_id]
boxes = [[0, 0, 0, 0]]
for text, (x0, y0, x1, y1) in segments:
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    box = [round(1000 * x0 / width), round(1000 * y0 / height),
           round(1000 * x1 / width), round(1000 * y1 / height)]
    input_ids.extend(ids)
    boxes.extend([box] * len(ids))
input_ids.append(tokenizer.sep_token_id)
boxes.append([0, 0, 0, 0])

with torch.inference_mode():
    output = model(
        input_ids=torch.tensor([input_ids]),
        bbox=torch.tensor([boxes]),
        pixel_values=processor(images=image, return_tensors="pt").pixel_values,
    )
print(output.last_hidden_state.shape)  # [1, len(input_ids) + 197, 768]
```

- Segment boxes are given as (left, top, right, bottom) in pixel coordinates of the original image and are
  normalized to 0–1000 before they are passed to the model, as in the example.
- The output contains one embedding per text token, followed by one visual classification token and 196 image
  patches.
- The model outputs embeddings only. To predict labels or links, fine-tune a task-specific head as described below.
- For pages with more than 510 text tokens, split the text into overlapping windows as in
  [`ser_data.py`](src/lv3/ser_data.py).


## Fine-tuning Examples

### Installation

Run all commands from the repository root with Bash and [uv](https://docs.astral.sh/uv/). The setup script installs
the CUDA 13.0 build of PyTorch; the fine-tuning scripts also run on CPU.

```bash
bash scripts/setup_env.sh
source envs/main/bin/activate
source scripts/env.sh                 # repeat both `source` commands in every new shell
bash scripts/download_assets.sh eval  # FUNSD and XFUND (Japanese)
```

- The `eval` option downloads only [FUNSD](https://guillaumejaume.github.io/FUNSD/) and the Japanese subset of
  [XFUND](https://github.com/doc-analysis/XFUND). Please review their terms before downloading.
- `scripts/env.sh` enables offline mode. For the first download from the Hugging Face Hub, prefix the command with
  `HF_HUB_OFFLINE=0`, as in the examples below. To use local weights, set `MODEL=exports/lv3-ja-base`.

### Semantic Entity Recognition on XFUND (Japanese) and FUNSD

This task labels each entity as a header, a question, or an answer, using BIO tags. For English forms, replace
`--dataset xfund_ja` with `--dataset funsd`.

```bash
MODEL=llm-jp/layoutlmv3-japanese
HF_HUB_OFFLINE=0 python scripts/lv3/finetune_ser.py \
    --model_dir "$MODEL" --dataset xfund_ja --lr 2e-5 --seeds 1 \
    --steps 1000 --bs 16 --out runs/ser/metrics.json --save_dir runs/ser/models
```

To reload the fine-tuned model, load both `LayoutLMv3ForTokenClassification` and `AutoTokenizer` from
`runs/ser/models/seed-42`, and use the original image processor.

### Relation Extraction on XFUND (Japanese)

This task links each question to its answer. The evaluation uses **gold entity boundaries and types**, so it does
not measure end-to-end performance with predicted entities. As in the LayoutXLM reference implementation, each page
is split into 512-token chunks, and only question–answer pairs within the same chunk are scored. Add
`--protocol page` to score all pairs of each page instead.

```bash
MODEL=llm-jp/layoutlmv3-japanese
HF_HUB_OFFLINE=0 python scripts/lv3/finetune_re.py \
    --model_dir "$MODEL" --dataset xfund_ja --lr 2e-5 --seeds 1 \
    --steps 2000 --bs 8 --out runs/re/metrics.json --save_dir runs/re/models
```

To reload the backbone and the relation head, run the following from the repository root:

```python
from scripts.lv3.finetune_re import REModel

model = REModel.from_finetuned("runs/re/models/seed-42")
```

To reduce memory usage, add `--max_windows 4`; pages are then processed in smaller groups.

### Common Options

- The examples above use a fixed learning rate and a single seed for illustration.
- Omit `--lr` to select the learning rate on a 70/30 split of the training documents.
- Use `--tune_seeds 5 --seeds 5` to follow the five-seed protocol used for the [results](#results).
- The XFUND validation split is used as the test set.
- The JSON output contains the score of each seed and their mean under `refit_test`.
- Omit `--save_dir` to save only the metrics. Use a new model directory for each run so that saved weights are not
  overwritten.


## Pre-training

The reference run used eight NVIDIA A100 GPUs (40 GB each). Before you start:

- Complete the [installation](#installation) above.
- Obtain authorized local access to the NDL WARP PDFs. Use them only for information analysis, and do not
  redistribute them. The download script does not provide these PDFs.
- Reserve about 99 GB of disk space for the English corpus download alone, in addition to rendered pages and
  checkpoints.

```bash
export NDL_PDF_ROOT=/path/to/authorized/pdfs
bash scripts/download_assets.sh models pdfa

# 1. Corpus and vocabulary
bash scripts/data/build_all.sh
python scripts/data/build_vocab.py --step all --pages 200000 --threshold 3

# 2. VQ-KD tokenizer and MIM targets
bash scripts/vqkd/train_tokenizer.sh
torchrun --standalone --nproc_per_node=8 scripts/vqkd/encode_corpus.py \
    --ckpt runs/vqkd_dit_l16/model-epoch100.pt --tokenizer-name vqkd_dit_l16

# 3. Pre-training and export
bash scripts/lv3/launch_pretrain.sh
python scripts/lv3/export_hf.py --ckpt runs/lv3-ja-pretrain-500k/checkpoints/step_0500000 --out exports/lv3-ja-base

# 4. Evaluation
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
bash scripts/lv3/eval_ckpt.sh 500000
TASK=re bash scripts/lv3/eval_ckpt.sh 500000
```

Please refer to [DATA_FORMAT.md](DATA_FORMAT.md) for the file formats and to
[pretrain_base.yaml](configs/lv3/pretrain_base.yaml) for the training settings.

### Image Tokenizer Comparison

To reproduce the second table in the [results](#results), pre-train for 100k steps with the MIM targets of each
tokenizer, and evaluate the checkpoints at step 100,000. The layer-16 row uses the step-100,000 checkpoint of the
main run.

```bash
bash scripts/download_assets.sh beitv2
B=data/external/beitv2/vqkd_encoder_base_decoder_3x768x12_clip-d5036aa7.pth

# BEiT v2 (public)
torchrun --standalone --nproc_per_node=8 scripts/vqkd/encode_corpus.py --ckpt $B --tokenizer-name vqkd_beitv2_pub
bash scripts/lv3/beitv2_pub_pretrain.sh
CKPT_DIR=runs/lv3-ja-pretrain-beitv2-pub/checkpoints TAG=beitv2pub bash scripts/lv3/eval_ckpt.sh 100000

# DiT layer 24
LAYER=final bash scripts/vqkd/train_tokenizer.sh
torchrun --standalone --nproc_per_node=8 scripts/vqkd/encode_corpus.py \
    --ckpt runs/vqkd_dit_final/model-epoch100.pt --tokenizer-name vqkd_dit_final
bash scripts/lv3/final_teacher_pretrain.sh
CKPT_DIR=runs/lv3-ja-pretrain-dit-final/checkpoints TAG=ditfinal bash scripts/lv3/eval_ckpt.sh 100000

# Top-100 code share on the 50,000 validation pages
python scripts/vqkd/token_usage.py --out-dir runs/token_usage --pages 50000 \
    --tokenizer BEiTv2-pub=$B --tokenizer DiT-L16=runs/vqkd_dit_l16/model-epoch100.pt
```

For relation extraction, run `eval_ckpt.sh` again with `TASK=re` as in step 4 above.


## Results

SER scores are entity-level micro F1, and RE scores are micro F1 over question–answer pairs within 512-token chunks
(see [relation extraction](#relation-extraction-on-xfund-japanese)). Each entry is the mean ±
sample standard deviation over five seeds, with the learning rate selected from {1, 2, 3, 5} × 10⁻⁵ on the
training split. Values in parentheses are those reported by the original authors.

| Model | FUNSD SER | XFUND-ja SER | XFUND-ja RE |
|---|---|---|---|
| **LayoutLMv3-Japanese** (500k steps) | **0.9138** ± 0.0048 | **0.8196** ± 0.0024 | **0.8103** ± 0.0172 |
| microsoft/layoutlmv3-base | 0.9077 ± 0.0026 (0.9029) | 0.7538 ± 0.0086 | 0.6829 ± 0.0144 |
| microsoft/layoutlmv2-base-uncased | 0.8108 ± 0.0099 (0.8276) | 0.6286 ± 0.0072 | 0.4277 ± 0.0425 |
| microsoft/layoutxlm-base | 0.8053 ± 0.0064 (0.794) | 0.7869 ± 0.0050 (0.7921) | 0.6767 ± 0.0149 (0.6963) |

We also compare image tokenizers by pre-training for 100k steps with each one.

| Image tokenizer | Validation MIM accuracy | FUNSD SER | XFUND-ja SER | XFUND-ja RE | Top-100 code share |
|---|---|---|---|---|---|
| BEiT v2 (public) | 0.459 | 0.8974 | **0.8201** | 0.7744 | 79.4% |
| DiT layer 24 | 0.168 | 0.8917 | 0.8170 | 0.7656 | – |
| DiT layer 16 (ours) | 0.231 | **0.9001** | 0.8102 | **0.7958** | 11.4% |


## License

The code is released under the [Apache 2.0](LICENSE) license, except for `src/data/` and `scripts/data/`,
which are released under the [AGPL-3.0](LICENSE-AGPL) license. The pre-training data loader imports
the reading-order and text-filtering functions from `src/data/`. Third-party datasets and models are subject to
their own terms; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
