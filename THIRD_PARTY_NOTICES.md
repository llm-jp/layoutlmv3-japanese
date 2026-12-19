# Third-party notices

This repository contains code adapted from the projects below, and the released model contains weights derived from
XLM-RoBERTa.

## Code adapted into this repository

### huggingface/transformers — `models/layoutlmv3/modeling_layoutlmv3.py`
Used in: `src/lv3/attention.py`, `src/lv3/modeling.py` (relative-position bucketing, embedding and attention
computation re-expressed with gradients and fused kernels).

    Copyright 2022 Microsoft Research and The HuggingFace Inc. team.
    Licensed under the Apache License, Version 2.0 (the "License");
    you may not use this file except in compliance with the License.
    You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
    Unless required by applicable law or agreed to in writing, software distributed under the License is
    distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.

Changes: rewritten as functional code; bias computed with gradients; SDPA / FlexAttention backends.

### microsoft/unilm — `beit/masking_generator.py`, `beit2/norm_ema_quantizer.py`, `beit2/modeling_vqkd.py`, `beit2/modeling_finetune.py`
Used in: `src/lv3/masking.py` (blockwise masking), `src/vqkd/quantizer.py`, `src/vqkd/vit.py`, `src/vqkd/model.py`.
(The unilm `layoutlmv3` and `layoutlmft` folders are CC BY-NC-SA 4.0; **no code from them is used**.)

    The MIT License (MIT)

    Copyright (c) Microsoft Corporation

    Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
    documentation files (the "Software"), to deal in the Software without restriction, including without limitation
    the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and
    to permit persons to whom the Software is furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all copies or substantial portions
    of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
    THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
    TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

## Weights and tokenizer inside the released model

### FacebookAI/xlm-roberta-base (fairseq)
Text embedding rows, encoder layers and the SentencePiece model (pruned) are initialized / derived from it.
License: MIT — "Copyright (c) Facebook, Inc. and its affiliates." (same MIT terms as above).

## Models and tools used during training only (not redistributed)

- VQ-KD teacher: microsoft/dit-large (MIT).
- Image tokenizer comparison only: the public BEiT v2 VQ-KD tokenizer (microsoft/unilm beit2).

## Data-building code

`src/data/` and `scripts/data/` use PyMuPDF (GNU AGPL-3.0) and are licensed under the AGPL-3.0
(`LICENSE-AGPL`). The rest of the repository is licensed under the Apache License 2.0 (`LICENSE`).
