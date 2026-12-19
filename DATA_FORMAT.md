# Data format (shared contract between src/data, src/vqkd, src/lv3)

All paths are relative to the repository root.

## 1. Page shards (LayoutLMv3 corpus)

`data/corpus/shards/{split}-{shard:06d}.tar`, `split ∈ {train, val}`, 10,000 pages per shard
(last shard of a split may be smaller). Plain POSIX tar written with Python `tarfile`, members in
sample order, each sample = 2 members with the same key:

| Member | Content |
|---|---|
| `{key}.jpg` | page rendered with MuPDF and resized (squashed, aspect ratio NOT kept) to **224×224**, RGB, JPEG quality 90 |
| `{key}.json` | UTF-8 JSON, schema below |

`key = {src}_{doc}_p{page:04d}` with `src ∈ {ndl, pdfa}`; `doc` = NDL file stem (9 digits, e.g. `097000003`) or the
pdfa sample key; `page` 0-based. Keys contain only `[A-Za-z0-9_-]` (no dots).

```json
{
  "key": "ndl_097000003_p0002",
  "src": "ndl",
  "doc": "097000003",
  "page": 2,
  "page_size": [595.0, 842.0],
  "text_source": "layer",
  "lines": [
    {"text": "見出しの例", "box": [102, 88, 512, 113]},
    {"text": "本文の例", "box": [96, 140, 210, 160]}
  ],
  "quality": {"n_chars": 1234, "score": 0.97, "flags": []}
}
```

- `lines` are stored in MuPDF `get_text(sort=True)` order (blocks by y, then x), which interleaves the columns of multi-column pages; consumers MUST apply `data.reading_order.reorder_lines` (recursive XY-cut; right-to-left columns for vertical writing). The LayoutLMv3 loader does this. `box = [x0, y0, x1, y1]`, integers in **0–1000**, normalized by page width/height
  (`round(1000 * x / width)`), clamped to [0, 1000], with x0 ≤ x1 and y0 ≤ y1. A line is the LayoutLMv3 "segment":
  every token of the line gets the line's box.
- `text_source` is always `layer` (text from the PDF text layer with PyMuPDF).
- `quality.flags` ⊂ {`scanned`, `invisible_text`, `mojibake`, `low_text`}; pages with any flag other than `low_text`
  are dropped by the build unless `--keep-flagged` is given.

Per-shard index `…/{split}-{shard:06d}.idx.tsv`: one line per sample, `key\tn_lines\tn_chars\ttext_source\tsha1` (5th column = sha1 of the NFKC, whitespace-free page text, for global
dedup; readers must ignore extra columns). Next to it: `…stats.json` (build counters). pdfa shard ids start at 500000 (disjoint from NDL).
A shard is complete only when `…/{split}-{shard:06d}.done` exists (written last, after an atomic rename of the tar).

## 2. Image codes sidecar (MIM targets)

`data/corpus/codes/{tokenizer_name}/{split}-{shard:06d}.npy`: `uint16` array of shape `[n_samples, 196]`, row `i` = the
VQ-KD codes of the i-th sample of the tar, patches in row-major order of the 14×14 grid. Computed from the 224×224 jpg
(converted to float in [0, 1], tokenizer applies its own normalization). `…/{split}-{shard:06d}.keys.txt` lists the keys
in the same order (checked at load time).

## 3. VQ-KD image shards

`data/vqkd/{split}-{shard:06d}.tar`, `split ∈ {train, val}`, members `{key}.jpg` = page squashed to **448×448**,
JPEG quality 90. Train = 1,281,167 pages, val = 50,000 pages (PDFs disjoint from train and from the LayoutLMv3 `val`).

## 4. Text vocabulary

`data/vocab/xlmr_pruned/`:
- `counts.npy` — `int64[250002]`, XLM-R piece counts over a corpus sample (original `FacebookAI/xlm-roberta-base`
  fast tokenizer, ids in the HF convention), `meta.json` (threshold, pages counted, kept size V').
- `tokenizer/` — a standard HF `XLMRobertaTokenizerFast` directory (`save_pretrained`) built from a **pruned
  `sentencepiece.bpe.model`**: the original SentencePiece ModelProto with every piece removed that is not in the keep
  set. Keep set = control/special pieces ∪ every single-character piece seen in the sample ∪ pieces with count ≥
  threshold. Removed multi-character pieces are re-segmented into kept pieces by SentencePiece, not mapped to `<unk>`.
  HF convention is preserved: `<s>`=0, `<pad>`=1, `</s>`=2, `<unk>`=3, `<mask>`=V'−1.
- `orig_ids.npy` — `int64[V']`, for each new id the original XLM-R id of the same piece string (used to copy embedding
  rows at initialization).

The pretraining loader and the fine-tuning scripts both use `tokenizer/` directly (no id remapping), so the released
model works with `AutoTokenizer`.

## 5. Splits and leakage

- PDFs, not pages, are split. LayoutLMv3 `val` (20,000 pages) and VQ-KD `val` (50,000 pages) come from PDFs that never
  appear in any `train` split.
- Evaluation sets (FUNSD, XFUND(ja)) are never in any training split.
