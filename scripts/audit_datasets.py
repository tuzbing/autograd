#!/usr/bin/env python3
"""
只读预训练数据集全自动准入质检脚本 (Pre-flight Data Audit Gate)

在正式开启长程预训练前，对全部预训练数据集进行单遍分层抽样只读体检（默认零写盘）：
  1. 分片健康度与过滤留存率：检测空分片（防 Google Drive I/O 假死）、低留存率与空 Val 分片
  2. 分词压缩率与语种纯度：基于 nanochat BPE 词表测算 Bytes/Token、非英文混入率与 UTF-8 损坏率
  3. 版式乱码与抽取残骸率：检测 PDF 跨行断词、无标点碎行、字母词占比异常与网页交互控件残骸
  4. 文档内部重复率：测算单篇文档内部重复行字符占比与 5-gram 词级复读率（防注意力坍缩与梯度尖峰）
  5. 库内/跨库 MinHash 重叠率与 Val 污染审计：基于确定性 64-perm 5-gram MinHash LSH + 13-gram 泄漏检测
  6. 参考模型 bpb 分位数探针：复用已有 GGUF 模型测算单文档 bpb 的 P10 / P50 / P90 / P99 分位数
  7. 自动分级问题清单与极端坏样本抽检摘要：按 [FAIL] / [WARN] / [INFO] 输出可直接执行的修复清单

用法（Colab 或本地均可直接运行，纯只读不改任何数据文件）：
  !python /content/drive/MyDrive/colab_workspace/autograd/scripts/audit_datasets.py
"""

import argparse
import gzip
import hashlib
import json
import math
import pickle
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT_DIR = Path(__file__).resolve().parent
if not (ROOT_DIR / "train_gpt2.py").exists() and (ROOT_DIR.parent / "train_gpt2.py").exists():
    ROOT_DIR = ROOT_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from text_dataset import (
    DEFAULT_DATASET_WEIGHTS,
    ROW_SPLIT_DATASETS,
    _discover_files,
    _extract_record_text,
    is_row_split_val,
    resolve_split_files,
)

# 代码与强公式/符号型数据集（其天然 Bytes/Token 略低于纯英文散文，且短行/符号占比更高）
CODE_OR_SYMBOLIC_DATASETS = {
    "stackv2_edu_filtered",
    "OpenCodeReasoning",
    "OpenCodeInstruct",
    "UltraTextbooks-2.0",
    "python_enhancement_proposals_filtered",
    "Telco-Common-Corpus",
    "arxiv_papers_filtered",
    "OpenMathReasoning",
    "Mixture-of-Thoughts",
    "OpenThoughts3-1.2M",
    "OpenScienceReasoning-2",
    "Nemotron-Pretraining-Specialized-v1.1",
    "Nemotron-Pretraining-Specialized-v1",
    "gsm8k",
    "hendrycks_math",
    "proofwiki-math",
    "olympiad-books-open-source",
    "procedural-pile",
    "finemath",
}

EN_STOPWORDS = (" the ", " of ", " and ", " to ", " in ", " is ", " that ", " for ", " with ", " as ")
WIDGET_GARBAGE_PATTERNS = (
    "drag the letters",
    "drop zone",
    "click the check button",
    "click on the squares",
    "enable javascript",
    "accept all cookies",
    "interactive h5p",
)
HYPHEN_BREAK_RE = re.compile(r"[a-z]{2,}-\n\s*[a-z]{2,}")
WORD_RE = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")
ELLIPSIS_RE = re.compile(r"\.{3,}|…")
PARA_SPLIT_RE = re.compile(r"\n\s*\n")
_RK_HIGH_POW = np.uint64(pow(0x9E3779B97F4A7C15, 11, 1 << 64))

# 固定种子的 128 路确定性无溢出 MinHash 线性变换常数（质数域 Mersenne 2^61 - 1，不受 PYTHONHASHSEED 影响）
MERSENNE_PRIME = (1 << 61) - 1
_MH_P = np.uint64(MERSENNE_PRIME)
_MH_MASK30 = np.uint64((1 << 30) - 1)
_MH_MASK31 = np.uint64((1 << 31) - 1)
_MH_RNG = np.random.default_rng(20261231)
MINHASH_NUM_PERM = 128
MINHASH_BANDS = 32
MINHASH_ROWS = 4
_MH_A = _MH_RNG.integers(1, MERSENNE_PRIME - 1, size=(1, MINHASH_NUM_PERM), dtype=np.uint64) | np.uint64(1)
_MH_A_LO = _MH_A & _MH_MASK30
_MH_A_HI = _MH_A >> np.uint64(30)
_MH_B = _MH_RNG.integers(0, MERSENNE_PRIME - 1, size=(1, MINHASH_NUM_PERM), dtype=np.uint64)
_SM_C0 = np.uint64(0x9E3779B97F4A7C15)
_SM_C1 = np.uint64(0xBF58476D1CE4E5B9)
_SM_C2 = np.uint64(0x94D049BB133111EB)
_SM_C3 = np.uint64(0xD6E8FEB86659FD93)
_SM_C4 = np.uint64(0xA0761D6478BD642F)
_WORD_HASH_CACHE = {}


class AuditTokenizer:
    def __init__(self, tokenizer_dir):
        tokenizer_path = Path(tokenizer_dir).expanduser().resolve() / "tokenizer.pkl"
        if not tokenizer_path.exists():
            raise FileNotFoundError(f"未找到分词器文件: {tokenizer_path}")
        with tokenizer_path.open("rb") as f:
            self.enc = pickle.load(f)
        self.vocab_size = self.enc.n_vocab
        self.bos_id = self.enc.encode_single_token("<|bos|>")
        self.special_ids = {
            self.enc.encode_single_token(tok) for tok in self.enc.special_tokens_set
        }
        self.token_bytes = np.zeros(self.vocab_size, dtype=np.int64)
        for tid in range(self.vocab_size):
            if tid not in self.special_ids:
                self.token_bytes[tid] = len(self.enc.decode_single_token_bytes(tid))

    def encode_batch(self, texts, num_threads=4):
        return self.enc.encode_ordinary_batch(texts, num_threads=num_threads)


def parse_args():
    default_ws = ROOT_DIR.parent
    p = argparse.ArgumentParser(description="只读预训练数据集全自动质量、版式、重复率与 bpb 分位数质检脚本")
    p.add_argument(
        "--data-dir",
        type=str,
        default=str(default_ws / "datasets2"),
        help="数据集根目录（默认 ../datasets2）",
    )
    p.add_argument(
        "--tokenizer-dir",
        type=str,
        default=str(default_ws / "tokenizer"),
        help="包含 tokenizer.pkl 的目录（默认 ../tokenizer）",
    )
    p.add_argument(
        "--ref-ckpt",
        type=str,
        default="auto",
        help="参考 GGUF 模型路径；默认 'auto' 自动查找 ../checkpoint 下最新模型，传 'none' 跳过模型 bpb 探针",
    )
    p.add_argument("--no-model", action="store_true", help="跳过参考模型 bpb 分位数计算（纯 CPU 极速模式）")
    p.add_argument("--device-type", choices=["cuda", "mps", "cpu"], default="cuda")
    p.add_argument("--use-gemm", choices=["fp32", "fp16", "fp8"], default="fp8")
    p.add_argument("--use-bf16", type=int, choices=[0, 1], default=1)
    p.add_argument(
        "--docs-per-dataset",
        type=int,
        default=240,
        help="每个数据集分层抽样检查的训练文档数（默认 240）",
    )
    p.add_argument(
        "--val-docs-per-dataset",
        type=int,
        default=48,
        help="每个数据集抽样检查的验证集文档数，用于验证集健康度与 Train-Val 泄漏审计（默认 48）",
    )
    p.add_argument(
        "--max-shards-per-dataset",
        type=int,
        default=6,
        help="每个数据集跨头/中/尾均匀抽样的最大分片数，避免遍历百 GB 冷云盘文件（默认 6）",
    )
    p.add_argument(
        "--max-raw-rows-per-shard",
        type=int,
        default=12000,
        help="单个分片最多扫描的原始行数上限，超限即截断并记录低留存风险（默认 12000）",
    )
    p.add_argument(
        "--bpb-docs-per-dataset",
        type=int,
        default=32,
        help="每个数据集送入参考模型测算单文档 bpb 分位数的样本数（默认 32）",
    )
    p.add_argument(
        "--jaccard-threshold",
        type=float,
        default=0.75,
        help="MinHash 近似重复判定的 Jaccard 阈值（默认 0.75）",
    )
    p.add_argument(
        "--include-unlisted",
        action="store_true",
        help="同时扫描 --data-dir 下存在但未列入 DEFAULT_DATASET_WEIGHTS 的子目录",
    )
    p.add_argument(
        "--json-out",
        type=str,
        default=None,
        help="可选：将完整质检指标与问题清单导出为 JSON 文件（默认不写任何文件）",
    )
    return p.parse_args()


def auto_discover_ref_ckpt(ref_arg, workspace_dir):
    if not ref_arg or str(ref_arg).strip().lower() in ("none", "off", "0", "false"):
        return None
    if ref_arg != "auto":
        p = Path(ref_arg).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"指定的 --ref-ckpt 不存在: {p}")
        return p

    preferred = workspace_dir / "checkpoint/gpt2_d18_v2_expanded/model_020000.gguf"
    if preferred.is_file():
        return preferred

    ckpt_root = workspace_dir / "checkpoint"
    candidates = []
    if ckpt_root.is_dir():
        candidates.extend(ckpt_root.rglob("model_*.gguf"))
    local_ckpt_root = ROOT_DIR / "checkpoints"
    if local_ckpt_root.is_dir():
        candidates.extend(local_ckpt_root.rglob("model_*.gguf"))
    if not candidates:
        return None
    candidates.sort(key=lambda x: (x.stat().st_mtime, x.name))
    return candidates[-1]


def select_evenly_spaced_files(files, max_shards):
    n = len(files)
    if n <= max_shards:
        return list(enumerate(files))
    indices = sorted({int(round(i)) for i in np.linspace(0, n - 1, max_shards)})
    return [(idx, files[idx]) for idx in indices]


def sample_dataset_split(
    ds_dir,
    split,
    target_docs,
    max_shards,
    max_raw_rows_per_shard,
):
    """
    严格只读、与 text_dataset.py 过滤和切分语义一致的分层抽样器。
    对按行切分数据集 (use_row_split=True)，在每个独立分片/行组起点对齐局部有效行序号，
    确保分片截断抽样时 train ((idx & 63) != 0) 与 val ((idx & 63) == 0) 严格互斥无假阳性重叠。
    """
    ds_name = ds_dir.name
    all_files = _discover_files(ds_dir)
    zero_byte_files = sum(1 for p in all_files if p.stat().st_size == 0)
    split_files = resolve_split_files(ds_dir, split)
    other_split = "val" if split == "train" else "train"
    use_row_split = (ds_name in ROW_SPLIT_DATASETS) or (
        len(split_files) == 1 and split_files == resolve_split_files(ds_dir, other_split)
    )

    chosen_shards = select_evenly_spaced_files(split_files, max_shards)
    quota_per_shard = max(1, math.ceil(target_docs / max(1, len(chosen_shards))))

    docs = []
    raw_scanned = 0
    raw_kept = 0
    empty_sampled_shards = []

    for shard_pos, filepath in chosen_shards:
        if filepath.stat().st_size == 0:
            empty_sampled_shards.append(filepath.name)
            continue

        shard_docs_before = len(docs)
        shard_raw = 0
        shard_valid_before_split = 0
        suffix = filepath.suffix.lower()

        if suffix == ".parquet":
            pf = pq.ParquetFile(filepath)
            schema_names = set(pf.schema.names)
            wanted_cols = [
                c for c in (
                    "text", "article", "content", "markdown", "body", "code",
                    "book_key", "title", "problem", "solution", "collection",
                    "question", "answer", "generated_solution", "pass_rate_72b_tir",
                    "input", "output", "deepseek_reasoning", "deepseek_solution", "domain",
                    "metadata", "id", "responses", "reference_answer",
                )
                if c in schema_names
            ]
            if wanted_cols:
                if split == "train":
                    rg_indices = select_evenly_spaced_files(list(range(pf.num_row_groups)), min(8, max(1, pf.num_row_groups)))
                else:
                    rg_indices = [(ri, ri) for ri in range(min(8, max(1, pf.num_row_groups)))]
                for _, rg_i in rg_indices:
                    if len(docs) - shard_docs_before >= quota_per_shard or shard_raw >= max_raw_rows_per_shard:
                        break
                    local_kept_idx = 0
                    for rb in pf.iter_batches(batch_size=128, row_groups=[rg_i], columns=wanted_cols):
                        for row_obj in rb.to_pylist():
                            shard_raw += 1
                            raw_scanned += 1
                            txt = _extract_record_text(row_obj, ds_name)
                            if not txt:
                                if shard_raw >= max_raw_rows_per_shard:
                                    break
                                continue
                            shard_valid_before_split += 1
                            raw_kept += 1
                            is_val_doc = is_row_split_val(str(txt)) if use_row_split else False
                            take = (not use_row_split) or (is_val_doc if split in ("val", "test") else (not is_val_doc))
                            local_kept_idx += 1
                            if take:
                                docs.append({"text": str(txt), "shard": filepath.name, "shard_idx": shard_pos})
                                if len(docs) - shard_docs_before >= quota_per_shard or len(docs) >= target_docs:
                                    break
                            if shard_raw >= max_raw_rows_per_shard:
                                break
                        if len(docs) - shard_docs_before >= quota_per_shard or len(docs) >= target_docs or shard_raw >= max_raw_rows_per_shard:
                            break

        elif filepath.name.lower().endswith((".jsonl", ".ndjson", ".json.gz", ".jsonl.gz")):
            is_gz = filepath.name.lower().endswith(".gz")
            local_kept_idx = 0
            with (gzip.open(filepath, "rb") if is_gz else filepath.open("rb")) as f:
                for raw_line in f:
                    raw_line = raw_line.strip()
                    if not raw_line:
                        continue
                    shard_raw += 1
                    raw_scanned += 1
                    try:
                        obj = json.loads(raw_line)
                    except Exception:
                        if shard_raw >= max_raw_rows_per_shard:
                            break
                        continue
                    txt = _extract_record_text(obj, ds_name)
                    if not txt:
                        if shard_raw >= max_raw_rows_per_shard:
                            break
                        continue
                    shard_valid_before_split += 1
                    raw_kept += 1
                    is_val_doc = is_row_split_val(str(txt)) if use_row_split else False
                    take = (not use_row_split) or (is_val_doc if split in ("val", "test") else (not is_val_doc))
                    local_kept_idx += 1
                    if take:
                        docs.append({"text": str(txt), "shard": filepath.name, "shard_idx": shard_pos})
                        if len(docs) - shard_docs_before >= quota_per_shard or len(docs) >= target_docs:
                            break
                    if shard_raw >= max_raw_rows_per_shard:
                        break

        elif suffix == ".txt":
            raw_txt = filepath.read_text(encoding="utf-8", errors="replace")
            chunks = [c for c in raw_txt.split("\n\n") if len(c.strip()) >= 64]
            if not chunks and raw_txt.strip():
                chunks = [raw_txt[:32768]]
            local_kept_idx = 0
            for chunk in chunks:
                shard_raw += 1
                raw_scanned += 1
                shard_valid_before_split += 1
                raw_kept += 1
                is_val_doc = is_row_split_val(str(chunk)) if use_row_split else False
                take = (not use_row_split) or (is_val_doc if split in ("val", "test") else (not is_val_doc))
                local_kept_idx += 1
                if take:
                    docs.append({"text": chunk, "shard": filepath.name, "shard_idx": shard_pos})
                    if len(docs) - shard_docs_before >= quota_per_shard or len(docs) >= target_docs:
                        break
                if shard_raw >= max_raw_rows_per_shard:
                    break

        if shard_valid_before_split == 0:
            empty_sampled_shards.append(filepath.name)
        if len(docs) >= target_docs:
            break

    return docs[:target_docs], {
        "total_files": len(all_files),
        "split_files": len(split_files),
        "zero_byte_files": zero_byte_files,
        "sampled_shards": len(chosen_shards),
        "empty_sampled_shards": empty_sampled_shards,
        "raw_scanned": raw_scanned,
        "raw_kept": raw_kept,
        "keep_rate": (raw_kept / raw_scanned) if raw_scanned > 0 else 0.0,
        "use_row_split": use_row_split,
    }


def analyze_single_document(text, tokens, is_code_or_symbolic):
    """
    计算单篇文档的分词压缩率、语种纯度、版式乱码指标、内部重复率以及跨进程确定性哈希指纹。
    对超长书籍截取前 32,768 字符参与细粒度文本与 n-gram 统计，保证单篇耗时在毫秒级。
    """
    sample_text = text[:32768]
    utf8_bytes = sample_text.encode("utf-8", errors="replace")
    n_bytes = len(utf8_bytes)
    n_chars = max(1, len(sample_text))
    n_tokens = max(1, len(tokens))
    bpt = n_bytes / n_tokens

    # 1. 字符熵与编码异常率（不可见控制字符、替换符比例、非目标语种占比、字符集香农熵）
    repl_cnt = sample_text.count("\ufffd")
    ctrl_cnt = sum(
        1 for ch in sample_text
        if (ord(ch) < 32 and ch not in ("\n", "\r", "\t"))
        or (0x7F <= ord(ch) <= 0x9F)
        or (0xE000 <= ord(ch) <= 0xF8FF)
    )
    bad_char_ratio = (repl_cnt + ctrl_cnt) / n_chars
    non_ascii_chars = sum(1 for ch in sample_text if ord(ch) > 127)
    non_ascii_ratio = non_ascii_chars / n_chars
    char_cnts = np.fromiter(Counter(sample_text).values(), dtype=np.float64)
    char_probs = char_cnts / n_chars
    char_entropy = float(-(char_probs * np.log2(char_probs)).sum())

    low_pad = " " + sample_text[:12000].lower().replace("\n", " ") + " "
    stop_hits = sum(low_pad.count(sw) for sw in EN_STOPWORDS)
    word_list = WORD_RE.findall(sample_text.lower())
    n_words = max(1, len(word_list))
    stop_density = stop_hits / n_words
    is_non_english = (
        (not is_code_or_symbolic)
        and len(sample_text) >= 300
        and ((non_ascii_ratio > 0.12 and stop_density < 0.025) or (len(sample_text) >= 600 and stop_density < 0.012))
    )

    # 2. 词法与句法结构比例 + 版式乱码特征（平均词长、标点/字母数字比、大写占比、省略号密度、停用词命中率）
    ws_tokens = sample_text.split()
    n_ws = max(1, len(ws_tokens))
    alpha_words = sum(1 for w in ws_tokens if any(c.isalpha() for c in w))
    alpha_word_ratio = alpha_words / n_ws
    alpha_num_words = [w for w in word_list if w[0].isalnum()]
    mean_word_len = sum(len(w) for w in alpha_num_words) / max(1, len(alpha_num_words))
    alnum_chars = sum(ch.isalnum() for ch in sample_text)
    punct_chars = sum((not ch.isalnum() and not ch.isspace()) for ch in sample_text)
    punct_alnum_ratio = punct_chars / max(1, alnum_chars)
    alpha_chars = sum(ch.isalpha() for ch in sample_text)
    upper_ratio = (sum(ch.isupper() for ch in sample_text) / alpha_chars) if alpha_chars > 0 else 0.0
    ellipsis_per_1k = (len(ELLIPSIS_RE.findall(sample_text)) * 1000.0) / n_words

    non_empty_lines = [ln.strip() for ln in sample_text.splitlines() if ln.strip()]
    n_lines = max(1, len(non_empty_lines))
    short_unpunct_lines = sum(
        1 for ln in non_empty_lines
        if len(ln) < 35 and ln[-1] not in (".", "!", "?", ":", ";", '"', "'", ")", "]", "}")
    )
    short_line_ratio = short_unpunct_lines / n_lines if len(non_empty_lines) >= 6 else 0.0
    hyphen_breaks = len(HYPHEN_BREAK_RE.findall(sample_text))
    hyphen_per_1k_words = (hyphen_breaks * 1000.0) / n_words
    has_widget_garbage = any(pat in low_pad for pat in WIDGET_GARBAGE_PATTERNS)

    garble_reasons = []
    if repl_cnt > 0 or ctrl_cnt > 2 or bad_char_ratio > 0.001:
        garble_reasons.append("unicode_mojibake")
    if len(sample_text) >= 120:
        if char_entropy < 2.50:
            garble_reasons.append("low_char_entropy")
        elif char_entropy > (6.20 if is_code_or_symbolic else 5.75):
            garble_reasons.append("high_char_entropy")
    if has_widget_garbage:
        garble_reasons.append("web_widget_remnant")
    if len(ws_tokens) >= 40:
        if mean_word_len < 2.2 or mean_word_len > (18.0 if is_code_or_symbolic else 13.0):
            garble_reasons.append("abnormal_word_len")
        if punct_alnum_ratio > (0.95 if is_code_or_symbolic else 0.35):
            garble_reasons.append("high_punct_ratio")
        if alpha_chars >= 100 and upper_ratio > (0.55 if is_code_or_symbolic else 0.35):
            garble_reasons.append("high_upper_ratio")
    if is_code_or_symbolic:
        if alpha_word_ratio < 0.30 and len(ws_tokens) >= 40:
            garble_reasons.append("low_alpha_ratio")
    else:
        if alpha_word_ratio < 0.65 and len(ws_tokens) >= 40:
            garble_reasons.append("low_alpha_ratio")
        if short_line_ratio > 0.60 and len(non_empty_lines) >= 12:
            garble_reasons.append("fragmented_short_lines")
        if hyphen_per_1k_words > 12.0:
            garble_reasons.append("pdf_hyphen_breaks")
        if ellipsis_per_1k > 30.0 and len(ws_tokens) >= 40:
            garble_reasons.append("high_ellipsis_density")

    # 3. 内部局部重复率（重复行占比 + 重复段落占比 + Top 2~4-gram 字符占比 + 5-gram 重复占比）
    seen_lines = set()
    dup_line_chars = 0
    total_line_chars = 0
    for ln in non_empty_lines:
        l_len = len(ln)
        total_line_chars += l_len
        if l_len >= 20:
            if ln in seen_lines:
                dup_line_chars += l_len
            else:
                seen_lines.add(ln)
    dup_line_frac = (dup_line_chars / total_line_chars) if total_line_chars > 0 else 0.0

    paragraphs = [p.strip() for p in PARA_SPLIT_RE.split(sample_text) if p.strip()]
    seen_paras = set()
    dup_para_chars = 0
    total_para_chars = 0
    for para in paragraphs:
        p_len = len(para)
        total_para_chars += p_len
        if p_len >= 40:
            if para in seen_paras:
                dup_para_chars += p_len
            else:
                seen_paras.add(para)
    dup_para_frac = (dup_para_chars / total_para_chars) if total_para_chars > 0 else 0.0

    top2_frac = top3_frac = top4_frac = 0.0
    if len(alpha_num_words) >= 10:
        w_slice = alpha_num_words[:4100]
        if len(_WORD_HASH_CACHE) > 250000:
            _WORD_HASH_CACHE.clear()
        for w in set(w_slice):
            if w not in _WORD_HASH_CACHE:
                _WORD_HASH_CACHE[w] = int.from_bytes(hashlib.blake2b(w.encode("utf-8"), digest_size=8).digest(), "little")
        wh = np.fromiter((_WORD_HASH_CACHE[w] for w in w_slice), dtype=np.uint64, count=len(w_slice))
        wl = np.fromiter((len(w) for w in w_slice), dtype=np.int32, count=len(w_slice))
        w_chars_total = max(1, int(wl.sum()))
        cov = np.zeros(len(w_slice), dtype=bool)
        with np.errstate(over="ignore"):
            h2 = (wh[:-1] * _SM_C0) ^ (wh[1:] * _SM_C1)
            u2, c2 = np.unique(h2, return_counts=True)
            m2 = int(c2.argmax())
            if int(c2[m2]) > 1:
                for p in np.flatnonzero(h2 == u2[m2]):
                    cov[p:p + 2] = True
                top2_frac = int(wl[cov].sum()) / w_chars_total
                cov.fill(False)
            h3 = h2[:-1] ^ (wh[2:] * _SM_C2)
            u3, c3 = np.unique(h3, return_counts=True)
            m3 = int(c3.argmax())
            if int(c3[m3]) > 1:
                for p in np.flatnonzero(h3 == u3[m3]):
                    cov[p:p + 3] = True
                top3_frac = int(wl[cov].sum()) / w_chars_total
                cov.fill(False)
            h4 = h3[:-1] ^ (wh[3:] * _SM_C3)
            u4, c4 = np.unique(h4, return_counts=True)
            m4 = int(c4.argmax())
            if int(c4[m4]) > 1:
                for p in np.flatnonzero(h4 == u4[m4]):
                    cov[p:p + 4] = True
                top4_frac = int(wl[cov].sum()) / w_chars_total
            h5 = h4[:-1] ^ (wh[4:] * _SM_C4)
            h5 = (h5 ^ (h5 >> np.uint64(30))) * _SM_C1
            h5 = (h5 ^ (h5 >> np.uint64(27))) * _SM_C2
            h5 = (h5 ^ (h5 >> np.uint64(31))) & _MH_P
        shingle_hashes = np.unique(h5)
        dup_5gram_frac = 1.0 - (shingle_hashes.size / h5.size)
    else:
        dup_5gram_frac = 0.0
        shingle_hashes = np.array([], dtype=np.uint64)
    top_ngram_frac = max(top2_frac, top3_frac, top4_frac)

    # 128-perm 确定性无溢出 GF(2^61 - 1) MinHash 签名（高低 30/31 位拆分避免 uint64 乘法截断溢出）
    if shingle_hashes.size >= 4:
        x_lo = (shingle_hashes & _MH_MASK30)[:, None]
        x_hi = (shingle_hashes >> np.uint64(30))[:, None]
        p0 = x_lo * _MH_A_LO
        p1 = x_lo * _MH_A_HI + x_hi * _MH_A_LO
        p2 = x_hi * _MH_A_HI
        t1 = ((p1 & _MH_MASK31) << np.uint64(30)) + (p1 >> np.uint64(31))
        t2 = ((p2 & np.uint64(1)) << np.uint64(60)) + (p2 >> np.uint64(1))
        vals = p0 + t1
        vals = (vals & _MH_P) + (vals >> np.uint64(61))
        vals = vals + t2 + _MH_B
        vals = (vals & _MH_P) + (vals >> np.uint64(61))
        vals = (vals & _MH_P) + (vals >> np.uint64(61))
        vals = np.where(vals == _MH_P, np.uint64(0), vals)
        minhash_sig = vals.min(axis=0)
    else:
        minhash_sig = None

    # 13-gram 密集无偏移指纹（步长=1 向量化多项式哈希，消除跨篇长变步长偏移假阳性）
    grams13 = set()
    if len(alpha_num_words) >= 13:
        w13 = wh[:2048]
        with np.errstate(over="ignore"):
            h13 = np.zeros(w13.size - 12, dtype=np.uint64)
            for k in range(13):
                h13 = h13 * _SM_C0 + w13[k:w13.size - 12 + k]
        grams13 = set(map(int, h13))

    norm_flat = " ".join(alpha_num_words[:2048]).encode("utf-8")
    exact_hash = hashlib.blake2b(norm_flat, digest_size=16).hexdigest() if alpha_num_words else ""

    # 4. 跨文档段落与页脚免责/版权套话 64-bit Rabin-Karp 滚动哈希指纹
    boilerplate_spans = {}
    edge_paras = [paragraphs[0], paragraphs[-1]] if len(paragraphs) >= 3 else (paragraphs[-1:] if len(paragraphs) == 2 else [])
    for para in edge_paras:
        norm_p = " ".join(para.lower().split())
        if len(norm_p) >= 48:
            ph = int.from_bytes(hashlib.blake2b(norm_p.encode("utf-8"), digest_size=8).digest(), "little")
            boilerplate_spans[ph] = norm_p[:96]
    tail_cand = [w for w in WORD_RE.findall(text[-2048:].lower()) if w[0].isalnum()]
    total_doc_words = len(alpha_num_words) if len(text) <= 32768 else max(len(alpha_num_words), len(tail_cand))
    tail_quota = min(48, total_doc_words // 3)
    tail_words = tail_cand[-tail_quota:] if tail_quota >= 12 else []
    if len(tail_words) >= 12:
        for w in set(tail_words):
            if w not in _WORD_HASH_CACHE:
                _WORD_HASH_CACHE[w] = int.from_bytes(hashlib.blake2b(w.encode("utf-8"), digest_size=8).digest(), "little")
        tw = [np.uint64(_WORD_HASH_CACHE[w]) for w in tail_words]
        with np.errstate(over="ignore"):
            rh = np.uint64(0)
            for k in range(12):
                rh = rh * _SM_C0 + tw[k]
            boilerplate_spans.setdefault(int(rh), " ".join(tail_words[:12]))
            for i in range(len(tw) - 12):
                rh = (rh - tw[i] * _RK_HIGH_POW) * _SM_C0 + tw[i + 12]
                boilerplate_spans.setdefault(int(rh), " ".join(tail_words[i + 1:i + 13]))

    t2_lim, t3_lim, t4_lim = (0.35, 0.32, 0.30) if is_code_or_symbolic else (0.20, 0.18, 0.16)
    is_high_rep = (
        dup_5gram_frac > 0.25
        or dup_line_frac > 0.30
        or dup_para_frac > 0.30
        or (len(alpha_num_words) >= 40 and (top2_frac > t2_lim or top3_frac > t3_lim or top4_frac > t4_lim))
    )
    quality_score = (
        min(bpt, 5.5) * 0.25
        + (1.0 - min(1.0, max(dup_5gram_frac, dup_line_frac, dup_para_frac, top_ngram_frac))) * 0.35
        + (0.0 if garble_reasons else 0.25)
        + min(math.log2(max(2, len(text))) / 15.0, 1.0) * 0.15
    )

    return {
        "bpt": bpt,
        "n_tokens": len(tokens),
        "n_chars": len(text),
        "char_entropy": char_entropy,
        "bad_char_ratio": bad_char_ratio,
        "non_ascii_ratio": non_ascii_ratio,
        "stop_density": stop_density,
        "is_non_english": is_non_english,
        "repl_or_ctrl": repl_cnt + ctrl_cnt,
        "alpha_word_ratio": alpha_word_ratio,
        "mean_word_len": mean_word_len,
        "punct_alnum_ratio": punct_alnum_ratio,
        "upper_ratio": upper_ratio,
        "ellipsis_per_1k": ellipsis_per_1k,
        "short_line_ratio": short_line_ratio,
        "hyphen_per_1k": hyphen_per_1k_words,
        "is_garbled": bool(garble_reasons),
        "garble_reasons": garble_reasons,
        "dup_line_frac": dup_line_frac,
        "dup_para_frac": dup_para_frac,
        "top_ngram_frac": top_ngram_frac,
        "dup_5gram_frac": dup_5gram_frac,
        "is_high_rep": is_high_rep,
        "quality_score": quality_score,
        "boilerplate_spans": boilerplate_spans,
        "exact_hash": exact_hash,
        "minhash_sig": minhash_sig,
        "shingle_hashes": shingle_hashes,
        "grams13": grams13,
    }


def compute_minhash_lsh_overlaps(doc_records, jaccard_threshold):
    """
    利用 16 Bands × 4 Rows LSH 桶快速检索全部文档间的近似重复对 (Jaccard >= threshold)。
    同时统计：
      - 各数据集内部重复文档占比 (intra_dup_doc_ids)
      - 跨数据集重叠文档集合 cross_overlap_doc_ids[(ds_a, ds_b)]
    """
    buckets = defaultdict(list)
    for idx, rec in enumerate(doc_records):
        sig = rec["minhash_sig"]
        if sig is None:
            continue
        for band_i in range(MINHASH_BANDS):
            band_tuple = (band_i, *map(int, sig[band_i * MINHASH_ROWS:(band_i + 1) * MINHASH_ROWS]))
            buckets[band_tuple].append(idx)

    candidate_pairs = set()
    exact_buckets = defaultdict(list)
    for idx, rec in enumerate(doc_records):
        if rec["exact_hash"]:
            exact_buckets[rec["exact_hash"]].append(idx)

    for group in exact_buckets.values():
        if len(group) > 1:
            for i in range(len(group)):
                for j in range(i + 1, min(len(group), i + 64)):
                    a, b = (group[i], group[j]) if group[i] < group[j] else (group[j], group[i])
                    candidate_pairs.add((a, b))

    for group in buckets.values():
        if len(group) > 1:
            cap_group = group[:128]
            for i in range(len(cap_group)):
                for j in range(i + 1, len(cap_group)):
                    a, b = (cap_group[i], cap_group[j]) if cap_group[i] < cap_group[j] else (cap_group[j], cap_group[i])
                    candidate_pairs.add((a, b))

    intra_dup_doc_ids = defaultdict(set)
    cross_overlap_doc_ids = defaultdict(set)
    sample_cross_hits = []
    n_docs = len(doc_records)
    intra_parent = list(range(n_docs))
    global_parent = list(range(n_docs))

    for a, b in sorted(candidate_pairs):
        ra, rb = doc_records[a], doc_records[b]
        is_exact = bool(ra["exact_hash"] and ra["exact_hash"] == rb["exact_hash"])
        if is_exact:
            jac = 1.0
        else:
            sa, sb = ra["shingle_hashes"], rb["shingle_hashes"]
            if sa.size == 0 or sb.size == 0:
                continue
            inter_n = int(np.intersect1d(sa, sb, assume_unique=True).size)
            union_n = int(sa.size + sb.size - inter_n)
            if union_n <= 0:
                continue
            jac = inter_n / union_n

        if jac < jaccard_threshold:
            continue

        ga, gb = a, b
        while global_parent[ga] != ga:
            global_parent[ga] = global_parent[global_parent[ga]]
            ga = global_parent[ga]
        while global_parent[gb] != gb:
            global_parent[gb] = global_parent[global_parent[gb]]
            gb = global_parent[gb]
        if ga != gb:
            global_parent[gb] = ga

        ds_a, ds_b = ra["ds_name"], rb["ds_name"]
        if ds_a == ds_b:
            ia, ib = a, b
            while intra_parent[ia] != ia:
                intra_parent[ia] = intra_parent[intra_parent[ia]]
                ia = intra_parent[ia]
            while intra_parent[ib] != ib:
                intra_parent[ib] = intra_parent[intra_parent[ib]]
                ib = intra_parent[ib]
            if ia != ib:
                intra_parent[ib] = ia
        else:
            cross_overlap_doc_ids[(ds_a, ds_b)].add(a)
            cross_overlap_doc_ids[(ds_b, ds_a)].add(b)
            if len(sample_cross_hits) < 20:
                sample_cross_hits.append((jac, ds_a, ra["snippet"], ds_b, rb["snippet"]))

    # 按连通分量聚成近似重复簇，每个簇仅保留 quality_score 最高的一篇，其余计为待淘汰重复样本
    intra_clusters = defaultdict(list)
    global_clusters = defaultdict(list)
    for i in range(n_docs):
        ri = i
        while intra_parent[ri] != ri:
            intra_parent[ri] = intra_parent[intra_parent[ri]]
            ri = intra_parent[ri]
        intra_clusters[ri].append(i)
        gi = i
        while global_parent[gi] != gi:
            global_parent[gi] = global_parent[global_parent[gi]]
            gi = global_parent[gi]
        global_clusters[gi].append(i)

    for comp in intra_clusters.values():
        if len(comp) > 1:
            keep_i = max(comp, key=lambda idx: (doc_records[idx]["quality_score"], doc_records[idx]["n_chars"], -idx))
            ds_key = doc_records[keep_i]["ds_name"]
            for idx in comp:
                if idx != keep_i:
                    intra_dup_doc_ids[ds_key].add(idx)

    for comp in global_clusters.values():
        keep_i = max(comp, key=lambda idx: (doc_records[idx]["quality_score"], doc_records[idx]["n_chars"], -idx))
        for idx in comp:
            doc_records[idx]["is_cluster_drop"] = (idx != keep_i)

    sample_cross_hits.sort(key=lambda x: -x[0])
    return intra_dup_doc_ids, cross_overlap_doc_ids, sample_cross_hits


def evaluate_reference_model_bpb_quantiles(
    ckpt_path,
    per_ds_docs,
    tokenizer,
    device,
    use_gemm,
    use_bf16,
    bpb_docs_per_dataset,
):
    """
    使用 batch_size=1, seq_len=T 的静态前向计算图逐篇计算真实单文档 bpb（短文档尾部 padding 置 -1 掩码，
    无跨文档拼接混叠），输出每个数据集精确的 P10 / P50 / P90 / P99 分位数与极端高 bpb 异常样本。
    """
    from tensor import Tensor
    from module import GPT2
    from runtime import Runtime
    import struct
    from gguf_checkpoint import _read_exact, _read_string, _read_value, load_gguf, read_gguf_metadata

    meta = read_gguf_metadata(str(ckpt_path))
    cfg = json.loads(meta.get("autograd.model_config", "{}"))
    T = int(cfg["sequence_len"])
    V = int(cfg["vocab_size"])
    n_layer = int(cfg["n_layer"])
    n_head = int(cfg["n_head"])
    C = int(cfg["n_embd"])
    if V != tokenizer.vocab_size:
        raise ValueError(f"参考模型词表大小 ({V}) 与当前分词器 ({tokenizer.vocab_size}) 不一致")

    gguf_tensors = set()
    with open(ckpt_path, "rb") as gf:
        gf.seek(4)
        _, t_cnt, m_cnt = struct.unpack("<IQQ", _read_exact(gf, 20))
        for _ in range(m_cnt):
            _read_string(gf)
            _read_value(gf, struct.unpack("<I", _read_exact(gf, 4))[0])
        for _ in range(t_cnt):
            t_name = _read_string(gf)
            n_dims = struct.unpack("<I", _read_exact(gf, 4))[0]
            _read_exact(gf, 8 * n_dims + 12)
            gguf_tensors.add(t_name)
    has_final_norm = "final_norm_weight" in gguf_tensors

    eff_gemm = use_gemm if device == "cuda" else ("fp16" if (device == "mps" and use_gemm == "fp8") else use_gemm)
    eff_bf16 = bool(use_bf16) if device == "cuda" else False

    Runtime._default_runtime = Runtime(device=device, use_gemm=eff_gemm, use_bf16=eff_bf16)
    runtime = Runtime.get_default()
    backend = runtime.backend

    model = GPT2(V, C, T, n_head, 1, n_layer, np.float32, device)
    if not has_final_norm and hasattr(model, "final_norm_weight"):
        model.final_norm_weight.requires_grad = False
    for param in model.parameters():
        param.grad_dtype = "bf16" if runtime.use_bf16 else np.float32

    input_ids = Tensor((1, T), np.int32, device=device, requires_grad=False, init_val=None)
    labels = Tensor((1, T), np.int32, device=device, requires_grad=False, init_val=None)
    if has_final_norm:
        loss_tensor = model(input_ids, targets=labels)
    else:
        x = model.tok_emb(input_ids)
        for blk in model.blocks:
            x = blk(x, model.rope_cos, model.rope_sin, mode="train")
        loss_tensor = x.fused_linear_cross_entropy(model.lm_head.weight, labels)

    runtime.loss = loss_tensor
    runtime.build_topo(loss_tensor)
    runtime.bind_memory()
    runtime.is_compiled = True

    load_gguf(str(ckpt_path), model, backend, cfg)
    arch_tag = "含FinalRMSNorm" if has_final_norm else "旧版无FinalRMSNorm兼容图"
    print(
        f"[MODEL] 已加载参考模型 {ckpt_path.name} (step={meta.get('autograd.training_step')}, "
        f"d{n_layer}, T={T}, {arch_tag}, device={device})，开始测算单文档 bpb 分位数...",
        flush=True,
    )

    x_buf = np.empty((1, T), dtype=np.int32)
    y_buf = np.empty((1, T), dtype=np.int32)
    bpb_stats = {}

    for ds_name, doc_list in per_ds_docs.items():
        if not doc_list:
            continue
        chosen = select_evenly_spaced_files(doc_list, bpb_docs_per_dataset)
        doc_bpbs = []
        worst_samples = []
        for _, doc in chosen:
            toks = doc["tokens"]
            if len(toks) < 16:
                continue
            seq = [tokenizer.bos_id] + toks[:T]
            valid_len = len(seq) - 1
            x_buf.fill(tokenizer.bos_id)
            y_buf.fill(-1)
            x_buf[0, :valid_len] = seq[:-1]
            target_slice = np.asarray(seq[1:], dtype=np.int32)
            byte_counts = tokenizer.token_bytes[target_slice]
            total_bytes = int(byte_counts.sum())
            if total_bytes <= 0:
                continue
            target_masked = target_slice.copy()
            target_masked[byte_counts <= 0] = -1
            y_buf[0, :valid_len] = target_masked

            backend.copy_from_host(input_ids, x_buf)
            backend.copy_from_host(labels, y_buf)
            runtime.forward()
            backend.synchronize()

            # FusedLinearCrossEntropy 在所有后端均按 N = 1 * T 归一化，因此乘回 T 即得非掩码 token 的精确总 nats
            mean_nll = float(np.asarray(backend.copy_to_host(loss_tensor)).reshape(-1)[0])
            total_nats = mean_nll * T
            bpb = total_nats / (math.log(2.0) * total_bytes)
            if math.isfinite(bpb):
                doc["bpb"] = bpb
                doc_bpbs.append(bpb)
                worst_samples.append((bpb, doc["shard"], doc["snippet"]))

        if doc_bpbs:
            arr = np.asarray(doc_bpbs, dtype=np.float64)
            p10, p50, p90, p99 = np.percentile(arr, [10, 50, 90, 99])
            worst_samples.sort(key=lambda x: -x[0])
            bpb_stats[ds_name] = {
                "count": len(doc_bpbs),
                "mean": float(arr.mean()),
                "p10": float(p10),
                "p50": float(p50),
                "p90": float(p90),
                "p99": float(p99),
                "worst": worst_samples[:2],
            }
    return bpb_stats


def clean_snippet(text, max_len=110):
    s = " ".join(text[:400].split())
    return (s[:max_len] + "...") if len(s) > max_len else s


def main():
    t_all = time.perf_counter()
    args = parse_args()
    data_root = Path(args.data_dir).expanduser().resolve()
    if not data_root.is_dir():
        raise FileNotFoundError(f"数据集根目录不存在: {data_root}")

    tokenizer = AuditTokenizer(args.tokenizer_dir)
    total_cfg_w = sum(DEFAULT_DATASET_WEIGHTS.values()) or 1.0

    # 1. 对齐配置表与磁盘目录
    target_names = list(DEFAULT_DATASET_WEIGHTS.keys())
    disk_subdirs = sorted(p.name for p in data_root.iterdir() if p.is_dir() and not p.name.startswith("."))
    unlisted_dirs = [d for d in disk_subdirs if d not in DEFAULT_DATASET_WEIGHTS]
    if args.include_unlisted:
        target_names.extend(unlisted_dirs)

    issues = []  # (severity: "FAIL"|"WARN"|"INFO", ds_name, title, detail, fix)
    if unlisted_dirs and not args.include_unlisted:
        issues.append((
            "INFO",
            ",".join(unlisted_dirs[:4]) + ("..." if len(unlisted_dirs) > 4 else ""),
            "磁盘存在未列入权重表的残留目录",
            f"共发现 {len(unlisted_dirs)} 个未配置子目录: {unlisted_dirs}（当前代码已自动跳过，不参与训练）",
            "若确认废弃可执行 rm -rf 清理以释放云盘空间；若需一并体检请加 --include-unlisted",
        ))

    print(
        f"[INIT] 数据根目录: {data_root} | 待检数据集: {len(target_names)} 个 | "
        f"单集抽样上限: train={args.docs_per_dataset} 篇, val={args.val_docs_per_dataset} 篇",
        flush=True,
    )

    ds_summaries = {}
    per_ds_train_docs = {}
    global_doc_records = []

    for idx, ds_name in enumerate(target_names, 1):
        ds_dir = data_root / ds_name
        raw_w = DEFAULT_DATASET_WEIGHTS.get(ds_name, 0.0)
        norm_w_pct = 100.0 * raw_w / total_cfg_w if raw_w > 0 else 0.0
        is_code_sym = ds_name in CODE_OR_SYMBOLIC_DATASETS

        if not ds_dir.is_dir():
            print(f"[MISS {idx:02d}/{len(target_names):02d}] {ds_name:<38} -> 目录不存在!", flush=True)
            issues.append((
                "FAIL",
                ds_name,
                "配置表中的数据集目录缺失",
                f"DEFAULT_DATASET_WEIGHTS 配置了权重 {raw_w} ({norm_w_pct:.1f}%)，但磁盘未找到 {ds_dir}",
                "运行 scripts/download_dataset.py 补齐下载，或从 DEFAULT_DATASET_WEIGHTS 中移除该项",
            ))
            continue

        t0 = time.perf_counter()
        try:
            train_docs, tr_io = sample_dataset_split(
                ds_dir=ds_dir,
                split="train",
                target_docs=args.docs_per_dataset,
                max_shards=args.max_shards_per_dataset,
                max_raw_rows_per_shard=args.max_raw_rows_per_shard,
            )
            val_max_shards = args.max_shards_per_dataset if tr_io["use_row_split"] else min(2, args.max_shards_per_dataset)
            val_docs, va_io = sample_dataset_split(
                ds_dir=ds_dir,
                split="val",
                target_docs=args.val_docs_per_dataset,
                max_shards=val_max_shards,
                max_raw_rows_per_shard=args.max_raw_rows_per_shard,
            )
        except Exception as exc:
            print(f"[ERR  {idx:02d}/{len(target_names):02d}] {ds_name:<38} -> 读取异常: {exc}", flush=True)
            issues.append((
                "FAIL",
                ds_name,
                "数据集文件损坏或无可用数据文件",
                f"读取分片抛出异常: {exc}",
                "删除该目录残损文件并重新运行 scripts/download_dataset.py",
            ))
            continue

        # 批量分词并分析每篇训练样本
        tr_texts = [d["text"][:32768] for d in train_docs]
        tr_tokens_list = tokenizer.encode_batch(tr_texts, num_threads=4) if tr_texts else []

        analyzed_train = []
        for d, toks in zip(train_docs, tr_tokens_list):
            metrics = analyze_single_document(d["text"], toks, is_code_sym)
            snip = clean_snippet(d["text"])
            rec = {
                "ds_name": ds_name,
                "shard": d["shard"],
                "tokens": toks,
                "snippet": snip,
                **metrics,
            }
            analyzed_train.append(rec)
            global_doc_records.append(rec)

        per_ds_train_docs[ds_name] = analyzed_train

        # Val 13-gram 集合用于检测 Train -> Val 污染泄漏（步长=1 密集对齐）
        val_13grams = set()
        for vd in val_docs:
            v_words = [w for w in WORD_RE.findall(vd["text"][:32768].lower()) if w[0].isalnum()][:2048]
            if len(v_words) >= 13:
                for w in set(v_words):
                    if w not in _WORD_HASH_CACHE:
                        _WORD_HASH_CACHE[w] = int.from_bytes(hashlib.blake2b(w.encode("utf-8"), digest_size=8).digest(), "little")
                vw = np.fromiter((_WORD_HASH_CACHE[w] for w in v_words), dtype=np.uint64, count=len(v_words))
                with np.errstate(over="ignore"):
                    vh13 = np.zeros(vw.size - 12, dtype=np.uint64)
                    for k in range(13):
                        vh13 = vh13 * _SM_C0 + vw[k:vw.size - 12 + k]
                val_13grams.update(map(int, vh13))

        val_leaked_docs = 0
        if val_13grams and analyzed_train:
            train_g13_freq = Counter()
            for rec in analyzed_train:
                train_g13_freq.update(rec["grams13"])
            ubiq_cutoff = max(3, math.ceil(0.015 * len(analyzed_train)))
            effective_val_13grams = {g for g in val_13grams if train_g13_freq[g] < ubiq_cutoff}
            for rec in analyzed_train:
                if rec["grams13"] and len(rec["grams13"] & effective_val_13grams) >= 4:
                    val_leaked_docs += 1
        val_leak_rate = (val_leaked_docs / len(analyzed_train)) if analyzed_train else 0.0

        n_tr = len(analyzed_train)
        if n_tr > 0:
            bpts = np.asarray([r["bpt"] for r in analyzed_train], dtype=np.float64)
            bpt_p10, bpt_p50 = float(np.percentile(bpts, 10)), float(np.percentile(bpts, 50))
            entropy_p50 = float(np.median([r["char_entropy"] for r in analyzed_train]))
            mean_wlen = float(np.mean([r["mean_word_len"] for r in analyzed_train]))
            stop_mean = float(np.mean([r["stop_density"] for r in analyzed_train]))
            non_en_rate = sum(1 for r in analyzed_train if r["is_non_english"]) / n_tr
            mojibake_rate = sum(1 for r in analyzed_train if "unicode_mojibake" in r["garble_reasons"]) / n_tr
            garble_rate = sum(1 for r in analyzed_train if r["is_garbled"]) / n_tr
            dup5_mean = float(np.mean([r["dup_5gram_frac"] for r in analyzed_train]))
            dup_para_mean = float(np.mean([r["dup_para_frac"] for r in analyzed_train]))
            top_ngram_mean = float(np.mean([r["top_ngram_frac"] for r in analyzed_train]))
            high_rep_rate = sum(1 for r in analyzed_train if r["is_high_rep"]) / n_tr

            span_doc_freq = Counter()
            span_preview = {}
            for r in analyzed_train:
                for h_key, prev_txt in r["boilerplate_spans"].items():
                    span_doc_freq[h_key] += 1
                    span_preview.setdefault(h_key, prev_txt)
            bp_min_docs = max(5, math.ceil(0.05 * n_tr))
            hot_spans = {h_key for h_key, cnt in span_doc_freq.items() if cnt >= bp_min_docs}
            if hot_spans:
                boilerplate_rate = sum(
                    1 for r in analyzed_train if any(h_key in hot_spans for h_key in r["boilerplate_spans"])
                ) / n_tr
                top_h = max(hot_spans, key=lambda h_key: span_doc_freq[h_key])
                top_boilerplate = f"{span_preview[top_h]} (命中 {span_doc_freq[top_h]}/{n_tr} 篇)"
            else:
                boilerplate_rate = 0.0
                top_boilerplate = ""
        else:
            bpt_p10 = bpt_p50 = entropy_p50 = mean_wlen = stop_mean = 0.0
            non_en_rate = mojibake_rate = garble_rate = dup5_mean = dup_para_mean = top_ngram_mean = 0.0
            high_rep_rate = boilerplate_rate = 0.0
            top_boilerplate = ""

        ds_summaries[ds_name] = {
            "weight_pct": norm_w_pct,
            "is_code_sym": is_code_sym,
            "train_io": tr_io,
            "val_io": va_io,
            "n_train": n_tr,
            "n_val": len(val_docs),
            "bpt_p10": bpt_p10,
            "bpt_p50": bpt_p50,
            "entropy_p50": entropy_p50,
            "mean_word_len": mean_wlen,
            "stop_density_mean": stop_mean,
            "non_en_rate": non_en_rate,
            "mojibake_rate": mojibake_rate,
            "garble_rate": garble_rate,
            "dup5_mean": dup5_mean,
            "dup_para_mean": dup_para_mean,
            "top_ngram_mean": top_ngram_mean,
            "high_rep_rate": high_rep_rate,
            "boilerplate_rate": boilerplate_rate,
            "top_boilerplate": top_boilerplate,
            "val_leak_rate": val_leak_rate,
            "intra_dup_rate": 0.0,
            "global_cluster_drop_rate": 0.0,
            "top_cross_ds": "-",
            "top_cross_rate": 0.0,
            "status": "PASS",
        }

        print(
            f"[SCAN {idx:02d}/{len(target_names):02d}] {ds_name:<38} -> "
            f"train={n_tr:3d} (留存 {tr_io['keep_rate'] * 100:5.1f}%), val={len(val_docs):2d}, "
            f"B/tok={bpt_p50:4.2f}, H={entropy_p50:4.2f}, 乱码={garble_rate * 100:4.1f}%, "
            f"内重={dup5_mean * 100:4.1f}%, 套话={boilerplate_rate * 100:4.1f}% ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

    # 2. 全局库内与跨库 MinHash LSH 重叠审计
    t_mh = time.perf_counter()
    intra_dups, cross_overlaps, sample_cross_hits = compute_minhash_lsh_overlaps(
        global_doc_records, args.jaccard_threshold
    )
    cross_pair_rows = []
    seen_undirected = set()

    for ds_name, summary in ds_summaries.items():
        n_tr = max(1, summary["n_train"])
        summary["intra_dup_rate"] = len(intra_dups.get(ds_name, set())) / n_tr
        summary["global_cluster_drop_rate"] = (
            sum(1 for r in per_ds_train_docs.get(ds_name, []) if r.get("is_cluster_drop")) / n_tr
        )
        best_other = "-"
        best_rate = 0.0
        for (src_a, src_b), matched_ids in cross_overlaps.items():
            if src_a != ds_name:
                continue
            rate_a = len(matched_ids) / n_tr
            if rate_a > best_rate:
                best_rate = rate_a
                best_other = src_b
            pair_key = tuple(sorted((src_a, src_b)))
            if pair_key not in seen_undirected:
                seen_undirected.add(pair_key)
                n_b = max(1, ds_summaries[src_b]["n_train"])
                rate_b = len(cross_overlaps.get((src_b, src_a), set())) / n_b
                cross_pair_rows.append((max(rate_a, rate_b), src_a, rate_a, src_b, rate_b))
        summary["top_cross_ds"] = best_other
        summary["top_cross_rate"] = best_rate

    cross_pair_rows.sort(key=lambda x: -x[0])
    print(f"[DEDUP] 全局 5-gram MinHash LSH 跨库查重完成 ({len(global_doc_records):,} 篇, {time.perf_counter() - t_mh:.2f}s)", flush=True)

    # 3. 参考模型单文档 bpb 分位数探针
    bpb_stats = {}
    ref_ckpt = None if args.no_model else auto_discover_ref_ckpt(args.ref_ckpt, ROOT_DIR.parent)
    if ref_ckpt is not None:
        t_bpb = time.perf_counter()
        try:
            bpb_stats = evaluate_reference_model_bpb_quantiles(
                ckpt_path=ref_ckpt,
                per_ds_docs=per_ds_train_docs,
                tokenizer=tokenizer,
                device=args.device_type,
                use_gemm=args.use_gemm,
                use_bf16=args.use_bf16,
                bpb_docs_per_dataset=args.bpb_docs_per_dataset,
            )
            print(f"[MODEL] 参考模型 bpb 分位数测算完成 ({time.perf_counter() - t_bpb:.1f}s)\n", flush=True)
        except Exception as exc:
            bpb_stats = {}
            print(f"[MODEL-SKIP] 参考模型加载或推理跳过 ({exc})，继续输出全量文本与 MinHash 体检报告。\n", flush=True)
    else:
        print("[MODEL] 未启用或未找到参考 GGUF 模型，本次跳过 bpb 分位数探针（可用 --ref-ckpt 指定）。\n", flush=True)

    # 4. 逐数据集判定门禁并生成结构化问题清单
    for ds_name, s in ds_summaries.items():
        tr_io = s["train_io"]
        docs = per_ds_train_docs.get(ds_name, [])
        ds_level = "PASS"

        def escalate(lv):
            nonlocal ds_level
            order = {"PASS": 0, "INFO": 1, "WARN": 2, "FAIL": 3}
            if order[lv] > order[ds_level]:
                ds_level = lv

        if s["n_train"] == 0:
            escalate("FAIL")
            issues.append((
                "FAIL", ds_name, "训练集抽样有效样本为 0",
                f"扫描 {tr_io['raw_scanned']} 条原始记录后无任何有效样本通过 _extract_record_text 过滤",
                "检查列名/过滤条件是否与数据格式匹配，或在 download_dataset.py 中离线重筛",
            ))
            s["status"] = ds_level
            continue

        if tr_io["zero_byte_files"] > 0 or tr_io["empty_sampled_shards"]:
            lv = "FAIL" if len(tr_io["empty_sampled_shards"]) >= 2 else "WARN"
            escalate(lv)
            issues.append((
                lv, ds_name, "存在 0 字节文件或过滤后无有效样本的空分片（云盘卡顿隐患）",
                f"0字节文件={tr_io['zero_byte_files']} 个，抽样命中的空有效分片={tr_io['empty_sampled_shards']}",
                "将该仓库加入 download_dataset.py 的 OFFLINE_FILTER_REPOS，删除原目录后重下以物理剔除空分片",
            ))

        if tr_io["keep_rate"] < 0.10:
            escalate("WARN")
            issues.append((
                "WARN", ds_name, "在线过滤留存率过低，浪费磁盘空间与训练期 I/O 带宽",
                f"原始记录扫描 {tr_io['raw_scanned']:,} 条仅保留 {tr_io['raw_kept']:,} 条 (留存率 {tr_io['keep_rate'] * 100:.2f}%)",
                "建议移入 download_dataset.py 的 OFFLINE_FILTER_REPOS 在下载阶段离线过滤落盘",
            ))

        if s["n_val"] == 0:
            escalate("WARN")
            issues.append((
                "WARN", ds_name, "验证集 (val) 分片有效样本为 0，训练期验证指标未覆盖该域",
                f"val 分片扫描 {s['val_io']['raw_scanned']:,} 条后有效样本为 0（常见于末尾分片恰好不含目标子集或样本过少被 &63 跳过）",
                "离线过滤剔除空分片，或对小体量单文件数据集检查 ROW_SPLIT_DATASETS 采样步长",
            ))

        min_bpt = 2.20 if s["is_code_sym"] else 3.00
        if s["bpt_p10"] < min_bpt or s["bpt_p50"] > 6.00:
            lv = "FAIL" if s["bpt_p10"] < 1.90 else "WARN"
            escalate(lv)
            bad_bpt = sorted(docs, key=lambda r: r["bpt"])[0]
            issues.append((
                lv, ds_name, "分词压缩率 (Bytes/Token) 异常（疑似非英语字节回退或异常符号串）",
                f"Bytes/Tok P10={s['bpt_p10']:.2f}, P50={s['bpt_p50']:.2f} (正常阈值 P10 >= {min_bpt:.2f}) | 最差样本({bad_bpt['shard']}): {bad_bpt['snippet']}",
                "增加语种/ASCII占比过滤与异常字符清洗，或剔除该脏数据源",
            ))

        if s["non_en_rate"] >= 0.05:
            lv = "FAIL" if s["non_en_rate"] >= 0.15 else "WARN"
            escalate(lv)
            non_en_ex = next((r for r in docs if r["is_non_english"]), docs[0])
            issues.append((
                lv, ds_name, "混入显著比例的非英语文档",
                f"非英语文档占比约 {s['non_en_rate'] * 100:.1f}% ({sum(1 for r in docs if r['is_non_english'])}/{s['n_train']}) | 示例({non_en_ex['shard']}): {non_en_ex['snippet']}",
                "在离线下载过滤中强制校验 metadata.language == 'en' 并叠加英文常用虚词密度门禁",
            ))

        if s["garble_rate"] >= 0.08 or s["mojibake_rate"] >= 0.03:
            lv = "FAIL" if (s["garble_rate"] >= 0.20 or s["mojibake_rate"] >= 0.10) else "WARN"
            escalate(lv)
            garb_ex = next((r for r in docs if r["is_garbled"]), docs[0])
            issues.append((
                lv, ds_name, "字符熵、词法句法比例或版式乱码异常偏高",
                f"异常率={s['garble_rate'] * 100:.1f}%, 编码异常率={s['mojibake_rate'] * 100:.1f}%, 字符熵P50={s['entropy_p50']:.2f} "
                f"(原因={garb_ex['garble_reasons']}) | 示例({garb_ex['shard']}): {garb_ex['snippet']}",
                "按字符熵 [2.5, 5.75]、词长 [2.2, 13]、标点比 <=0.35、大写比 <=0.35、省略号密度 <=30/千词 做离线清洗",
            ))

        if s["high_rep_rate"] >= 0.10 or s["dup5_mean"] >= 0.18:
            lv = "FAIL" if s["high_rep_rate"] >= 0.25 else "WARN"
            escalate(lv)
            rep_ex = max(docs, key=lambda r: max(r["dup_5gram_frac"], r["dup_para_frac"], r["top_ngram_frac"]))
            issues.append((
                lv, ds_name, "文档内部局部复读率偏高（段落复读或 Top 2~5-gram 死循环）",
                f"5-gram内重={s['dup5_mean'] * 100:.1f}%, 段落内重={s['dup_para_mean'] * 100:.1f}%, Top2~4g={s['top_ngram_mean'] * 100:.1f}%, "
                f"高复读占比={s['high_rep_rate'] * 100:.1f}% | 样本({rep_ex['shard']}): {rep_ex['snippet']}",
                "离线过滤剔除 Top 2/3/4-gram 字符占比超 20%/18%/16%、段落/行内重超 30% 或 5-gram 内重超 25% 的文档",
            ))

        if s["intra_dup_rate"] >= 0.05:
            lv = "FAIL" if s["intra_dup_rate"] >= 0.15 else "WARN"
            escalate(lv)
            issues.append((
                lv, ds_name, "数据集内部存在近似重复簇冗余文档（MinHash+LSH 簇内按最高质量分择优后待剔除）",
                f"库内近似重复簇冗余淘汰率={s['intra_dup_rate'] * 100:.1f}% (Jaccard >= {args.jaccard_threshold:.2f})",
                "在离线下载脚本中执行 MinHash+LSH 连通分量建簇，每簇仅保留 quality_score 最高的一篇",
            ))

        bp_warn = 0.30 if s["is_code_sym"] else 0.12
        if s["boilerplate_rate"] >= bp_warn:
            lv = "FAIL" if s["boilerplate_rate"] >= (0.60 if s["is_code_sym"] else 0.35) else "WARN"
            escalate(lv)
            issues.append((
                lv, ds_name, "检出跨文档高频重复段落或页脚免责声明/版权模板套话",
                f"约 {s['boilerplate_rate'] * 100:.1f}% 的文档命中跨篇重复首尾套话 | 最高频模板: {s['top_boilerplate']}",
                "在 text_dataset.py (_extract_record_text) 或 download_dataset.py 中用滚动哈希或正则剥离上述首尾固定套话",
            ))

        if s["top_cross_rate"] >= 0.03:
            lv = "WARN" if s["top_cross_rate"] < 0.12 else "FAIL"
            escalate(lv)
            issues.append((
                lv, ds_name, f"与数据集 {s['top_cross_ds']} 存在跨库内容重叠",
                f"本集约 {s['top_cross_rate'] * 100:.1f}% 的抽样文档与 {s['top_cross_ds']} 近似重复 "
                f"(Jaccard >= {args.jaccard_threshold:.2f}，全局簇按最高质量分择优后本集总待淘汰率={s['global_cluster_drop_rate'] * 100:.1f}%)",
                "按解析质量保留单一权威源，或在次要源中通过 id/domain/MinHash 剔除重叠子集",
            ))

        if s["val_leak_rate"] >= 0.04:
            lv = "FAIL" if s["val_leak_rate"] >= 0.12 else "WARN"
            escalate(lv)
            issues.append((
                lv, ds_name, "训练集与验证集存在 13-gram 文本泄漏（导致 Validation bpb 虚低失真）",
                f"抽样训练文档中有 {s['val_leak_rate'] * 100:.1f}% 与 val 分片命中相同 13-gram 段落",
                "先按文档去重后再切分 train/val，或在离线处理时对 val 做 13-gram 去污染",
            ))

        if ds_name in bpb_stats:
            bs = bpb_stats[ds_name]
            if bs["p50"] > 1.75 or bs["p90"] > 2.25:
                lv = "FAIL" if (bs["p50"] > 2.00 or bs["p90"] > 2.60) else "WARN"
                escalate(lv)
                w_bpb, w_shard, w_snip = bs["worst"][0]
                issues.append((
                    lv, ds_name, "参考模型 bpb 分位数异常偏高（高熵噪声/外语/OCR 损坏实锤）",
                    f"bpb P50={bs['p50']:.4f}, P90={bs['p90']:.4f}, P99={bs['p99']:.4f} | 最高 bpb 样本({w_bpb:.3f}, {w_shard}): {w_snip}",
                    "整库剔除或针对上述极端高 bpb 样本特征做离线清洗",
                ))
            elif (not s["is_code_sym"]) and bs["p10"] < 0.18:
                escalate("INFO")
                issues.append((
                    "INFO", ds_name, "参考模型 P10 bpb 极低（可能含固定许可证头或高频样板前缀）",
                    f"bpb P10={bs['p10']:.4f}, P50={bs['p50']:.4f}",
                    "抽检低 bpb 样本确认是否为公版书声明头（如 Gutenberg 页头页尾）并按需裁剪",
                ))

        s["status"] = ds_level

    # 5. 打印总表 1：分词压缩率、版式乱码与重复率总表
    h1 = (
        f"{'数据集名称':<38} | {'权重':>5} | {'留存率':>6} | {'Val数':>5} | "
        f"{'B/Tok':>5} | {'非英%':>5} | {'乱码%':>5} | {'5g内重':>6} | {'库内重':>6} | {'状态'}"
    )
    sep1 = "=" * len(h1)
    print(sep1)
    print("[表 1/3] 分片健康度、分词压缩率、版式乱码率与内部重复率体检表")
    print("-" * len(h1))
    print(h1)
    print("-" * len(h1))
    for ds_name in target_names:
        if ds_name not in ds_summaries:
            continue
        s = ds_summaries[ds_name]
        print(
            f"{ds_name:<38} | {s['weight_pct']:4.1f}% | {s['train_io']['keep_rate'] * 100:5.1f}% | "
            f"{s['n_val']:5d} | {s['bpt_p50']:5.2f} | {s['non_en_rate'] * 100:4.1f}% | "
            f"{s['garble_rate'] * 100:4.1f}% | {s['dup5_mean'] * 100:5.1f}% | "
            f"{s['intra_dup_rate'] * 100:5.1f}% | {s['status']}"
        )
    print(sep1 + "\n")

    # 6. 打印总表 2：参考模型 bpb 分位数与跨库/验证集泄漏表
    h2 = (
        f"{'数据集名称':<38} | {'bpb P10':>8} | {'bpb P50':>8} | {'bpb P90':>8} | {'bpb P99':>8} | "
        f"{'Val泄漏':>7} | {'最大跨库重叠源 (比例)'}"
    )
    sep2 = "=" * max(len(h2) + 18, 108)
    print(sep2)
    print("[表 2/3] 参考模型单文档 bpb 分位数与跨库/验证集重叠表")
    print("-" * len(sep2))
    print(h2)
    print("-" * len(sep2))
    for ds_name in target_names:
        if ds_name not in ds_summaries:
            continue
        s = ds_summaries[ds_name]
        bs = bpb_stats.get(ds_name)
        cross_str = (
            f"{s['top_cross_ds']} ({s['top_cross_rate'] * 100:.1f}%)"
            if s["top_cross_rate"] > 0
            else "-"
        )
        if bs:
            print(
                f"{ds_name:<38} | {bs['p10']:8.4f} | {bs['p50']:8.4f} | {bs['p90']:8.4f} | {bs['p99']:8.4f} | "
                f"{s['val_leak_rate'] * 100:6.1f}% | {cross_str}"
            )
        else:
            print(
                f"{ds_name:<38} | {'N/A':>8} | {'N/A':>8} | {'N/A':>8} | {'N/A':>8} | "
                f"{s['val_leak_rate'] * 100:6.1f}% | {cross_str}"
            )
    print(sep2 + "\n")

    # 7. 打印跨库重叠矩阵 Top 清单
    print("[表 3/3] 跨库 5-gram MinHash 近似重复检测结果")
    if not cross_pair_rows:
        print(f"  未检出任何跨库近似重复样本对 (Jaccard >= {args.jaccard_threshold:.2f})。\n")
    else:
        for _, ds_a, rate_a, ds_b, rate_b in cross_pair_rows[:15]:
            print(
                f"  - {ds_a} <-> {ds_b} : "
                f"{ds_a} 中有 {rate_a * 100:.1f}% 重叠 | {ds_b} 中有 {rate_b * 100:.1f}% 重叠"
            )
        if sample_cross_hits:
            print("  [跨库撞车样本对照示例]:")
            for jac, ds_a, snip_a, ds_b, snip_b in sample_cross_hits[:3]:
                print(f"    * Jaccard={jac:.2f} | [{ds_a}] {snip_a}")
                print(f"                   | [{ds_b}] {snip_b}")
        print()

    # 8. 打印按严重级别排序的问题清单
    sev_rank = {"FAIL": 0, "WARN": 1, "INFO": 2}
    issues.sort(key=lambda x: (sev_rank.get(x[0], 9), x[1]))

    n_fail = sum(1 for x in issues if x[0] == "FAIL")
    n_warn = sum(1 for x in issues if x[0] == "WARN")
    n_info = sum(1 for x in issues if x[0] == "INFO")

    print("=" * 108)
    print(f"[自动诊断问题清单] 共检出 {len(issues)} 项 (阻断级 FAIL={n_fail}, 警告级 WARN={n_warn}, 提示级 INFO={n_info})")
    print("=" * 108)
    if not issues:
        print("  全部数据集均通过所有质检门禁，可直接启动正式预训练！")
    else:
        for i, (sev, ds_name, title, detail, fix) in enumerate(issues, 1):
            print(f"{i:02d}. [{sev}] {ds_name} — {title}")
            print(f"    实测详情: {detail}")
            print(f"    修复建议: {fix}")
    print("=" * 108)
    print(f"[DONE] 全量只读质检完成，总耗时 {time.perf_counter() - t_all:.1f}s", flush=True)

    if args.json_out:
        out_p = Path(args.json_out).expanduser().resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "datasets": ds_summaries,
            "bpb_quantiles": bpb_stats,
            "cross_dataset_overlaps": [
                {"dataset_a": a, "rate_a": ra, "dataset_b": b, "rate_b": rb}
                for _, a, ra, b, rb in cross_pair_rows
            ],
            "issues": [
                {"severity": sev, "dataset": ds, "title": ti, "detail": de, "fix": fx}
                for sev, ds, ti, de, fx in issues
            ],
        }
        out_p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[JSON] 已导出完整质检报告至: {out_p}", flush=True)


if __name__ == "__main__":
    main()