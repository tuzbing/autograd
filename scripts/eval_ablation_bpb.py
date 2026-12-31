#!/usr/bin/env python3
"""
只读分域评测脚本：加载 V1 (v1_base21) 与 V2 (v2_expanded) 的 model_020000.gguf，
在全部 26 个预训练数据集的 val 分片上逐一计算并打印分项 Validation bpb 对比表。

默认零写盘（纯只读评测）；无论将脚本放在 autograd/ 还是 autograd/scripts/ 下均可直接运行：
  !python /content/drive/MyDrive/colab_workspace/autograd/scripts/eval_ablation_bpb.py
"""

import argparse
import json
import math
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent
if not (ROOT_DIR / "train_gpt2.py").exists() and (ROOT_DIR.parent / "train_gpt2.py").exists():
    ROOT_DIR = ROOT_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from tensor import Tensor
from module import GPT2
from runtime import Runtime
from gguf_checkpoint import load_gguf, read_gguf_metadata
from text_dataset import (
    DEFAULT_DATASET_WEIGHTS,
    V2_EXTRA_DATASETS,
    universal_bestfit_dataloader,
)

DOMAIN_GROUPS = [
    (
        "数学与形式证明",
        [
            "OpenMathReasoning",
            "hendrycks_math",
            "gsm8k",
            "proofwiki-math",
            "olympiad-books-open-source",
        ],
    ),
    (
        "代码与工程协议",
        [
            "stackv2_edu_filtered",
            "OpenCodeReasoning",
            "Telco-Common-Corpus",
            "python_enhancement_proposals_filtered",
        ],
    ),
    (
        "科学教材、论文与通用推理",
        [
            "libretexts_filtered",
            "arxiv_papers_filtered",
            "natural_reasoning",
            "OpenThoughts-114k",
            "dolmino-mix-1124",
        ],
    ),
    (
        "哲学逻辑、法律判例与政策",
        [
            "philpapers-2023-10-28",
            "stanford-encyclopedia-philosophy",
            "caselaw_access_project_filtered",
            "us-crs-research-papers",
        ],
    ),
    (
        "古典文学、人文与新闻",
        [
            "project_gutenberg_filtered",
            "cnn_dailymail",
            "public_domain_review_filtered",
        ],
    ),
    (
        "V2 新增跨学科因果推理 (5集)",
        [
            "doab_filtered",
            "pubmed_filtered",
            "stackexchange_filtered",
            "uk_hansard_filtered",
            "regulations_filtered",
        ],
    ),
]


class EvalTokenizer:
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
    p = argparse.ArgumentParser(description="只读分项评测 V1 vs V2 GGUF 模型在 26 个数据集上的 Validation bpb")
    p.add_argument(
        "--v1-ckpt",
        type=str,
        default=str(default_ws / "checkpoint/gpt2_d18_v1_base21/model_020000.gguf"),
        help="第一版 V1 GGUF 模型路径",
    )
    p.add_argument(
        "--v2-ckpt",
        type=str,
        default=str(default_ws / "checkpoint/gpt2_d18_v2_expanded/model_020000.gguf"),
        help="第二版 V2 GGUF 模型路径",
    )
    p.add_argument(
        "--data-dir",
        type=str,
        default=str(default_ws / "datasets"),
        help="包含全部 26 个数据集子目录的根目录",
    )
    p.add_argument(
        "--tokenizer-dir",
        type=str,
        default=str(default_ws / "tokenizer"),
        help="包含 tokenizer.pkl 的目录",
    )
    p.add_argument("--device-type", choices=["cuda", "mps", "cpu"], default="cuda")
    p.add_argument("--use-gemm", choices=["fp32", "fp16", "fp8"], default="fp8")
    p.add_argument("--use-bf16", type=int, choices=[0, 1], default=1)
    p.add_argument("--device-batch-size", type=int, default=16)
    p.add_argument(
        "--tokens-per-dataset",
        type=int,
        default=131072,
        help="每个数据集采样的最大验证 token 数（默认 131072 = 4×16×2048，26 集合计约 3.4M tokens）",
    )
    p.add_argument("--parquet-batch-size", type=int, default=128)
    p.add_argument(
        "--csv-out",
        type=str,
        default=None,
        help="可选导出 CSV 路径（默认不写任何文件，保持纯只读评测）",
    )
    return p.parse_args()


def collect_val_batches_for_dataset(ds_dir, tokenizer, batch_size, seq_len, max_batches, parquet_batch_size):
    """为单个数据集收集固定种子的 val 分片批次（严格单遍只读 val，绝不混入 train 数据或跨模型重复读盘）。"""
    batches = []
    note = ""
    loader = universal_bestfit_dataloader(
        data_spec=str(ds_dir),
        tokenizer=tokenizer,
        batch_size=batch_size,
        sequence_len=seq_len,
        split="val",
        parquet_batch_size=parquet_batch_size,
        buffer_size=4,
        seed=42,
        max_epochs=1,
    )
    try:
        for _ in range(max_batches):
            try:
                x_v, y_v, _ = next(loader)
            except StopIteration:
                break
            byte_counts = tokenizer.token_bytes[y_v]
            masked_y = y_v.copy()
            masked_y[byte_counts <= 0] = -1
            batches.append((x_v, masked_y, int(byte_counts.sum())))
    finally:
        if hasattr(loader, "close"):
            loader.close()

    if not batches:
        note = "val末尾分片不含目标过滤子集样本(与训练期固定验证集一致，跳过)"
    return batches, note


def eval_cached_batches(runtime, backend, input_ids, labels, loss_tensor, batches, tokens_per_batch):
    total_nats = 0.0
    total_bytes = 0
    for x_val, masked_targets, batch_bytes in batches:
        backend.copy_from_host(input_ids, x_val)
        backend.copy_from_host(labels, masked_targets)
        runtime.forward()
        backend.synchronize()
        mean_nll = float(np.asarray(backend.copy_to_host(loss_tensor)).reshape(-1)[0])
        total_nats += mean_nll * tokens_per_batch
        total_bytes += batch_bytes
    if total_bytes <= 0:
        return float("nan"), 0
    return total_nats / (math.log(2.0) * total_bytes), len(batches) * tokens_per_batch


def weighted_avg(rows, names, key):
    num = 0.0
    den = 0.0
    for name in names:
        r = rows.get(name)
        if r is None or not math.isfinite(r[key]):
            continue
        w = DEFAULT_DATASET_WEIGHTS.get(name, 0.0)
        num += w * r[key]
        den += w
    return (num / den) if den > 0 else float("nan")


def main():
    args = parse_args()
    v1_path = Path(args.v1_ckpt).expanduser().resolve()
    v2_path = Path(args.v2_ckpt).expanduser().resolve()
    data_root = Path(args.data_dir).expanduser().resolve()

    for label, p in (("V1 模型", v1_path), ("V2 模型", v2_path), ("数据集目录", data_root)):
        if not p.exists():
            raise FileNotFoundError(f"{label}路径不存在: {p}")

    meta_v1 = read_gguf_metadata(str(v1_path))
    meta_v2 = read_gguf_metadata(str(v2_path))
    cfg_v1 = json.loads(meta_v1.get("autograd.model_config", "{}"))
    cfg_v2 = json.loads(meta_v2.get("autograd.model_config", "{}"))
    if cfg_v1 != cfg_v2:
        raise ValueError(f"两版 GGUF 模型结构配置不一致: V1={cfg_v1} vs V2={cfg_v2}")

    tokenizer = EvalTokenizer(args.tokenizer_dir)
    T = int(cfg_v1["sequence_len"])
    V = int(cfg_v1["vocab_size"])
    n_layer = int(cfg_v1["n_layer"])
    n_head = int(cfg_v1["n_head"])
    C = int(cfg_v1["n_embd"])
    B = int(args.device_batch_size)
    tokens_per_batch = B * T
    max_batches = max(1, args.tokens_per_dataset // tokens_per_batch)

    print(
        f"[INIT] 模型配置: n_layer={n_layer}, C={C}, n_head={n_head}, T={T}, V={V} | "
        f"V1 step={meta_v1.get('autograd.training_step')} vs V2 step={meta_v2.get('autograd.training_step')}",
        flush=True,
    )
    print(
        f"[INIT] 单数据集采样上限: {max_batches} batch × ({B}×{T}) = {max_batches * tokens_per_batch:,} tokens",
        flush=True,
    )

    ordered_datasets = [ds for _, group_list in DOMAIN_GROUPS for ds in group_list]
    cached_val = {}
    notes = {}
    t_io = time.perf_counter()
    for idx, ds_name in enumerate(ordered_datasets, 1):
        ds_dir = data_root / ds_name
        if not ds_dir.is_dir():
            print(f"[SKIP] ({idx:02d}/26) 未找到目录: {ds_dir}", flush=True)
            continue
        t0 = time.perf_counter()
        batches, note = collect_val_batches_for_dataset(
            ds_dir=ds_dir,
            tokenizer=tokenizer,
            batch_size=B,
            seq_len=T,
            max_batches=max_batches,
            parquet_batch_size=args.parquet_batch_size,
        )
        cached_val[ds_name] = batches
        if note:
            notes[ds_name] = note
        tok_cnt = len(batches) * tokens_per_batch
        extra = f" [{note}]" if note else ""
        print(
            f"[DATA {idx:02d}/26] {ds_name:<38} -> {len(batches):2d} batch ({tok_cnt:>7,} tok, {time.perf_counter() - t0:.1f}s){extra}",
            flush=True,
        )
    print(f"[DATA] 全部验证批次预加载完成，总耗时 {time.perf_counter() - t_io:.1f}s\n", flush=True)

    device = args.device_type
    Runtime._default_runtime = Runtime(
        device=device,
        use_gemm=args.use_gemm,
        use_bf16=bool(args.use_bf16),
    )
    runtime = Runtime.get_default()
    backend = runtime.backend

    model = GPT2(V, C, T, n_head, B, n_layer, np.float32, device)
    for param in model.parameters():
        param.grad_dtype = "bf16" if runtime.use_bf16 else np.float32

    input_ids = Tensor((B, T), np.int32, device=device, requires_grad=False, init_val=None)
    labels = Tensor((B, T), np.int32, device=device, requires_grad=False, init_val=None)
    loss_tensor = model(input_ids, targets=labels)

    runtime.loss = loss_tensor
    runtime.build_topo(loss_tensor)
    runtime.bind_memory()
    runtime.is_compiled = True

    results = {ds: {"tokens": 0, "v1": float("nan"), "v2": float("nan")} for ds in cached_val}

    for tag, ckpt_path in (("v1", v1_path), ("v2", v2_path)):
        t_ev = time.perf_counter()
        load_gguf(str(ckpt_path), model, backend, cfg_v1)
        print(f"[EVAL] 已加载 {tag.upper()} 权重 ({ckpt_path.name})，正在评测 {len(cached_val)} 个数据集...", flush=True)
        for ds_name, batches in cached_val.items():
            if not batches:
                continue
            bpb, n_tok = eval_cached_batches(
                runtime, backend, input_ids, labels, loss_tensor, batches, tokens_per_batch
            )
            results[ds_name][tag] = bpb
            results[ds_name]["tokens"] = n_tok
        print(f"[EVAL] {tag.upper()} 全部评测完成 ({time.perf_counter() - t_ev:.1f}s)\n", flush=True)

    header = (
        f"{'能力域 / 数据集名称':<40} | {'V1权重':>6} | {'V2权重':>6} | "
        f"{'评测Tok':>8} | {'V1 bpb':>9} | {'V2 bpb':>9} | {'V2 - V1':>9} | {'更优'}"
    )
    sep = "-" * len(header)
    v1_sum_w = sum(w for k, w in DEFAULT_DATASET_WEIGHTS.items() if k not in V2_EXTRA_DATASETS)
    v2_sum_w = sum(DEFAULT_DATASET_WEIGHTS.values())

    print(sep)
    print(header)
    print(sep)

    v2_wins_all = 0
    valid_all = 0
    for group_title, group_list in DOMAIN_GROUPS:
        print(f"[{group_title}]")
        for ds_name in group_list:
            if ds_name not in results:
                continue
            r = results[ds_name]
            b1, b2, n_tok = r["v1"], r["v2"], r["tokens"]
            raw_w = DEFAULT_DATASET_WEIGHTS.get(ds_name, 0.0)
            w1_pct = (0.0 if ds_name in V2_EXTRA_DATASETS else (100.0 * raw_w / v1_sum_w))
            w2_pct = 100.0 * raw_w / v2_sum_w
            if math.isfinite(b1) and math.isfinite(b2):
                diff = b2 - b1
                valid_all += 1
                if diff < 0:
                    v2_wins_all += 1
                winner = "V2" if diff < -1e-4 else ("V1" if diff > 1e-4 else "持平")
                print(
                    f"  {ds_name:<38} | {w1_pct:5.1f}% | {w2_pct:5.1f}% | "
                    f"{n_tok:8,d} | {b1:9.6f} | {b2:9.6f} | {diff:+9.6f} | {winner}"
                )
            else:
                print(
                    f"  {ds_name:<38} | {w1_pct:5.1f}% | {w2_pct:5.1f}% | "
                    f"{n_tok:8,d} | {'N/A':>9} | {'N/A':>9} | {'N/A':>9} | -"
                )
        g_b1 = weighted_avg(results, group_list, "v1")
        g_b2 = weighted_avg(results, group_list, "v2")
        if math.isfinite(g_b1) and math.isfinite(g_b2):
            g_diff = g_b2 - g_b1
            g_win = "V2 胜" if g_diff < -1e-4 else ("V1 胜" if g_diff > 1e-4 else "持平")
            print(
                f"  >> 本组加权均值{'':<24} | {'':>6} | {'':>6} | "
                f"{'':>8} | {g_b1:9.6f} | {g_b2:9.6f} | {g_diff:+9.6f} | {g_win}"
            )
        print(sep)

    v1_21_names = [k for k in ordered_datasets if k not in V2_EXTRA_DATASETS]
    literary_news = {"project_gutenberg_filtered", "cnn_dailymail", "public_domain_review_filtered"}
    v1_core18_names = [k for k in v1_21_names if k not in literary_news]
    v2_extra5_names = [k for k in ordered_datasets if k in V2_EXTRA_DATASETS]

    summaries = [
        ("V1 原始 21 集加权总分 (含22%古腾堡/新闻)", v1_21_names),
        ("V1 核心推理 18 集加权总分 (剔除文学/旧新闻)", v1_core18_names),
        ("V2 新增 5 大因果推理集加权总分", v2_extra5_names),
        ("全量 26 集全域综合加权总分 (按V2目标配比)", ordered_datasets),
    ]
    print("[综合加权基准汇总]")
    for label, name_list in summaries:
        s_b1 = weighted_avg(results, name_list, "v1")
        s_b2 = weighted_avg(results, name_list, "v2")
        if math.isfinite(s_b1) and math.isfinite(s_b2):
            s_diff = s_b2 - s_b1
            s_win = "V2 胜" if s_diff < -1e-4 else ("V1 胜" if s_diff > 1e-4 else "持平")
            print(f"  {label:<40} : V1={s_b1:.6f} | V2={s_b2:.6f} | Δ(V2-V1)={s_diff:+.6f} ({s_win})")
    print(f"  单数据集胜率统计 (V2 优于 V1)            : {v2_wins_all} / {valid_all} 个数据集")
    print(sep)

    if notes:
        print("\n[附注]")
        for ds_name, msg in notes.items():
            print(f"  - {ds_name}: {msg}")

    if args.csv_out:
        import csv
        out_p = Path(args.csv_out).expanduser().resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("w", newline="", encoding="utf-8") as cf:
            w = csv.writer(cf)
            w.writerow(["group", "dataset", "is_v2_new", "tokens", "v1_bpb", "v2_bpb", "diff_v2_minus_v1", "note"])
            for group_title, group_list in DOMAIN_GROUPS:
                for ds_name in group_list:
                    if ds_name not in results:
                        continue
                    r = results[ds_name]
                    b1, b2 = r["v1"], r["v2"]
                    diff = (b2 - b1) if (math.isfinite(b1) and math.isfinite(b2)) else float("nan")
                    w.writerow([
                        group_title,
                        ds_name,
                        int(ds_name in V2_EXTRA_DATASETS),
                        r["tokens"],
                        f"{b1:.6f}" if math.isfinite(b1) else "",
                        f"{b2:.6f}" if math.isfinite(b2) else "",
                        f"{diff:+.6f}" if math.isfinite(diff) else "",
                        notes.get(ds_name, ""),
                    ])
        print(f"\n[CSV] 已导出分项对比结果至: {out_p}")


if __name__ == "__main__":
    main()