import csv
import datetime
import glob
import os
import re
import subprocess
import sys
import numpy as np

os.chdir("/content/drive/MyDrive/colab_workspace/autograd")

# ==================== 两版对比实验只需改这两行 ====================
# EXP_NAME = "v1_base21"            # 跑第二版时改为 "v2_expanded"
EXP_NAME = "v4_qknorm_probe"      # 第四版2000步稳定性验证：移除freeze_m + QK-Norm + attn_bias=False + gnorm探针
TRAIN_DATA_DIR = "/content/drive/MyDrive/colab_workspace/datasets2"
# ================================================================
FIXED_VAL_DATA_DIR = "/content/drive/MyDrive/colab_workspace/datasets2"

TOTAL_STEPS = 2000                # 2,000 步短程稳定性验证（0..1000 warmup + 1000..2000 峰值恒定LR压力测试）
TOTAL_BATCH_SIZE = 65536
WARMUP_STEPS = 1000
WARMDOWN_RATIO = 0.0              # 短程验证保持 step 1000..2000 满峰值 lrm=1.0，与 v3_base37 前2000步严格同频对比
STABLE_END_STEP = int(TOTAL_STEPS * (1.0 - WARMDOWN_RATIO))

ckpt_dir = f"../checkpoint/gpt2_d18_{EXP_NAME}"
os.makedirs(ckpt_dir, exist_ok=True)
log_path = f"{ckpt_dir}/train.log"
status_path = f"{ckpt_dir}/latest_step.txt"
csv_path = f"{ckpt_dir}/val_curve.csv"


def fit_bpb_scaling_law(records):
    """基于恒定学习率阶段 (1500 <= step <= 16000) 幂律拟合 bpb(D) = bpb_inf + A * D^(-beta)"""
    pts = [(s, b) for s, b in records if max(1500, WARMUP_STEPS + 500) <= s <= STABLE_END_STEP]
    if len(pts) < 4:
        return "采样点积累中（跑过 step 3000 集齐 4 个恒定学习率评估点后自动输出外推预测）"
    D = np.array([s * (TOTAL_BATCH_SIZE / 1e9) for s, _ in pts], dtype=np.float64)
    y = np.array([b for _, b in pts], dtype=np.float64)
    best_sse = float("inf")
    best_params = (0.5, 0.5, 0.2)
    for beta in np.linspace(0.04, 0.55, 511):
        x = D ** (-beta)
        xm, ym = x.mean(), y.mean()
        denom = float(np.dot(x - xm, x - xm))
        if denom <= 1e-15:
            continue
        A = max(0.0, float(np.dot(x - xm, y - ym)) / denom)
        c = float(ym - A * xm)
        if c < 0.30:
            c = 0.30
            A = max(0.0, float(np.dot(x, y - c) / np.dot(x, x)))
        sse = float(np.dot(y - (c + A * x), y - (c + A * x)))
        if sse < best_sse:
            best_sse = sse
            best_params = (c, A, float(beta))
    ss_tot = float(np.dot(y - y.mean(), y - y.mean()))
    r2 = 1.0 - (best_sse / ss_tot) if ss_tot > 1e-12 else 1.0
    c, A, beta = best_params
    p15 = c + A * (15.0 ** (-beta))
    p64 = c + A * (64.3 ** (-beta))
    return (
        f"bpb(D) = {c:.4f} + {A:.4f} * D^(-{beta:.3f}) [R^2={r2:.4f}] | "
        f"预估 15B tok: {p15:.4f} | 预估 64.3B 全量: {p64:.4f}"
    )


val_records = []
if os.path.exists(csv_path):
    with open(csv_path, "r", encoding="utf-8") as cf:
        for row in csv.DictReader(cf):
            val_records.append((int(row["step"]), float(row["val_bpb"])))

ckpts = sorted(
    p for p in glob.glob(f"{ckpt_dir}/model_*.gguf")
    if os.path.exists(p + ".optim.npz")
)

cmd = [
    sys.executable, "-u", "-B", "train_gpt2.py",
    "--device-type", "cuda",
    "--use-gemm", "fp8",
    "--use-bf16", "1",
    "--data-dir", TRAIN_DATA_DIR,
    "--val-data-dir", FIXED_VAL_DATA_DIR,
    "--tokenizer-dir", "../tokenizer",
    "--depth", "18",
    "--aspect-ratio", "64",
    "--head-dim", "64",
    "--max-seq-len", "2048",
    "--device-batch-size", "16",
    "--total-batch-size", str(TOTAL_BATCH_SIZE),
    "--optimizer-state", "mini",
    "--grad-dtype", "bf16",
    "--matrix-lr", "0.0016",
    "--weight-decay", "0.1",
    "--warmup-steps", str(WARMUP_STEPS),
    "--warmdown-ratio", str(WARMDOWN_RATIO),
    "--final-lr-frac", "0.0",
    "--max-norm", "1.0",
    "--z-loss", "1e-4",
    "--attn-bias", "0",
    "--qk-norm", "1",
    "--eval-every", "500",
    "--eval-tokens", "524288",
    "--num-iterations", str(TOTAL_STEPS),
    "--save-every", "2000",
    "--model-out", f"{ckpt_dir}/model_{{step:06d}}.gguf",
]

if ckpts:
    latest_ckpt = ckpts[-1]
    print(f"[RESUME] 从最新断点恢复 {EXP_NAME}: {latest_ckpt}", flush=True)
    cmd += ["--model-in", latest_ckpt, "--load-optimizer", "1"]
else:
    print(f"[START] 启动消融验证实验 {EXP_NAME}（共 {TOTAL_STEPS} 步 = {TOTAL_STEPS * TOTAL_BATCH_SIZE / 1e9:.3f}B tokens）...", flush=True)

last_val_line = f"Step {val_records[-1][0]:05d} | Validation bpb: {val_records[-1][1]:.6f}" if val_records else "尚无验证记录"
last_ckpt_line = ckpts[-1] if ckpts else "尚无已保存断点"
scaling_forecast = fit_bpb_scaling_law(val_records)
val_re = re.compile(r"Step\s+(\d+)\s*\|\s*Validation bpb:\s*([0-9.]+)")

if not os.path.exists(csv_path):
    with open(csv_path, "w", newline="", encoding="utf-8") as cf:
        csv.writer(cf).writerow(["step", "tokens_B", "val_bpb"])

step_re = re.compile(r"^step\s+(\d+)")
log_buf = []
with open(log_path, "a", encoding="utf-8") as log_f:
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    try:
        for line in proc.stdout:
            print(line, end="", flush=True)
            log_buf.append(line)

            stripped = line.strip()
            m_val = val_re.search(stripped)
            m_step = step_re.match(stripped)
            is_saved = stripped.startswith("Saved ")
            if m_val:
                v_step, v_bpb = int(m_val.group(1)), float(m_val.group(2))
                last_val_line = stripped
                if not any(s == v_step for s, _ in val_records):
                    val_records.append((v_step, v_bpb))
                    val_records.sort()
                    with open(csv_path, "a", newline="", encoding="utf-8") as cf:
                        csv.writer(cf).writerow([v_step, f"{v_step * TOTAL_BATCH_SIZE / 1e9:.4f}", f"{v_bpb:.6f}"])
                scaling_forecast = fit_bpb_scaling_law(val_records)
                sl_line = f"[SCALING-LAW] {scaling_forecast}\n"
                print(sl_line, end="", flush=True)
                log_buf.append(sl_line)
            elif is_saved:
                last_ckpt_line = stripped

            if m_val or is_saved or (m_step and int(m_step.group(1)) % 50 == 0):
                log_f.writelines(log_buf)
                log_f.flush()
                log_buf.clear()
                now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                with open(status_path, "w", encoding="utf-8") as sf:
                    sf.write(
                        f"实验名称: {EXP_NAME}\n"
                        f"更新时间: {now_str}\n"
                        f"最新状态: {stripped}\n"
                        f"最近验证: {last_val_line}\n"
                        f"外推预估: {scaling_forecast}\n"
                        f"最近断点: {last_ckpt_line}\n"
                    )
    finally:
        if log_buf:
            log_f.writelines(log_buf)
            log_f.flush()
            log_buf.clear()

    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"训练异常退出，返回码: {ret}")