import datetime
import glob
import os
import subprocess
import sys

os.chdir("/content/drive/MyDrive/colab_workspace/autograd")
ckpt_dir = "../checkpoint/gpt2_d24"
os.makedirs(ckpt_dir, exist_ok=True)

log_path = f"{ckpt_dir}/train.log"
status_path = f"{ckpt_dir}/latest_step.txt"

# 自动检索云盘上已完整保存的最新 checkpoint（同时存在 .gguf 与 .gguf.optim.npz）
ckpts = sorted(
    p for p in glob.glob(f"{ckpt_dir}/model_*.gguf")
    if os.path.exists(p + ".optim.npz")
)

cmd = [
    sys.executable, "-u", "-B", "train_gpt2.py",
    "--device-type", "cuda",
    "--use-gemm", "fp8",
    "--use-bf16", "1",
    "--data-dir", "../datasets",
    "--val-data-dir", "../datasets",
    "--tokenizer-dir", "../tokenizer",
    "--depth", "24",
    "--aspect-ratio", "64",
    "--head-dim", "64",
    "--max-seq-len", "4096",
    "--device-batch-size", "2",
    "--total-batch-size", "65536",
    "--optimizer-state", "mini",
    "--grad-dtype", "bf16",
    "--matrix-lr", "0.0012",
    "--warmup-steps", "2000",
    "--max-norm", "1.0",
    "--eval-every", "500",
    "--eval-tokens", "524288",
    "--num-iterations", "-1",
    "--epochs", "1",
    "--save-every", "500",
    "--model-out", f"{ckpt_dir}/model_{{step:06d}}.gguf",
]

if ckpts:
    latest_ckpt = ckpts[-1]
    print(f"[RESUME] 从最新断点恢复: {latest_ckpt}", flush=True)
    cmd += ["--model-in", latest_ckpt, "--load-optimizer", "1"]
else:
    print("[START] 从 Step 0 开始完整数据集预训练...", flush=True)

last_val_line = "尚无验证记录"
last_ckpt_line = ckpts[-1] if ckpts else "尚无已保存断点"

with open(log_path, "a", encoding="utf-8") as log_f:
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in proc.stdout:
        print(line, end="", flush=True)
        log_f.write(line)
        log_f.flush()

        stripped = line.strip()
        if "Validation bpb:" in stripped:
            last_val_line = stripped
        elif stripped.startswith("Saved "):
            last_ckpt_line = stripped

        if stripped.startswith("step ") or "Validation bpb:" in stripped or stripped.startswith("Saved "):
            now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            tmp_status = status_path + ".tmp"
            with open(tmp_status, "w", encoding="utf-8") as sf:
                sf.write(
                    f"更新时间: {now_str}\n"
                    f"最新状态: {stripped}\n"
                    f"最近验证: {last_val_line}\n"
                    f"最近断点: {last_ckpt_line}\n"
                )
            os.replace(tmp_status, status_path)

    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"训练异常退出，返回码: {ret}")