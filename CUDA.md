# CUDA 执行指南

## 1. 环境准备

安装 Python 编译依赖：

```bash
python3 -m pip install pybind11
```

## 2. 编译

执行编译脚本：

```bash
bash test.sh
```

## 3. 分词器训练

安装分词器依赖：

```bash
python3 -m pip install rustbpe
```

**训练 BPE Tokenizer：**

```bash
PYTHONPATH=./nanochat python -c '
import glob, pyarrow.parquet as pq
from nanochat.tokenizer import RustBPETokenizer

def text_iter(n=0):
    for f in sorted(glob.glob("./dataset/p19/**/train*.parquet", recursive=True)):
        for b in pq.ParquetFile(f).iter_batches(batch_size=16, columns=["text"]):
            for doc in b.column(0).to_pylist():
                if doc:
                    s = doc[:10000]
                    n += len(s)
                    yield s
                    if n >= 2_000_000_000:
                        return

RustBPETokenizer.train_from_iterator(text_iter(), 32768).save("./tokenizer")
'
```

**参数说明：**

- 数据集目录：`./dataset/p19`
- 输入文件：`train*.parquet`
- 文本字段：`text`
- 单条文本最大长度：`10000`
- 训练文本目标规模：`2,000,000,000` 字符
- Tokenizer 词表大小：`32768`
- 输出目录：`./tokenizer`

## 4. CUDA Kernel 调试

执行 CUDA Kernel 测试：

```bash
python3 debug/check_cuda_kernel.py
```

## 5. GPT-2 模型训练

执行训练命令：

```bash
python -B train_gpt2.py \
  --device-type cuda \
  --use-fp16-gemm 0 \
  --data-dir ../dataset/p19 \
  --tokenizer-dir ../tokenizer \
  --depth 12 \
  --aspect-ratio 64 \
  --head-dim 64 \
  --max-seq-len 1024 \
  --device-batch-size 8 \
  --total-batch-size 32768 \
  --optimizer-state mini \
  --grad-dtype bf16 \
  --matrix-lr 0.0024 \
  --warmup-steps 200 \
  --max-norm 1.0 \
  --eval-every 200 \
  --eval-tokens 524288 \
  --num-iterations 10000 \
  --save-every 1000 \
  --model-out '../checkpoint/gpt2_d12/model_{step:06d}.gguf'
```

### 5.1 模型配置

| 参数 | 配置 | 说明 |
|---|---:|---|
| `--depth` | 12 | Transformer 层数 |
| `--aspect-ratio` | 64 | 模型宽度与深度比例参数 |
| `--head-dim` | 64 | Attention Head 维度 |
| `--max-seq-len` | 1024 | 最大序列长度 |
| `--device-batch-size` | 8 | 单设备 Batch Size |
| `--total-batch-size` | 32768 | 总 Batch Size |

### 5.2 优化器与精度配置

| 参数 | 配置 |
|---|---|
| `--optimizer-state` | `mini` |
| `--grad-dtype` | `bf16` |
| `--use-fp16-gemm` | `0` |
| `--matrix-lr` | `0.0024` |
| `--max-norm` | `1.0` |

### 5.3 训练与评估配置

| 参数 | 配置 |
|---|---:|
| `--warmup-steps` | 200 |
| `--eval-every` | 200 |
| `--eval-tokens` | 524288 |
| `--num-iterations` | 10000 |
| `--save-every` | 1000 |

### 5.4 模型输出

输出目录：

```text
../checkpoint/gpt2_d12/
```

模型命名格式：

```text
model_{step:06d}.gguf
```

每隔 1000 个训练迭代保存一次模型。


## 6. 日志

预训练日志：

```
python -B train_gpt2.py \
  --device-type cuda \
  --use-fp16-gemm 1 \
  --data-dir ../dataset/p19 \
  --tokenizer-dir ../tokenizer \
  --depth 12 \
  --aspect-ratio 64 \
  --head-dim 64 \
  --max-seq-len 1024 \
  --device-batch-size 8 \
  --total-batch-size 32768 \
  --optimizer-state mini \
  --grad-dtype bf16 \
  --matrix-lr 0.0024 \
  --warmup-steps 200 \
  --max-norm 1.0 \
  --eval-every 200 \
  --eval-tokens 524288 \
  --num-iterations 10000 \
  --save-every 1000 \
  --model-out '../checkpoint/gpt2_d12/model_{step:06d}.gguf'
Dataset source (100.0%): ../dataset/p19 -> 23 train file(s)
Validation source: ../dataset/p19 -> 1 val file(s)
Model config:
{
  "sequence_len": 1024,
  "vocab_size": 32768,
  "n_layer": 12,
  "n_head": 12,
  "n_kv_head": 12,
  "n_embd": 768,
  "window_pattern": "L"
}
Total parameters        : 135,303,168
Matrix parameters       : 110,100,480 (MLP H=2048)
Tokens / micro-batch    : 8 x 1024 = 8,192 (accum=4)
Planned training tokens : 327,680,000 (2.98 tok/matrix_param)
Optimizer & precision   : state=mini, grad=bf16, fp16_gemm=True
[MODEL-WEIGHT-MEMORY] weight_bytes=541212672 weight_grad_bytes=270606336 weight_mib=516.14 weight_grad_mib=258.07 weight_gib=0.5040 weight_grad_gib=0.2520
Training arena need 578814208
[ARENA-TRAIN-ALLOC] bytes=578814208 buffer_id=136440306466816
[OPTIMIZER-STATE-TOTAL] state_mode=mini total_bytes=140324800 m_bytes=135413760 v_bytes=681664 meta_bytes=4229376 param_bytes=541212672 bytes_per_param=0.259278
Step 00000 | Validation bpb: 3.627409
step 000000/010000 (0.01%) | loss: 10.409557 | gnorm: 2.14 | lrm: 0.01 | dt: 6370.45ms | tok/sec: 5,143 | bf16_mfu: 38.27 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000001/010000 (0.02%) | loss: 10.400826 | gnorm: 2.25 | lrm: 0.01 | dt: 6402.77ms | tok/sec: 5,117 | bf16_mfu: 38.08 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000002/010000 (0.03%) | loss: 10.385293 | gnorm: 2.38 | lrm: 0.01 | dt: 6513.21ms | tok/sec: 5,031 | bf16_mfu: 37.43 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000003/010000 (0.04%) | loss: 10.363380 | gnorm: 2.40 | lrm: 0.02 | dt: 6583.35ms | tok/sec: 4,977 | bf16_mfu: 37.04 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000004/010000 (0.05%) | loss: 10.335746 | gnorm: 2.57 | lrm: 0.03 | dt: 6675.55ms | tok/sec: 4,908 | bf16_mfu: 36.52 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000005/010000 (0.06%) | loss: 10.300511 | gnorm: 2.79 | lrm: 0.03 | dt: 6779.45ms | tok/sec: 4,833 | bf16_mfu: 35.96 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000006/010000 (0.07%) | loss: 10.253900 | gnorm: 3.26 | lrm: 0.04 | dt: 6821.88ms | tok/sec: 4,803 | bf16_mfu: 35.74 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000007/010000 (0.08%) | loss: 10.200101 | gnorm: 3.40 | lrm: 0.04 | dt: 6914.80ms | tok/sec: 4,738 | bf16_mfu: 35.26 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000008/010000 (0.09%) | loss: 10.134739 | gnorm: 3.76 | lrm: 0.04 | dt: 6851.78ms | tok/sec: 4,782 | bf16_mfu: 35.59 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000009/010000 (0.10%) | loss: 10.054012 | gnorm: 4.35 | lrm: 0.05 | dt: 6750.47ms | tok/sec: 4,854 | bf16_mfu: 36.12 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000010/010000 (0.11%) | loss: 9.960078 | gnorm: 4.87 | lrm: 0.06 | dt: 6660.42ms | tok/sec: 4,919 | bf16_mfu: 36.61 | epoch: 1 pq:0 rg:0 | total time: 0.11m | eta: 1109.0m
step 000011/010000 (0.12%) | loss: 9.839656 | gnorm: 5.48 | lrm: 0.06 | dt: 6596.95ms | tok/sec: 4,967 | bf16_mfu: 36.96 | epoch: 1 pq:0 rg:0 | total time: 0.22m | eta: 1103.6m
step 000012/010000 (0.13%) | loss: 9.709457 | gnorm: 5.56 | lrm: 0.07 | dt: 6575.54ms | tok/sec: 4,983 | bf16_mfu: 37.08 | epoch: 1 pq:0 rg:0 | total time: 0.33m | eta: 1100.5m
step 000013/010000 (0.14%) | loss: 9.583371 | gnorm: 10.89 | lrm: 0.07 | dt: 6553.87ms | tok/sec: 4,999 | bf16_mfu: 37.20 | epoch: 1 pq:0 rg:0 | total time: 0.44m | eta: 1098.0m
step 000014/010000 (0.15%) | loss: 9.461368 | gnorm: 21.09 | lrm: 0.07 | dt: 6575.72ms | tok/sec: 4,983 | bf16_mfu: 37.08 | epoch: 1 pq:0 rg:0 | total time: 0.55m | eta: 1097.2m
step 000015/010000 (0.16%) | loss: 9.350550 | gnorm: 27.21 | lrm: 0.08 | dt: 6626.34ms | tok/sec: 4,945 | bf16_mfu: 36.80 | epoch: 1 pq:0 rg:0 | total time: 0.66m | eta: 1098.0m
step 000016/010000 (0.17%) | loss: 9.244778 | gnorm: 32.98 | lrm: 0.09 | dt: 6668.31ms | tok/sec: 4,913 | bf16_mfu: 36.56 | epoch: 1 pq:0 rg:0 | total time: 0.77m | eta: 1099.6m
step 000017/010000 (0.18%) | loss: 9.167026 | gnorm: 41.56 | lrm: 0.09 | dt: 6723.78ms | tok/sec: 4,873 | bf16_mfu: 36.26 | epoch: 1 pq:0 rg:0 | total time: 0.88m | eta: 1101.9m
step 000018/010000 (0.19%) | loss: 9.075714 | gnorm: 41.94 | lrm: 0.10 | dt: 6723.47ms | tok/sec: 4,873 | bf16_mfu: 36.26 | epoch: 1 pq:0 rg:0 | total time: 1.00m | eta: 1103.6m
step 000019/010000 (0.20%) | loss: 8.965252 | gnorm: 33.05 | lrm: 0.10 | dt: 6725.66ms | tok/sec: 4,872 | bf16_mfu: 36.25 | epoch: 1 pq:0 rg:0 | total time: 1.11m | eta: 1105.1m
step 000020/010000 (0.21%) | loss: 8.860382 | gnorm: 26.94 | lrm: 0.10 | dt: 6707.25ms | tok/sec: 4,885 | bf16_mfu: 36.35 | epoch: 1 pq:0 rg:0 | total time: 1.22m | eta: 1105.9m
step 000021/010000 (0.22%) | loss: 8.743821 | gnorm: 26.35 | lrm: 0.11 | dt: 6679.38ms | tok/sec: 4,905 | bf16_mfu: 36.50 | epoch: 1 pq:0 rg:0 | total time: 1.33m | eta: 1106.2m
step 000022/010000 (0.23%) | loss: 8.639989 | gnorm: 23.88 | lrm: 0.12 | dt: 6639.41ms | tok/sec: 4,935 | bf16_mfu: 36.72 | epoch: 1 pq:0 rg:0 | total time: 1.44m | eta: 1106.0m
step 000023/010000 (0.24%) | loss: 8.520173 | gnorm: 18.58 | lrm: 0.12 | dt: 6622.71ms | tok/sec: 4,947 | bf16_mfu: 36.82 | epoch: 1 pq:0 rg:0 | total time: 1.55m | eta: 1105.5m
step 000024/010000 (0.25%) | loss: 8.416836 | gnorm: 14.49 | lrm: 0.12 | dt: 6602.56ms | tok/sec: 4,962 | bf16_mfu: 36.93 | epoch: 1 pq:0 rg:0 | total time: 1.66m | eta: 1104.9m
step 000025/010000 (0.26%) | loss: 8.306312 | gnorm: 11.13 | lrm: 0.13 | dt: 6626.65ms | tok/sec: 4,944 | bf16_mfu: 36.79 | epoch: 1 pq:0 rg:0 | total time: 1.77m | eta: 1104.6m
step 000026/010000 (0.27%) | loss: 8.192267 | gnorm: 10.25 | lrm: 0.14 | dt: 6635.99ms | tok/sec: 4,937 | bf16_mfu: 36.74 | epoch: 1 pq:0 rg:0 | total time: 1.88m | eta: 1104.4m
step 000027/010000 (0.28%) | loss: 8.095802 | gnorm: 8.20 | lrm: 0.14 | dt: 6650.79ms | tok/sec: 4,926 | bf16_mfu: 36.66 | epoch: 1 pq:0 rg:0 | total time: 1.99m | eta: 1104.4m
step 000028/010000 (0.29%) | loss: 7.995772 | gnorm: 7.83 | lrm: 0.14 | dt: 6677.23ms | tok/sec: 4,907 | bf16_mfu: 36.52 | epoch: 1 pq:0 rg:0 | total time: 2.10m | eta: 1104.5m
step 000029/010000 (0.30%) | loss: 7.908976 | gnorm: 8.85 | lrm: 0.15 | dt: 6684.00ms | tok/sec: 4,902 | bf16_mfu: 36.48 | epoch: 1 pq:0 rg:0 | total time: 2.22m | eta: 1104.8m
step 000030/010000 (0.31%) | loss: 7.819819 | gnorm: 7.29 | lrm: 0.15 | dt: 6682.48ms | tok/sec: 4,903 | bf16_mfu: 36.49 | epoch: 1 pq:0 rg:0 | total time: 2.33m | eta: 1104.9m
step 000031/010000 (0.32%) | loss: 7.754704 | gnorm: 9.34 | lrm: 0.16 | dt: 6677.98ms | tok/sec: 4,906 | bf16_mfu: 36.51 | epoch: 1 pq:0 rg:0 | total time: 2.44m | eta: 1105.0m
step 000032/010000 (0.33%) | loss: 7.685765 | gnorm: 10.19 | lrm: 0.17 | dt: 6645.90ms | tok/sec: 4,930 | bf16_mfu: 36.69 | epoch: 1 pq:0 rg:0 | total time: 2.55m | eta: 1104.9m
step 000033/010000 (0.34%) | loss: 7.639385 | gnorm: 7.95 | lrm: 0.17 | dt: 6647.09ms | tok/sec: 4,929 | bf16_mfu: 36.68 | epoch: 1 pq:0 rg:0 | total time: 2.66m | eta: 1104.7m
step 000034/010000 (0.35%) | loss: 7.570144 | gnorm: 5.80 | lrm: 0.17 | dt: 6629.83ms | tok/sec: 4,942 | bf16_mfu: 36.78 | epoch: 1 pq:0 rg:0 | total time: 2.77m | eta: 1104.5m
step 000035/010000 (0.36%) | loss: 7.534152 | gnorm: 4.62 | lrm: 0.18 | dt: 6623.38ms | tok/sec: 4,947 | bf16_mfu: 36.81 | epoch: 1 pq:0 rg:0 | total time: 2.88m | eta: 1104.2m
step 000036/010000 (0.37%) | loss: 7.484603 | gnorm: 5.35 | lrm: 0.18 | dt: 6612.85ms | tok/sec: 4,955 | bf16_mfu: 36.87 | epoch: 1 pq:0 rg:0 | total time: 2.99m | eta: 1103.9m
step 000037/010000 (0.38%) | loss: 7.444402 | gnorm: 5.97 | lrm: 0.19 | dt: 6627.92ms | tok/sec: 4,943 | bf16_mfu: 36.79 | epoch: 1 pq:0 rg:0 | total time: 3.10m | eta: 1103.7m
step 000038/010000 (0.39%) | loss: 7.396370 | gnorm: 3.57 | lrm: 0.20 | dt: 6624.38ms | tok/sec: 4,946 | bf16_mfu: 36.81 | epoch: 1 pq:0 rg:0 | total time: 3.21m | eta: 1103.4m
step 000039/010000 (0.40%) | loss: 7.352889 | gnorm: 3.45 | lrm: 0.20 | dt: 6661.14ms | tok/sec: 4,919 | bf16_mfu: 36.60 | epoch: 1 pq:0 rg:0 | total time: 3.32m | eta: 1103.4m
step 000040/010000 (0.41%) | loss: 7.317628 | gnorm: 4.46 | lrm: 0.20 | dt: 6651.73ms | tok/sec: 4,926 | bf16_mfu: 36.66 | epoch: 1 pq:0 rg:0 | total time: 3.43m | eta: 1103.3m
step 000041/010000 (0.42%) | loss: 7.275678 | gnorm: 3.35 | lrm: 0.21 | dt: 6669.80ms | tok/sec: 4,912 | bf16_mfu: 36.56 | epoch: 1 pq:0 rg:0 | total time: 3.55m | eta: 1103.3m
step 000042/010000 (0.43%) | loss: 7.245698 | gnorm: 2.77 | lrm: 0.21 | dt: 6666.83ms | tok/sec: 4,915 | bf16_mfu: 36.57 | epoch: 1 pq:0 rg:0 | total time: 3.66m | eta: 1103.3m
step 000043/010000 (0.44%) | loss: 7.213193 | gnorm: 2.74 | lrm: 0.22 | dt: 6667.54ms | tok/sec: 4,914 | bf16_mfu: 36.57 | epoch: 1 pq:0 rg:0 | total time: 3.77m | eta: 1103.3m
step 000044/010000 (0.45%) | loss: 7.191496 | gnorm: 2.31 | lrm: 0.23 | dt: 6670.58ms | tok/sec: 4,912 | bf16_mfu: 36.55 | epoch: 1 pq:0 rg:0 | total time: 3.88m | eta: 1103.3m
step 000045/010000 (0.46%) | loss: 7.155718 | gnorm: 1.83 | lrm: 0.23 | dt: 6674.39ms | tok/sec: 4,909 | bf16_mfu: 36.53 | epoch: 1 pq:0 rg:0 | total time: 3.99m | eta: 1103.3m
step 000046/010000 (0.47%) | loss: 7.129436 | gnorm: 3.67 | lrm: 0.23 | dt: 6679.27ms | tok/sec: 4,905 | bf16_mfu: 36.50 | epoch: 1 pq:0 rg:0 | total time: 4.10m | eta: 1103.3m
step 000047/010000 (0.48%) | loss: 7.114950 | gnorm: 2.39 | lrm: 0.24 | dt: 6672.43ms | tok/sec: 4,910 | bf16_mfu: 36.54 | epoch: 1 pq:0 rg:0 | total time: 4.21m | eta: 1103.3m
step 000048/010000 (0.49%) | loss: 7.086118 | gnorm: 3.76 | lrm: 0.24 | dt: 6665.29ms | tok/sec: 4,916 | bf16_mfu: 36.58 | epoch: 1 pq:0 rg:0 | total time: 4.32m | eta: 1103.3m
step 000049/010000 (0.50%) | loss: 7.077889 | gnorm: 2.83 | lrm: 0.25 | dt: 6654.63ms | tok/sec: 4,924 | bf16_mfu: 36.64 | epoch: 1 pq:0 rg:0 | total time: 4.43m | eta: 1103.2m
step 000050/010000 (0.51%) | loss: 7.056176 | gnorm: 3.48 | lrm: 0.26 | dt: 6665.69ms | tok/sec: 4,915 | bf16_mfu: 36.58 | epoch: 1 pq:0 rg:0 | total time: 4.55m | eta: 1103.1m
step 000051/010000 (0.52%) | loss: 7.050520 | gnorm: 2.06 | lrm: 0.26 | dt: 6660.22ms | tok/sec: 4,919 | bf16_mfu: 36.61 | epoch: 1 pq:0 rg:0 | total time: 4.66m | eta: 1103.0m
step 000052/010000 (0.53%) | loss: 7.036673 | gnorm: 2.56 | lrm: 0.27 | dt: 6666.95ms | tok/sec: 4,914 | bf16_mfu: 36.57 | epoch: 1 pq:0 rg:0 | total time: 4.77m | eta: 1103.0m
step 000053/010000 (0.54%) | loss: 7.022139 | gnorm: 3.25 | lrm: 0.27 | dt: 6671.89ms | tok/sec: 4,911 | bf16_mfu: 36.54 | epoch: 1 pq:0 rg:0 | total time: 4.88m | eta: 1102.9m
step 000054/010000 (0.55%) | loss: 7.000884 | gnorm: 2.86 | lrm: 0.28 | dt: 6673.01ms | tok/sec: 4,910 | bf16_mfu: 36.54 | epoch: 1 pq:0 rg:0 | total time: 4.99m | eta: 1102.9m
step 000055/010000 (0.56%) | loss: 6.983032 | gnorm: 2.89 | lrm: 0.28 | dt: 6675.78ms | tok/sec: 4,908 | bf16_mfu: 36.52 | epoch: 1 pq:0 rg:0 | total time: 5.10m | eta: 1102.9m
step 000056/010000 (0.57%) | loss: 6.970414 | gnorm: 2.17 | lrm: 0.28 | dt: 6670.93ms | tok/sec: 4,912 | bf16_mfu: 36.55 | epoch: 1 pq:0 rg:0 | total time: 5.21m | eta: 1102.8m
step 000057/010000 (0.58%) | loss: 6.943827 | gnorm: 1.83 | lrm: 0.29 | dt: 6659.69ms | tok/sec: 4,920 | bf16_mfu: 36.61 | epoch: 1 pq:0 rg:0 | total time: 5.32m | eta: 1102.7m
step 000058/010000 (0.59%) | loss: 6.930993 | gnorm: 2.69 | lrm: 0.29 | dt: 6674.60ms | tok/sec: 4,909 | bf16_mfu: 36.53 | epoch: 1 pq:0 rg:0 | total time: 5.43m | eta: 1102.7m
step 000059/010000 (0.60%) | loss: 6.901694 | gnorm: 2.90 | lrm: 0.30 | dt: 6673.67ms | tok/sec: 4,910 | bf16_mfu: 36.53 | epoch: 1 pq:0 rg:0 | total time: 5.55m | eta: 1102.6m
step 000060/010000 (0.61%) | loss: 6.880880 | gnorm: 1.87 | lrm: 0.30 | dt: 6676.65ms | tok/sec: 4,907 | bf16_mfu: 36.52 | epoch: 1 pq:0 rg:0 | total time: 5.66m | eta: 1102.6m
step 000061/010000 (0.62%) | loss: 6.856737 | gnorm: 4.17 | lrm: 0.31 | dt: 6675.33ms | tok/sec: 4,908 | bf16_mfu: 36.53 | epoch: 1 pq:0 rg:0 | total time: 5.77m | eta: 1102.5m
step 000062/010000 (0.63%) | loss: 6.849139 | gnorm: 3.34 | lrm: 0.32 | dt: 6665.81ms | tok/sec: 4,915 | bf16_mfu: 36.58 | epoch: 1 pq:0 rg:0 | total time: 5.88m | eta: 1102.5m
step 000063/010000 (0.64%) | loss: 6.830513 | gnorm: 5.16 | lrm: 0.32 | dt: 6675.59ms | tok/sec: 4,908 | bf16_mfu: 36.52 | epoch: 1 pq:0 rg:0 | total time: 5.99m | eta: 1102.4m
step 000064/010000 (0.65%) | loss: 6.804246 | gnorm: 3.36 | lrm: 0.33 | dt: 6676.63ms | tok/sec: 4,907 | bf16_mfu: 36.52 | epoch: 1 pq:0 rg:0 | total time: 6.10m | eta: 1102.4m
step 000065/010000 (0.66%) | loss: 6.804239 | gnorm: 5.04 | lrm: 0.33 | dt: 6679.39ms | tok/sec: 4,905 | bf16_mfu: 36.50 | epoch: 1 pq:0 rg:0 | total time: 6.21m | eta: 1102.3m
step 000066/010000 (0.67%) | loss: 6.788756 | gnorm: 2.95 | lrm: 0.34 | dt: 6675.49ms | tok/sec: 4,908 | bf16_mfu: 36.52 | epoch: 1 pq:0 rg:0 | total time: 6.32m | eta: 1102.3m
step 000067/010000 (0.68%) | loss: 6.767900 | gnorm: 4.16 | lrm: 0.34 | dt: 6675.48ms | tok/sec: 4,908 | bf16_mfu: 36.52 | epoch: 1 pq:0 rg:0 | total time: 6.44m | eta: 1102.2m
step 000068/010000 (0.69%) | loss: 6.749688 | gnorm: 1.97 | lrm: 0.34 | dt: 6674.44ms | tok/sec: 4,909 | bf16_mfu: 36.53 | epoch: 1 pq:0 rg:0 | total time: 6.55m | eta: 1102.1m
step 000069/010000 (0.70%) | loss: 6.726598 | gnorm: 4.79 | lrm: 0.35 | dt: 6680.14ms | tok/sec: 4,905 | bf16_mfu: 36.50 | epoch: 1 pq:0 rg:0 | total time: 6.66m | eta: 1102.1m
step 000070/010000 (0.71%) | loss: 6.699719 | gnorm: 2.77 | lrm: 0.35 | dt: 6706.14ms | tok/sec: 4,886 | bf16_mfu: 36.36 | epoch: 1 pq:0 rg:0 | total time: 6.77m | eta: 1102.1m
step 000071/010000 (0.72%) | loss: 6.678031 | gnorm: 2.86 | lrm: 0.36 | dt: 6700.58ms | tok/sec: 4,890 | bf16_mfu: 36.39 | epoch: 1 pq:0 rg:0 | total time: 6.88m | eta: 1102.1m
step 000072/010000 (0.73%) | loss: 6.647394 | gnorm: 2.39 | lrm: 0.36 | dt: 6710.03ms | tok/sec: 4,883 | bf16_mfu: 36.34 | epoch: 1 pq:0 rg:0 | total time: 6.99m | eta: 1102.1m
step 000073/010000 (0.74%) | loss: 6.622351 | gnorm: 3.69 | lrm: 0.37 | dt: 6707.35ms | tok/sec: 4,885 | bf16_mfu: 36.35 | epoch: 1 pq:0 rg:0 | total time: 7.11m | eta: 1102.1m
step 000074/010000 (0.75%) | loss: 6.610214 | gnorm: 3.54 | lrm: 0.38 | dt: 6692.69ms | tok/sec: 4,896 | bf16_mfu: 36.43 | epoch: 1 pq:0 rg:0 | total time: 7.22m | eta: 1102.1m
step 000075/010000 (0.76%) | loss: 6.574108 | gnorm: 2.26 | lrm: 0.38 | dt: 6691.70ms | tok/sec: 4,896 | bf16_mfu: 36.44 | epoch: 1 pq:0 rg:0 | total time: 7.33m | eta: 1102.1m
step 000076/010000 (0.77%) | loss: 6.542210 | gnorm: 2.75 | lrm: 0.39 | dt: 6694.84ms | tok/sec: 4,894 | bf16_mfu: 36.42 | epoch: 1 pq:0 rg:0 | total time: 7.44m | eta: 1102.0m
step 000077/010000 (0.78%) | loss: 6.516682 | gnorm: 2.68 | lrm: 0.39 | dt: 6699.23ms | tok/sec: 4,891 | bf16_mfu: 36.40 | epoch: 1 pq:0 rg:0 | total time: 7.55m | eta: 1102.0m
step 000078/010000 (0.79%) | loss: 6.492906 | gnorm: 2.56 | lrm: 0.40 | dt: 6709.69ms | tok/sec: 4,883 | bf16_mfu: 36.34 | epoch: 1 pq:0 rg:0 | total time: 7.66m | eta: 1102.0m
step 000079/010000 (0.80%) | loss: 6.470382 | gnorm: 2.09 | lrm: 0.40 | dt: 6716.27ms | tok/sec: 4,878 | bf16_mfu: 36.30 | epoch: 1 pq:0 rg:0 | total time: 7.78m | eta: 1102.0m
step 000080/010000 (0.81%) | loss: 6.435462 | gnorm: 3.03 | lrm: 0.41 | dt: 6708.42ms | tok/sec: 4,884 | bf16_mfu: 36.35 | epoch: 1 pq:0 rg:0 | total time: 7.89m | eta: 1102.0m
step 000081/010000 (0.82%) | loss: 6.434246 | gnorm: 2.52 | lrm: 0.41 | dt: 6705.91ms | tok/sec: 4,886 | bf16_mfu: 36.36 | epoch: 1 pq:0 rg:0 | total time: 8.00m | eta: 1102.0m
step 000082/010000 (0.83%) | loss: 6.407596 | gnorm: 2.69 | lrm: 0.41 | dt: 6707.75ms | tok/sec: 4,885 | bf16_mfu: 36.35 | epoch: 1 pq:0 rg:0 | total time: 8.11m | eta: 1102.0m
step 000083/010000 (0.84%) | loss: 6.380332 | gnorm: 3.69 | lrm: 0.42 | dt: 6719.29ms | tok/sec: 4,876 | bf16_mfu: 36.29 | epoch: 1 pq:0 rg:0 | total time: 8.22m | eta: 1102.0m
step 000084/010000 (0.85%) | loss: 6.343107 | gnorm: 2.79 | lrm: 0.42 | dt: 6710.28ms | tok/sec: 4,883 | bf16_mfu: 36.34 | epoch: 1 pq:0 rg:0 | total time: 8.33m | eta: 1102.0m
step 000085/010000 (0.86%) | loss: 6.322131 | gnorm: 2.95 | lrm: 0.43 | dt: 6697.88ms | tok/sec: 4,892 | bf16_mfu: 36.40 | epoch: 1 pq:0 rg:0 | total time: 8.45m | eta: 1101.9m
step 000086/010000 (0.87%) | loss: 6.301150 | gnorm: 2.64 | lrm: 0.43 | dt: 6712.83ms | tok/sec: 4,881 | bf16_mfu: 36.32 | epoch: 1 pq:0 rg:0 | total time: 8.56m | eta: 1101.9m
step 000087/010000 (0.88%) | loss: 6.267110 | gnorm: 2.71 | lrm: 0.44 | dt: 6707.65ms | tok/sec: 4,885 | bf16_mfu: 36.35 | epoch: 1 pq:0 rg:0 | total time: 8.67m | eta: 1101.9m
step 000088/010000 (0.89%) | loss: 6.247810 | gnorm: 3.15 | lrm: 0.45 | dt: 6716.46ms | tok/sec: 4,878 | bf16_mfu: 36.30 | epoch: 1 pq:0 rg:0 | total time: 8.78m | eta: 1101.9m
step 000089/010000 (0.90%) | loss: 6.232837 | gnorm: 3.78 | lrm: 0.45 | dt: 6717.68ms | tok/sec: 4,877 | bf16_mfu: 36.30 | epoch: 1 pq:0 rg:0 | total time: 8.89m | eta: 1101.9m
step 000090/010000 (0.91%) | loss: 6.207011 | gnorm: 3.86 | lrm: 0.46 | dt: 6712.11ms | tok/sec: 4,881 | bf16_mfu: 36.33 | epoch: 1 pq:0 rg:0 | total time: 9.01m | eta: 1101.8m
step 000091/010000 (0.92%) | loss: 6.173708 | gnorm: 2.83 | lrm: 0.46 | dt: 6723.40ms | tok/sec: 4,873 | bf16_mfu: 36.26 | epoch: 1 pq:0 rg:0 | total time: 9.12m | eta: 1101.8m
step 000092/010000 (0.93%) | loss: 6.168300 | gnorm: 3.08 | lrm: 0.47 | dt: 6723.86ms | tok/sec: 4,873 | bf16_mfu: 36.26 | epoch: 1 pq:0 rg:0 | total time: 9.23m | eta: 1101.8m
step 000093/010000 (0.94%) | loss: 6.146441 | gnorm: 2.18 | lrm: 0.47 | dt: 6719.36ms | tok/sec: 4,876 | bf16_mfu: 36.29 | epoch: 1 pq:0 rg:0 | total time: 9.34m | eta: 1101.8m
step 000094/010000 (0.95%) | loss: 6.127777 | gnorm: 2.10 | lrm: 0.47 | dt: 6722.10ms | tok/sec: 4,874 | bf16_mfu: 36.27 | epoch: 1 pq:0 rg:0 | total time: 9.45m | eta: 1101.8m
step 000095/010000 (0.96%) | loss: 6.094808 | gnorm: 4.99 | lrm: 0.48 | dt: 6726.94ms | tok/sec: 4,871 | bf16_mfu: 36.25 | epoch: 1 pq:0 rg:0 | total time: 9.57m | eta: 1101.8m
step 000096/010000 (0.97%) | loss: 6.069385 | gnorm: 2.88 | lrm: 0.48 | dt: 6721.80ms | tok/sec: 4,874 | bf16_mfu: 36.27 | epoch: 1 pq:0 rg:0 | total time: 9.68m | eta: 1101.8m
step 000097/010000 (0.98%) | loss: 6.050137 | gnorm: 3.55 | lrm: 0.49 | dt: 6720.82ms | tok/sec: 4,875 | bf16_mfu: 36.28 | epoch: 1 pq:0 rg:0 | total time: 9.79m | eta: 1101.7m
step 000098/010000 (0.99%) | loss: 6.011348 | gnorm: 3.20 | lrm: 0.49 | dt: 6733.49ms | tok/sec: 4,866 | bf16_mfu: 36.21 | epoch: 1 pq:0 rg:0 | total time: 9.90m | eta: 1101.7m
step 000099/010000 (1.00%) | loss: 6.031404 | gnorm: 3.96 | lrm: 0.50 | dt: 6717.07ms | tok/sec: 4,878 | bf16_mfu: 36.30 | epoch: 1 pq:0 rg:0 | total time: 10.01m | eta: 1101.7m
step 000100/010000 (1.01%) | loss: 6.029984 | gnorm: 3.27 | lrm: 0.51 | dt: 6738.64ms | tok/sec: 4,862 | bf16_mfu: 36.18 | epoch: 1 pq:0 rg:0 | total time: 10.13m | eta: 1101.7m
```
