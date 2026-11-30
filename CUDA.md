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
Optimizer & precision   : state=mini, grad=bf16, fp16_gemm=False
[MODEL-WEIGHT-MEMORY] weight_bytes=541212672 weight_grad_bytes=270606336 weight_mib=516.14 weight_grad_mib=258.07 weight_gib=0.5040 weight_grad_gib=0.2520
Training arena need 578814208
[ARENA-TRAIN-ALLOC] bytes=578814208 buffer_id=132175135506432
[OPTIMIZER-STATE-TOTAL] state_mode=mini total_bytes=140324800 m_bytes=135413760 v_bytes=681664 meta_bytes=4229376 param_bytes=541212672 bytes_per_param=0.259278
Step 00000 | Validation bpb: 3.627409
step 000000/010000 (0.01%) | loss: 10.409557 | gnorm: 2.14 | lrm: 0.01 | dt: 10064.91ms | tok/sec: 3,255 | bf16_mfu: 24.22 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000001/010000 (0.02%) | loss: 10.400826 | gnorm: 2.25 | lrm: 0.01 | dt: 10135.67ms | tok/sec: 3,232 | bf16_mfu: 24.06 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000002/010000 (0.03%) | loss: 10.385291 | gnorm: 2.38 | lrm: 0.01 | dt: 10208.41ms | tok/sec: 3,209 | bf16_mfu: 23.88 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000003/010000 (0.04%) | loss: 10.363379 | gnorm: 2.40 | lrm: 0.02 | dt: 10243.17ms | tok/sec: 3,199 | bf16_mfu: 23.80 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000004/010000 (0.05%) | loss: 10.335743 | gnorm: 2.57 | lrm: 0.03 | dt: 10293.39ms | tok/sec: 3,183 | bf16_mfu: 23.69 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000005/010000 (0.06%) | loss: 10.300509 | gnorm: 2.79 | lrm: 0.03 | dt: 10288.81ms | tok/sec: 3,184 | bf16_mfu: 23.70 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000006/010000 (0.07%) | loss: 10.253898 | gnorm: 3.26 | lrm: 0.04 | dt: 10351.35ms | tok/sec: 3,165 | bf16_mfu: 23.55 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000007/010000 (0.08%) | loss: 10.200096 | gnorm: 3.40 | lrm: 0.04 | dt: 10419.22ms | tok/sec: 3,144 | bf16_mfu: 23.40 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000008/010000 (0.09%) | loss: 10.134733 | gnorm: 3.76 | lrm: 0.04 | dt: 10480.29ms | tok/sec: 3,126 | bf16_mfu: 23.26 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000009/010000 (0.10%) | loss: 10.054007 | gnorm: 4.35 | lrm: 0.05 | dt: 10494.98ms | tok/sec: 3,122 | bf16_mfu: 23.23 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000010/010000 (0.11%) | loss: 9.960071 | gnorm: 4.87 | lrm: 0.06 | dt: 10545.89ms | tok/sec: 3,107 | bf16_mfu: 23.12 | epoch: 1 pq:0 rg:0 | total time: 0.18m | eta: 1755.9m
step 000011/010000 (0.12%) | loss: 9.839648 | gnorm: 5.48 | lrm: 0.06 | dt: 10554.64ms | tok/sec: 3,104 | bf16_mfu: 23.10 | epoch: 1 pq:0 rg:0 | total time: 0.35m | eta: 1756.4m
step 000012/010000 (0.13%) | loss: 9.709447 | gnorm: 5.56 | lrm: 0.07 | dt: 10594.80ms | tok/sec: 3,092 | bf16_mfu: 23.01 | epoch: 1 pq:0 rg:0 | total time: 0.53m | eta: 1758.7m
step 000013/010000 (0.14%) | loss: 9.583362 | gnorm: 10.89 | lrm: 0.07 | dt: 10619.10ms | tok/sec: 3,085 | bf16_mfu: 22.96 | epoch: 1 pq:0 rg:0 | total time: 0.71m | eta: 1760.8m
step 000014/010000 (0.15%) | loss: 9.461369 | gnorm: 21.11 | lrm: 0.07 | dt: 10629.18ms | tok/sec: 3,082 | bf16_mfu: 22.94 | epoch: 1 pq:0 rg:0 | total time: 0.88m | eta: 1762.3m
step 000015/010000 (0.16%) | loss: 9.350560 | gnorm: 27.21 | lrm: 0.08 | dt: 10669.96ms | tok/sec: 3,071 | bf16_mfu: 22.85 | epoch: 1 pq:0 rg:0 | total time: 1.06m | eta: 1764.4m
step 000016/010000 (0.17%) | loss: 9.244801 | gnorm: 32.98 | lrm: 0.09 | dt: 10681.45ms | tok/sec: 3,067 | bf16_mfu: 22.83 | epoch: 1 pq:0 rg:0 | total time: 1.24m | eta: 1766.1m
step 000017/010000 (0.18%) | loss: 9.167046 | gnorm: 41.56 | lrm: 0.09 | dt: 10690.67ms | tok/sec: 3,065 | bf16_mfu: 22.81 | epoch: 1 pq:0 rg:0 | total time: 1.42m | eta: 1767.5m
step 000018/010000 (0.19%) | loss: 9.075729 | gnorm: 41.94 | lrm: 0.10 | dt: 10705.86ms | tok/sec: 3,060 | bf16_mfu: 22.77 | epoch: 1 pq:0 rg:0 | total time: 1.59m | eta: 1768.9m
step 000019/010000 (0.20%) | loss: 8.965272 | gnorm: 33.05 | lrm: 0.10 | dt: 10723.93ms | tok/sec: 3,055 | bf16_mfu: 22.74 | epoch: 1 pq:0 rg:0 | total time: 1.77m | eta: 1770.2m
step 000020/010000 (0.21%) | loss: 8.860403 | gnorm: 26.94 | lrm: 0.10 | dt: 10751.72ms | tok/sec: 3,047 | bf16_mfu: 22.68 | epoch: 1 pq:0 rg:0 | total time: 1.95m | eta: 1771.7m
step 000021/010000 (0.22%) | loss: 8.743845 | gnorm: 26.35 | lrm: 0.11 | dt: 10778.44ms | tok/sec: 3,040 | bf16_mfu: 22.62 | epoch: 1 pq:0 rg:0 | total time: 2.13m | eta: 1773.3m
step 000022/010000 (0.23%) | loss: 8.640016 | gnorm: 23.88 | lrm: 0.12 | dt: 10781.37ms | tok/sec: 3,039 | bf16_mfu: 22.62 | epoch: 1 pq:0 rg:0 | total time: 2.31m | eta: 1774.6m
step 000023/010000 (0.24%) | loss: 8.520201 | gnorm: 18.59 | lrm: 0.12 | dt: 10804.05ms | tok/sec: 3,032 | bf16_mfu: 22.57 | epoch: 1 pq:0 rg:0 | total time: 2.49m | eta: 1776.0m
step 000024/010000 (0.25%) | loss: 8.416861 | gnorm: 14.49 | lrm: 0.12 | dt: 10808.39ms | tok/sec: 3,031 | bf16_mfu: 22.56 | epoch: 1 pq:0 rg:0 | total time: 2.67m | eta: 1777.3m
step 000025/010000 (0.26%) | loss: 8.306340 | gnorm: 11.13 | lrm: 0.13 | dt: 10806.76ms | tok/sec: 3,032 | bf16_mfu: 22.56 | epoch: 1 pq:0 rg:0 | total time: 2.85m | eta: 1778.3m
step 000026/010000 (0.27%) | loss: 8.192294 | gnorm: 10.25 | lrm: 0.14 | dt: 10852.77ms | tok/sec: 3,019 | bf16_mfu: 22.47 | epoch: 1 pq:0 rg:0 | total time: 3.03m | eta: 1779.7m
step 000027/010000 (0.28%) | loss: 8.095827 | gnorm: 8.20 | lrm: 0.14 | dt: 10823.35ms | tok/sec: 3,027 | bf16_mfu: 22.53 | epoch: 1 pq:0 rg:0 | total time: 3.21m | eta: 1780.6m
step 000028/010000 (0.29%) | loss: 7.995795 | gnorm: 7.83 | lrm: 0.14 | dt: 10855.99ms | tok/sec: 3,018 | bf16_mfu: 22.46 | epoch: 1 pq:0 rg:0 | total time: 3.39m | eta: 1781.6m
step 000029/010000 (0.30%) | loss: 7.909001 | gnorm: 8.85 | lrm: 0.15 | dt: 10853.19ms | tok/sec: 3,019 | bf16_mfu: 22.47 | epoch: 1 pq:0 rg:0 | total time: 3.58m | eta: 1782.6m
step 000030/010000 (0.31%) | loss: 7.819847 | gnorm: 7.29 | lrm: 0.15 | dt: 10865.41ms | tok/sec: 3,015 | bf16_mfu: 22.44 | epoch: 1 pq:0 rg:0 | total time: 3.76m | eta: 1783.5m
step 000031/010000 (0.32%) | loss: 7.754738 | gnorm: 9.34 | lrm: 0.16 | dt: 10850.64ms | tok/sec: 3,019 | bf16_mfu: 22.47 | epoch: 1 pq:0 rg:0 | total time: 3.94m | eta: 1784.2m
step 000032/010000 (0.33%) | loss: 7.685805 | gnorm: 10.19 | lrm: 0.17 | dt: 10873.41ms | tok/sec: 3,013 | bf16_mfu: 22.42 | epoch: 1 pq:0 rg:0 | total time: 4.12m | eta: 1785.0m
step 000033/010000 (0.34%) | loss: 7.639429 | gnorm: 7.95 | lrm: 0.17 | dt: 10866.00ms | tok/sec: 3,015 | bf16_mfu: 22.44 | epoch: 1 pq:0 rg:0 | total time: 4.30m | eta: 1785.7m
step 000034/010000 (0.35%) | loss: 7.570186 | gnorm: 5.80 | lrm: 0.17 | dt: 10860.91ms | tok/sec: 3,017 | bf16_mfu: 22.45 | epoch: 1 pq:0 rg:0 | total time: 4.48m | eta: 1786.2m
step 000035/010000 (0.36%) | loss: 7.534192 | gnorm: 4.62 | lrm: 0.18 | dt: 10866.39ms | tok/sec: 3,015 | bf16_mfu: 22.44 | epoch: 1 pq:0 rg:0 | total time: 4.66m | eta: 1786.8m
step 000036/010000 (0.37%) | loss: 7.484641 | gnorm: 5.35 | lrm: 0.18 | dt: 10868.50ms | tok/sec: 3,014 | bf16_mfu: 22.43 | epoch: 1 pq:0 rg:0 | total time: 4.84m | eta: 1787.3m
step 000037/010000 (0.38%) | loss: 7.444440 | gnorm: 5.97 | lrm: 0.19 | dt: 10867.24ms | tok/sec: 3,015 | bf16_mfu: 22.44 | epoch: 1 pq:0 rg:0 | total time: 5.02m | eta: 1787.7m
step 000038/010000 (0.39%) | loss: 7.396406 | gnorm: 3.57 | lrm: 0.20 | dt: 10869.91ms | tok/sec: 3,014 | bf16_mfu: 22.43 | epoch: 1 pq:0 rg:0 | total time: 5.21m | eta: 1788.1m
step 000039/010000 (0.40%) | loss: 7.352923 | gnorm: 3.45 | lrm: 0.20 | dt: 10863.60ms | tok/sec: 3,016 | bf16_mfu: 22.44 | epoch: 1 pq:0 rg:0 | total time: 5.39m | eta: 1788.5m
step 000040/010000 (0.41%) | loss: 7.317659 | gnorm: 4.46 | lrm: 0.20 | dt: 10888.88ms | tok/sec: 3,009 | bf16_mfu: 22.39 | epoch: 1 pq:0 rg:0 | total time: 5.57m | eta: 1788.9m
step 000041/010000 (0.42%) | loss: 7.275709 | gnorm: 3.35 | lrm: 0.21 | dt: 10876.31ms | tok/sec: 3,012 | bf16_mfu: 22.42 | epoch: 1 pq:0 rg:0 | total time: 5.75m | eta: 1789.2m
step 000042/010000 (0.43%) | loss: 7.245728 | gnorm: 2.77 | lrm: 0.21 | dt: 10867.52ms | tok/sec: 3,015 | bf16_mfu: 22.44 | epoch: 1 pq:0 rg:0 | total time: 5.93m | eta: 1789.5m
step 000043/010000 (0.44%) | loss: 7.213220 | gnorm: 2.74 | lrm: 0.22 | dt: 10884.70ms | tok/sec: 3,010 | bf16_mfu: 22.40 | epoch: 1 pq:0 rg:0 | total time: 6.11m | eta: 1789.8m
step 000044/010000 (0.45%) | loss: 7.191519 | gnorm: 2.31 | lrm: 0.23 | dt: 10891.31ms | tok/sec: 3,008 | bf16_mfu: 22.39 | epoch: 1 pq:0 rg:0 | total time: 6.29m | eta: 1790.1m
step 000045/010000 (0.46%) | loss: 7.155738 | gnorm: 1.83 | lrm: 0.23 | dt: 10875.11ms | tok/sec: 3,013 | bf16_mfu: 22.42 | epoch: 1 pq:0 rg:0 | total time: 6.47m | eta: 1790.4m
step 000046/010000 (0.47%) | loss: 7.129457 | gnorm: 3.67 | lrm: 0.23 | dt: 10878.71ms | tok/sec: 3,012 | bf16_mfu: 22.41 | epoch: 1 pq:0 rg:0 | total time: 6.66m | eta: 1790.6m
step 000047/010000 (0.48%) | loss: 7.114980 | gnorm: 2.39 | lrm: 0.24 | dt: 10876.95ms | tok/sec: 3,012 | bf16_mfu: 22.42 | epoch: 1 pq:0 rg:0 | total time: 6.84m | eta: 1790.8m
step 000048/010000 (0.49%) | loss: 7.086144 | gnorm: 3.76 | lrm: 0.24 | dt: 10892.73ms | tok/sec: 3,008 | bf16_mfu: 22.38 | epoch: 1 pq:0 rg:0 | total time: 7.02m | eta: 1791.0m
step 000049/010000 (0.50%) | loss: 7.077921 | gnorm: 2.83 | lrm: 0.25 | dt: 10889.43ms | tok/sec: 3,009 | bf16_mfu: 22.39 | epoch: 1 pq:0 rg:0 | total time: 7.20m | eta: 1791.2m
step 000050/010000 (0.51%) | loss: 7.056218 | gnorm: 3.48 | lrm: 0.26 | dt: 10887.97ms | tok/sec: 3,009 | bf16_mfu: 22.39 | epoch: 1 pq:0 rg:0 | total time: 7.38m | eta: 1791.4m
step 000051/010000 (0.52%) | loss: 7.050571 | gnorm: 2.05 | lrm: 0.26 | dt: 10931.43ms | tok/sec: 2,997 | bf16_mfu: 22.30 | epoch: 1 pq:0 rg:0 | total time: 7.56m | eta: 1791.7m
step 000052/010000 (0.53%) | loss: 7.036730 | gnorm: 2.57 | lrm: 0.27 | dt: 10961.15ms | tok/sec: 2,989 | bf16_mfu: 22.24 | epoch: 1 pq:0 rg:0 | total time: 7.75m | eta: 1792.1m
step 000053/010000 (0.54%) | loss: 7.022183 | gnorm: 3.23 | lrm: 0.27 | dt: 10948.09ms | tok/sec: 2,993 | bf16_mfu: 22.27 | epoch: 1 pq:0 rg:0 | total time: 7.93m | eta: 1792.5m
step 000054/010000 (0.55%) | loss: 7.000912 | gnorm: 2.85 | lrm: 0.28 | dt: 10929.34ms | tok/sec: 2,998 | bf16_mfu: 22.31 | epoch: 1 pq:0 rg:0 | total time: 8.11m | eta: 1792.7m
step 000055/010000 (0.56%) | loss: 6.983035 | gnorm: 2.88 | lrm: 0.28 | dt: 10942.27ms | tok/sec: 2,994 | bf16_mfu: 22.28 | epoch: 1 pq:0 rg:0 | total time: 8.29m | eta: 1793.0m
step 000056/010000 (0.57%) | loss: 6.970403 | gnorm: 2.17 | lrm: 0.28 | dt: 10891.36ms | tok/sec: 3,008 | bf16_mfu: 22.39 | epoch: 1 pq:0 rg:0 | total time: 8.47m | eta: 1793.1m
step 000057/010000 (0.58%) | loss: 6.943811 | gnorm: 1.83 | lrm: 0.29 | dt: 10869.77ms | tok/sec: 3,014 | bf16_mfu: 22.43 | epoch: 1 pq:0 rg:0 | total time: 8.66m | eta: 1793.1m
step 000058/010000 (0.59%) | loss: 6.930953 | gnorm: 2.65 | lrm: 0.29 | dt: 10880.45ms | tok/sec: 3,011 | bf16_mfu: 22.41 | epoch: 1 pq:0 rg:0 | total time: 8.84m | eta: 1793.1m
step 000059/010000 (0.60%) | loss: 6.901640 | gnorm: 2.90 | lrm: 0.30 | dt: 10880.87ms | tok/sec: 3,011 | bf16_mfu: 22.41 | epoch: 1 pq:0 rg:0 | total time: 9.02m | eta: 1793.1m
step 000060/010000 (0.61%) | loss: 6.880822 | gnorm: 1.88 | lrm: 0.30 | dt: 10907.54ms | tok/sec: 3,004 | bf16_mfu: 22.35 | epoch: 1 pq:0 rg:0 | total time: 9.20m | eta: 1793.2m
step 000061/010000 (0.62%) | loss: 6.856854 | gnorm: 4.25 | lrm: 0.31 | dt: 10924.92ms | tok/sec: 2,999 | bf16_mfu: 22.32 | epoch: 1 pq:0 rg:0 | total time: 9.38m | eta: 1793.4m
step 000062/010000 (0.63%) | loss: 6.849520 | gnorm: 3.41 | lrm: 0.32 | dt: 10923.04ms | tok/sec: 2,999 | bf16_mfu: 22.32 | epoch: 1 pq:0 rg:0 | total time: 9.56m | eta: 1793.5m
step 000063/010000 (0.64%) | loss: 6.830757 | gnorm: 5.15 | lrm: 0.32 | dt: 10952.41ms | tok/sec: 2,991 | bf16_mfu: 22.26 | epoch: 1 pq:0 rg:0 | total time: 9.75m | eta: 1793.7m
step 000064/010000 (0.65%) | loss: 6.804467 | gnorm: 3.35 | lrm: 0.33 | dt: 10946.77ms | tok/sec: 2,993 | bf16_mfu: 22.27 | epoch: 1 pq:0 rg:0 | total time: 9.93m | eta: 1793.8m
step 000065/010000 (0.66%) | loss: 6.804653 | gnorm: 5.03 | lrm: 0.33 | dt: 10940.66ms | tok/sec: 2,995 | bf16_mfu: 22.29 | epoch: 1 pq:0 rg:0 | total time: 10.11m | eta: 1794.0m
step 000066/010000 (0.67%) | loss: 6.789197 | gnorm: 3.06 | lrm: 0.34 | dt: 10999.60ms | tok/sec: 2,979 | bf16_mfu: 22.17 | epoch: 1 pq:0 rg:0 | total time: 10.30m | eta: 1794.3m
step 000067/010000 (0.68%) | loss: 6.768712 | gnorm: 4.22 | lrm: 0.34 | dt: 10995.35ms | tok/sec: 2,980 | bf16_mfu: 22.18 | epoch: 1 pq:0 rg:0 | total time: 10.48m | eta: 1794.6m
step 000068/010000 (0.69%) | loss: 6.750480 | gnorm: 2.06 | lrm: 0.34 | dt: 10983.45ms | tok/sec: 2,983 | bf16_mfu: 22.20 | epoch: 1 pq:0 rg:0 | total time: 10.66m | eta: 1794.8m
step 000069/010000 (0.70%) | loss: 6.728094 | gnorm: 5.14 | lrm: 0.35 | dt: 11000.63ms | tok/sec: 2,978 | bf16_mfu: 22.16 | epoch: 1 pq:0 rg:0 | total time: 10.85m | eta: 1795.0m
step 000070/010000 (0.71%) | loss: 6.702245 | gnorm: 3.32 | lrm: 0.35 | dt: 10957.85ms | tok/sec: 2,990 | bf16_mfu: 22.25 | epoch: 1 pq:0 rg:0 | total time: 11.03m | eta: 1795.2m
step 000071/010000 (0.72%) | loss: 6.680842 | gnorm: 2.90 | lrm: 0.36 | dt: 10993.96ms | tok/sec: 2,980 | bf16_mfu: 22.18 | epoch: 1 pq:0 rg:0 | total time: 11.21m | eta: 1795.4m
step 000072/010000 (0.73%) | loss: 6.650338 | gnorm: 2.64 | lrm: 0.36 | dt: 10983.95ms | tok/sec: 2,983 | bf16_mfu: 22.20 | epoch: 1 pq:0 rg:0 | total time: 11.39m | eta: 1795.5m
step 000073/010000 (0.74%) | loss: 6.625455 | gnorm: 2.77 | lrm: 0.37 | dt: 11042.28ms | tok/sec: 2,967 | bf16_mfu: 22.08 | epoch: 1 pq:0 rg:0 | total time: 11.58m | eta: 1795.9m
step 000074/010000 (0.75%) | loss: 6.612055 | gnorm: 3.33 | lrm: 0.38 | dt: 11042.56ms | tok/sec: 2,967 | bf16_mfu: 22.08 | epoch: 1 pq:0 rg:0 | total time: 11.76m | eta: 1796.2m
step 000075/010000 (0.76%) | loss: 6.575555 | gnorm: 2.21 | lrm: 0.38 | dt: 11024.10ms | tok/sec: 2,972 | bf16_mfu: 22.12 | epoch: 1 pq:0 rg:0 | total time: 11.95m | eta: 1796.4m
step 000076/010000 (0.77%) | loss: 6.543317 | gnorm: 2.75 | lrm: 0.39 | dt: 11006.93ms | tok/sec: 2,977 | bf16_mfu: 22.15 | epoch: 1 pq:0 rg:0 | total time: 12.13m | eta: 1796.6m
step 000077/010000 (0.78%) | loss: 6.516823 | gnorm: 2.49 | lrm: 0.39 | dt: 10968.18ms | tok/sec: 2,987 | bf16_mfu: 22.23 | epoch: 1 pq:0 rg:0 | total time: 12.31m | eta: 1796.7m
step 000078/010000 (0.79%) | loss: 6.492982 | gnorm: 2.38 | lrm: 0.40 | dt: 10935.71ms | tok/sec: 2,996 | bf16_mfu: 22.30 | epoch: 1 pq:0 rg:0 | total time: 12.49m | eta: 1796.6m
step 000079/010000 (0.80%) | loss: 6.469816 | gnorm: 2.19 | lrm: 0.40 | dt: 10951.68ms | tok/sec: 2,992 | bf16_mfu: 22.26 | epoch: 1 pq:0 rg:0 | total time: 12.68m | eta: 1796.7m
step 000080/010000 (0.81%) | loss: 6.434863 | gnorm: 3.00 | lrm: 0.41 | dt: 10969.45ms | tok/sec: 2,987 | bf16_mfu: 22.23 | epoch: 1 pq:0 rg:0 | total time: 12.86m | eta: 1796.7m
step 000081/010000 (0.82%) | loss: 6.433736 | gnorm: 2.55 | lrm: 0.41 | dt: 10973.93ms | tok/sec: 2,985 | bf16_mfu: 22.22 | epoch: 1 pq:0 rg:0 | total time: 13.04m | eta: 1796.8m
step 000082/010000 (0.83%) | loss: 6.405977 | gnorm: 2.65 | lrm: 0.41 | dt: 11001.13ms | tok/sec: 2,978 | bf16_mfu: 22.16 | epoch: 1 pq:0 rg:0 | total time: 13.23m | eta: 1796.9m
step 000083/010000 (0.84%) | loss: 6.377862 | gnorm: 3.02 | lrm: 0.42 | dt: 11001.87ms | tok/sec: 2,978 | bf16_mfu: 22.16 | epoch: 1 pq:0 rg:0 | total time: 13.41m | eta: 1797.0m
step 000084/010000 (0.85%) | loss: 6.340508 | gnorm: 2.68 | lrm: 0.42 | dt: 11014.48ms | tok/sec: 2,974 | bf16_mfu: 22.14 | epoch: 1 pq:0 rg:0 | total time: 13.59m | eta: 1797.2m
step 000085/010000 (0.86%) | loss: 6.318167 | gnorm: 2.96 | lrm: 0.43 | dt: 11034.34ms | tok/sec: 2,969 | bf16_mfu: 22.10 | epoch: 1 pq:0 rg:0 | total time: 13.78m | eta: 1797.3m
step 000086/010000 (0.87%) | loss: 6.296817 | gnorm: 2.16 | lrm: 0.43 | dt: 11037.70ms | tok/sec: 2,968 | bf16_mfu: 22.09 | epoch: 1 pq:0 rg:0 | total time: 13.96m | eta: 1797.5m
step 000087/010000 (0.88%) | loss: 6.263202 | gnorm: 2.60 | lrm: 0.44 | dt: 11033.81ms | tok/sec: 2,969 | bf16_mfu: 22.10 | epoch: 1 pq:0 rg:0 | total time: 14.14m | eta: 1797.6m
step 000088/010000 (0.89%) | loss: 6.242033 | gnorm: 2.06 | lrm: 0.45 | dt: 11043.25ms | tok/sec: 2,967 | bf16_mfu: 22.08 | epoch: 1 pq:0 rg:0 | total time: 14.33m | eta: 1797.8m
step 000089/010000 (0.90%) | loss: 6.227130 | gnorm: 4.72 | lrm: 0.45 | dt: 11008.91ms | tok/sec: 2,976 | bf16_mfu: 22.15 | epoch: 1 pq:0 rg:0 | total time: 14.51m | eta: 1797.9m
step 000090/010000 (0.91%) | loss: 6.201276 | gnorm: 3.16 | lrm: 0.46 | dt: 11037.98ms | tok/sec: 2,968 | bf16_mfu: 22.09 | epoch: 1 pq:0 rg:0 | total time: 14.70m | eta: 1798.0m
step 000091/010000 (0.92%) | loss: 6.168461 | gnorm: 3.43 | lrm: 0.46 | dt: 11047.91ms | tok/sec: 2,965 | bf16_mfu: 22.07 | epoch: 1 pq:0 rg:0 | total time: 14.88m | eta: 1798.1m
step 000092/010000 (0.93%) | loss: 6.164962 | gnorm: 3.51 | lrm: 0.47 | dt: 11034.93ms | tok/sec: 2,969 | bf16_mfu: 22.10 | epoch: 1 pq:0 rg:0 | total time: 15.06m | eta: 1798.3m
step 000093/010000 (0.94%) | loss: 6.144425 | gnorm: 2.24 | lrm: 0.47 | dt: 11004.18ms | tok/sec: 2,977 | bf16_mfu: 22.16 | epoch: 1 pq:0 rg:0 | total time: 15.25m | eta: 1798.3m
step 000094/010000 (0.95%) | loss: 6.126758 | gnorm: 2.47 | lrm: 0.47 | dt: 10963.28ms | tok/sec: 2,988 | bf16_mfu: 22.24 | epoch: 1 pq:0 rg:0 | total time: 15.43m | eta: 1798.3m
step 000095/010000 (0.96%) | loss: 6.091170 | gnorm: 2.91 | lrm: 0.48 | dt: 10973.50ms | tok/sec: 2,986 | bf16_mfu: 22.22 | epoch: 1 pq:0 rg:0 | total time: 15.61m | eta: 1798.2m
step 000096/010000 (0.97%) | loss: 6.064464 | gnorm: 2.73 | lrm: 0.48 | dt: 10980.95ms | tok/sec: 2,984 | bf16_mfu: 22.20 | epoch: 1 pq:0 rg:0 | total time: 15.80m | eta: 1798.2m
step 000097/010000 (0.98%) | loss: 6.040806 | gnorm: 2.92 | lrm: 0.49 | dt: 11015.80ms | tok/sec: 2,974 | bf16_mfu: 22.13 | epoch: 1 pq:0 rg:0 | total time: 15.98m | eta: 1798.3m
step 000098/010000 (0.99%) | loss: 5.999317 | gnorm: 3.17 | lrm: 0.49 | dt: 11028.77ms | tok/sec: 2,971 | bf16_mfu: 22.11 | epoch: 1 pq:0 rg:0 | total time: 16.16m | eta: 1798.3m
step 000099/010000 (1.00%) | loss: 6.016466 | gnorm: 2.97 | lrm: 0.50 | dt: 11040.14ms | tok/sec: 2,968 | bf16_mfu: 22.09 | epoch: 1 pq:0 rg:0 | total time: 16.35m | eta: 1798.4m
step 000100/010000 (1.01%) | loss: 6.016445 | gnorm: 3.66 | lrm: 0.51 | dt: 11047.15ms | tok/sec: 2,966 | bf16_mfu: 22.07 | epoch: 1 pq:0 rg:0 | total time: 16.53m | eta: 1798.5m
```
