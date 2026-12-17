# 执行指南

## 1. 环境准备

针对CUDA环境, 安装 Python 编译依赖：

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

METAL预训练日志：

```
/Users/a58/Documents/code/nanochat/.venv/bin/python -B train_gpt2.py \
  --data-dir ~/Documents/datasets/p19 \
  --tokenizer-dir ~/.cache/nanochat/tokenizer \
  --depth 12 \
  --aspect-ratio 64 \
  --head-dim 64 \
  --max-seq-len 1024 \
  --device-batch-size 8 \
  --total-batch-size 32768 \
  --optimizer-state mini \
  --grad-dtype fp32 \
  --matrix-lr 0.0024 \
  --warmup-steps 200\
  --max-norm 1.0 \
  --eval-every 200 \
  --eval-tokens 524288 \
  --num-iterations 10000 \
  --save-every 1000 \
  --model-out '/Users/a58/Documents/code/autograd/checkpoints/gpt2_d12/model_{step:06d}.gguf'
Dataset source (100.0%): /Users/a58/Documents/datasets/p19 -> 23 train file(s)
Validation source: /Users/a58/Documents/datasets/p19 -> 1 val file(s)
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
Optimizer & precision   : state=mini, grad=fp32, fp16_gemm=True
[MODEL-WEIGHT-MEMORY] weight_bytes=541212672 weight_grad_bytes=541212672 weight_mib=516.14 weight_grad_mib=516.14 weight_gib=0.5040 weight_grad_gib=0.5040
Training arena need 578814208
[ARENA-TRAIN-ALLOC] bytes=578814208 buffer_id=37071644288
[OPTIMIZER-STATE-TOTAL] state_mode=mini total_bytes=140324800 m_bytes=135413760 v_bytes=681664 meta_bytes=4229376 param_bytes=541212672 bytes_per_param=0.259278
Step 00000 | Validation bpb: 3.902905
step 00000/10000 (0.00%) | loss: 10.626327 | gnorm: 8.12 | lrm: 0.01 | dt: 20958.44ms | tok/sec: 1,563 | bf16_mfu: 11.63 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 00001/10000 (0.01%) | loss: 10.595090 | gnorm: 7.54 | lrm: 0.01 | dt: 21456.34ms | tok/sec: 1,527 | bf16_mfu: 11.36 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 00002/10000 (0.02%) | loss: 10.558018 | gnorm: 8.42 | lrm: 0.01 | dt: 21187.02ms | tok/sec: 1,546 | bf16_mfu: 11.51 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 00003/10000 (0.03%) | loss: 10.517441 | gnorm: 8.94 | lrm: 0.02 | dt: 21043.28ms | tok/sec: 1,557 | bf16_mfu: 11.59 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 00004/10000 (0.04%) | loss: 10.448035 | gnorm: 8.71 | lrm: 0.03 | dt: 20925.20ms | tok/sec: 1,565 | bf16_mfu: 11.65 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 00005/10000 (0.05%) | loss: 10.369524 | gnorm: 8.63 | lrm: 0.03 | dt: 21016.45ms | tok/sec: 1,559 | bf16_mfu: 11.60 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 00006/10000 (0.06%) | loss: 10.263045 | gnorm: 9.95 | lrm: 0.04 | dt: 21119.70ms | tok/sec: 1,551 | bf16_mfu: 11.54 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 00007/10000 (0.07%) | loss: 10.141771 | gnorm: 11.16 | lrm: 0.04 | dt: 20884.73ms | tok/sec: 1,568 | bf16_mfu: 11.67 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 00008/10000 (0.08%) | loss: 10.003366 | gnorm: 11.03 | lrm: 0.04 | dt: 22011.84ms | tok/sec: 1,488 | bf16_mfu: 11.08 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 00009/10000 (0.09%) | loss: 9.849582 | gnorm: 10.10 | lrm: 0.05 | dt: 22580.17ms | tok/sec: 1,451 | bf16_mfu: 10.80 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 00010/10000 (0.10%) | loss: 9.687252 | gnorm: 12.30 | lrm: 0.06 | dt: 22274.26ms | tok/sec: 1,471 | bf16_mfu: 10.95 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 00011/10000 (0.11%) | loss: 9.521871 | gnorm: 21.69 | lrm: 0.06 | dt: 22263.33ms | tok/sec: 1,471 | bf16_mfu: 10.95 | epoch: 1 pq:0 rg:0 | total time: 0.37m | eta: 3706.5m
step 00012/10000 (0.12%) | loss: 9.359330 | gnorm: 23.94 | lrm: 0.07 | dt: 22105.39ms | tok/sec: 1,482 | bf16_mfu: 11.03 | epoch: 1 pq:0 rg:0 | total time: 0.74m | eta: 3693.0m
step 00013/10000 (0.13%) | loss: 9.201969 | gnorm: 25.25 | lrm: 0.07 | dt: 20902.92ms | tok/sec: 1,567 | bf16_mfu: 11.66 | epoch: 1 pq:0 rg:0 | total time: 1.09m | eta: 3621.5m
step 00014/10000 (0.14%) | loss: 9.048805 | gnorm: 36.65 | lrm: 0.07 | dt: 20912.55ms | tok/sec: 1,566 | bf16_mfu: 11.66 | epoch: 1 pq:0 rg:0 | total time: 1.44m | eta: 3586.0m
step 00015/10000 (0.15%) | loss: 8.890746 | gnorm: 34.98 | lrm: 0.08 | dt: 20900.05ms | tok/sec: 1,567 | bf16_mfu: 11.67 | epoch: 1 pq:0 rg:0 | total time: 1.78m | eta: 3564.1m
step 00016/10000 (0.16%) | loss: 8.758135 | gnorm: 21.90 | lrm: 0.09 | dt: 20935.40ms | tok/sec: 1,565 | bf16_mfu: 11.65 | epoch: 1 pq:0 rg:0 | total time: 2.13m | eta: 3550.4m
step 00017/10000 (0.17%) | loss: 8.623474 | gnorm: 20.38 | lrm: 0.09 | dt: 20899.27ms | tok/sec: 1,567 | bf16_mfu: 11.67 | epoch: 1 pq:0 rg:0 | total time: 2.48m | eta: 3539.7m
step 00018/10000 (0.18%) | loss: 8.490623 | gnorm: 14.53 | lrm: 0.10 | dt: 21158.28ms | tok/sec: 1,548 | bf16_mfu: 11.52 | epoch: 1 pq:0 rg:0 | total time: 2.83m | eta: 3536.9m
step 00019/10000 (0.19%) | loss: 8.349937 | gnorm: 13.58 | lrm: 0.10 | dt: 20981.13ms | tok/sec: 1,561 | bf16_mfu: 11.62 | epoch: 1 pq:0 rg:0 | total time: 3.18m | eta: 3531.4m
step 00020/10000 (0.20%) | loss: 8.200762 | gnorm: 12.03 | lrm: 0.10 | dt: 20897.06ms | tok/sec: 1,568 | bf16_mfu: 11.67 | epoch: 1 pq:0 rg:0 | total time: 3.53m | eta: 3525.5m
step 00021/10000 (0.21%) | loss: 8.043456 | gnorm: 10.00 | lrm: 0.11 | dt: 20912.19ms | tok/sec: 1,566 | bf16_mfu: 11.66 | epoch: 1 pq:0 rg:0 | total time: 3.88m | eta: 3520.9m
step 00022/10000 (0.22%) | loss: 7.879054 | gnorm: 12.14 | lrm: 0.12 | dt: 20907.56ms | tok/sec: 1,567 | bf16_mfu: 11.66 | epoch: 1 pq:0 rg:0 | total time: 4.23m | eta: 3516.9m
step 00023/10000 (0.23%) | loss: 7.737182 | gnorm: 10.93 | lrm: 0.12 | dt: 20899.73ms | tok/sec: 1,567 | bf16_mfu: 11.67 | epoch: 1 pq:0 rg:0 | total time: 4.58m | eta: 3513.4m
step 00024/10000 (0.24%) | loss: 7.607109 | gnorm: 13.94 | lrm: 0.12 | dt: 20904.44ms | tok/sec: 1,567 | bf16_mfu: 11.66 | epoch: 1 pq:0 rg:0 | total time: 4.93m | eta: 3510.4m
step 00025/10000 (0.25%) | loss: 7.497757 | gnorm: 19.44 | lrm: 0.13 | dt: 20898.69ms | tok/sec: 1,567 | bf16_mfu: 11.67 | epoch: 1 pq:0 rg:0 | total time: 5.27m | eta: 3507.6m
step 00026/10000 (0.26%) | loss: 7.383822 | gnorm: 14.15 | lrm: 0.14 | dt: 20993.81ms | tok/sec: 1,560 | bf16_mfu: 11.61 | epoch: 1 pq:0 rg:0 | total time: 5.62m | eta: 3506.2m
step 00027/10000 (0.27%) | loss: 7.291289 | gnorm: 8.30 | lrm: 0.14 | dt: 21754.51ms | tok/sec: 1,506 | bf16_mfu: 11.21 | epoch: 1 pq:0 rg:0 | total time: 5.99m | eta: 3512.3m
step 00028/10000 (0.28%) | loss: 7.233697 | gnorm: 11.02 | lrm: 0.14 | dt: 22371.06ms | tok/sec: 1,464 | bf16_mfu: 10.90 | epoch: 1 pq:0 rg:0 | total time: 6.36m | eta: 3523.4m
step 00029/10000 (0.29%) | loss: 7.173277 | gnorm: 9.13 | lrm: 0.15 | dt: 21594.16ms | tok/sec: 1,517 | bf16_mfu: 11.29 | epoch: 1 pq:0 rg:0 | total time: 6.72m | eta: 3526.5m
step 00030/10000 (0.30%) | loss: 7.105757 | gnorm: 10.02 | lrm: 0.15 | dt: 21996.19ms | tok/sec: 1,489 | bf16_mfu: 11.08 | epoch: 1 pq:0 rg:0 | total time: 7.09m | eta: 3532.6m
step 00031/10000 (0.31%) | loss: 7.055681 | gnorm: 8.64 | lrm: 0.16 | dt: 21879.25ms | tok/sec: 1,497 | bf16_mfu: 11.14 | epoch: 1 pq:0 rg:0 | total time: 7.45m | eta: 3537.2m
step 00032/10000 (0.32%) | loss: 7.014163 | gnorm: 9.76 | lrm: 0.17 | dt: 21719.78ms | tok/sec: 1,508 | bf16_mfu: 11.23 | epoch: 1 pq:0 rg:0 | total time: 7.81m | eta: 3540.1m
step 00033/10000 (0.33%) | loss: 6.970521 | gnorm: 7.49 | lrm: 0.17 | dt: 21129.77ms | tok/sec: 1,550 | bf16_mfu: 11.54 | epoch: 1 pq:0 rg:0 | total time: 8.17m | eta: 3538.4m
step 00034/10000 (0.34%) | loss: 6.930611 | gnorm: 6.82 | lrm: 0.17 | dt: 21323.21ms | tok/sec: 1,536 | bf16_mfu: 11.43 | epoch: 1 pq:0 rg:0 | total time: 8.52m | eta: 3538.2m
step 00035/10000 (0.35%) | loss: 6.969925 | gnorm: 9.51 | lrm: 0.18 | dt: 22183.23ms | tok/sec: 1,477 | bf16_mfu: 10.99 | epoch: 1 pq:0 rg:0 | total time: 8.89m | eta: 3543.7m
step 00036/10000 (0.36%) | loss: 7.091849 | gnorm: 11.15 | lrm: 0.18 | dt: 22016.66ms | tok/sec: 1,488 | bf16_mfu: 11.07 | epoch: 1 pq:0 rg:0 | total time: 9.26m | eta: 3547.7m
step 00037/10000 (0.37%) | loss: 7.207589 | gnorm: 12.06 | lrm: 0.19 | dt: 22109.36ms | tok/sec: 1,482 | bf16_mfu: 11.03 | epoch: 1 pq:0 rg:0 | total time: 9.63m | eta: 3551.9m
step 00038/10000 (0.38%) | loss: 7.293892 | gnorm: 10.44 | lrm: 0.20 | dt: 22045.80ms | tok/sec: 1,486 | bf16_mfu: 11.06 | epoch: 1 pq:0 rg:0 | total time: 9.99m | eta: 3555.5m
step 00039/10000 (0.39%) | loss: 7.329982 | gnorm: 13.69 | lrm: 0.20 | dt: 22065.07ms | tok/sec: 1,485 | bf16_mfu: 11.05 | epoch: 1 pq:0 rg:0 | total time: 10.36m | eta: 3558.8m
step 00040/10000 (0.40%) | loss: 7.405187 | gnorm: 42.44 | lrm: 0.20 | dt: 22147.03ms | tok/sec: 1,479 | bf16_mfu: 11.01 | epoch: 1 pq:0 rg:0 | total time: 10.73m | eta: 3562.4m
step 00041/10000 (0.41%) | loss: 7.456589 | gnorm: 42.39 | lrm: 0.21 | dt: 22030.09ms | tok/sec: 1,487 | bf16_mfu: 11.07 | epoch: 1 pq:0 rg:0 | total time: 11.10m | eta: 3565.1m
step 00042/10000 (0.42%) | loss: 7.473110 | gnorm: 26.84 | lrm: 0.21 | dt: 22084.03ms | tok/sec: 1,483 | bf16_mfu: 11.04 | epoch: 1 pq:0 rg:0 | total time: 11.47m | eta: 3567.9m
step 00043/10000 (0.43%) | loss: 7.464512 | gnorm: 16.08 | lrm: 0.22 | dt: 21638.40ms | tok/sec: 1,514 | bf16_mfu: 11.27 | epoch: 1 pq:0 rg:0 | total time: 11.83m | eta: 3568.2m
step 00044/10000 (0.44%) | loss: 7.437279 | gnorm: 10.16 | lrm: 0.23 | dt: 22167.73ms | tok/sec: 1,478 | bf16_mfu: 11.00 | epoch: 1 pq:0 rg:0 | total time: 12.20m | eta: 3571.1m
step 00045/10000 (0.45%) | loss: 7.417034 | gnorm: 9.18 | lrm: 0.23 | dt: 21643.90ms | tok/sec: 1,513 | bf16_mfu: 11.27 | epoch: 1 pq:0 rg:0 | total time: 12.56m | eta: 3571.3m
step 00046/10000 (0.46%) | loss: 7.390281 | gnorm: 10.30 | lrm: 0.23 | dt: 20916.89ms | tok/sec: 1,566 | bf16_mfu: 11.66 | epoch: 1 pq:0 rg:0 | total time: 12.90m | eta: 3568.2m
step 00047/10000 (0.47%) | loss: 7.358241 | gnorm: 13.79 | lrm: 0.24 | dt: 21112.59ms | tok/sec: 1,552 | bf16_mfu: 11.55 | epoch: 1 pq:0 rg:0 | total time: 13.26m | eta: 3566.0m
step 00048/10000 (0.48%) | loss: 7.341421 | gnorm: 9.09 | lrm: 0.24 | dt: 21688.82ms | tok/sec: 1,510 | bf16_mfu: 11.24 | epoch: 1 pq:0 rg:0 | total time: 13.62m | eta: 3566.5m
step 00049/10000 (0.49%) | loss: 7.319311 | gnorm: 7.38 | lrm: 0.25 | dt: 22463.41ms | tok/sec: 1,458 | bf16_mfu: 10.85 | epoch: 1 pq:0 rg:0 | total time: 13.99m | eta: 3570.3m
step 00050/10000 (0.50%) | loss: 7.296598 | gnorm: 6.86 | lrm: 0.26 | dt: 21683.97ms | tok/sec: 1,511 | bf16_mfu: 11.24 | epoch: 1 pq:0 rg:0 | total time: 14.35m | eta: 3570.5m
step 00051/10000 (0.51%) | loss: 7.266810 | gnorm: 8.42 | lrm: 0.26 | dt: 22580.37ms | tok/sec: 1,451 | bf16_mfu: 10.80 | epoch: 1 pq:0 rg:0 | total time: 14.73m | eta: 3574.4m
step 00052/10000 (0.52%) | loss: 7.227585 | gnorm: 5.40 | lrm: 0.27 | dt: 21820.24ms | tok/sec: 1,501 | bf16_mfu: 11.17 | epoch: 1 pq:0 rg:0 | total time: 15.09m | eta: 3575.1m
step 00053/10000 (0.53%) | loss: 7.187240 | gnorm: 4.55 | lrm: 0.27 | dt: 21122.06ms | tok/sec: 1,551 | bf16_mfu: 11.54 | epoch: 1 pq:0 rg:0 | total time: 15.45m | eta: 3573.1m
step 00054/10000 (0.54%) | loss: 7.140205 | gnorm: 5.76 | lrm: 0.28 | dt: 21955.68ms | tok/sec: 1,492 | bf16_mfu: 11.11 | epoch: 1 pq:0 rg:0 | total time: 15.81m | eta: 3574.2m
step 00055/10000 (0.55%) | loss: 7.105925 | gnorm: 10.14 | lrm: 0.28 | dt: 22346.78ms | tok/sec: 1,466 | bf16_mfu: 10.91 | epoch: 1 pq:0 rg:0 | total time: 16.18m | eta: 3576.7m
step 00056/10000 (0.56%) | loss: 7.089867 | gnorm: 6.93 | lrm: 0.28 | dt: 21836.10ms | tok/sec: 1,500 | bf16_mfu: 11.17 | epoch: 1 pq:0 rg:0 | total time: 16.55m | eta: 3577.3m
step 00057/10000 (0.57%) | loss: 7.095584 | gnorm: 8.74 | lrm: 0.29 | dt: 21738.09ms | tok/sec: 1,507 | bf16_mfu: 11.22 | epoch: 1 pq:0 rg:0 | total time: 16.91m | eta: 3577.5m
step 00058/10000 (0.58%) | loss: 7.077800 | gnorm: 7.93 | lrm: 0.29 | dt: 21993.91ms | tok/sec: 1,489 | bf16_mfu: 11.09 | epoch: 1 pq:0 rg:0 | total time: 17.28m | eta: 3578.5m
step 00059/10000 (0.59%) | loss: 7.077114 | gnorm: 13.10 | lrm: 0.30 | dt: 21657.88ms | tok/sec: 1,512 | bf16_mfu: 11.26 | epoch: 1 pq:0 rg:0 | total time: 17.64m | eta: 3578.4m
step 00060/10000 (0.60%) | loss: 7.061413 | gnorm: 7.74 | lrm: 0.30 | dt: 22038.79ms | tok/sec: 1,486 | bf16_mfu: 11.06 | epoch: 1 pq:0 rg:0 | total time: 18.01m | eta: 3579.5m
step 00061/10000 (0.61%) | loss: 7.013859 | gnorm: 5.80 | lrm: 0.31 | dt: 21810.93ms | tok/sec: 1,502 | bf16_mfu: 11.18 | epoch: 1 pq:0 rg:0 | total time: 18.37m | eta: 3579.8m
step 00062/10000 (0.62%) | loss: 6.976645 | gnorm: 5.77 | lrm: 0.32 | dt: 21930.66ms | tok/sec: 1,494 | bf16_mfu: 11.12 | epoch: 1 pq:0 rg:0 | total time: 18.73m | eta: 3580.4m
step 00063/10000 (0.63%) | loss: 6.938224 | gnorm: 8.04 | lrm: 0.32 | dt: 20924.60ms | tok/sec: 1,566 | bf16_mfu: 11.65 | epoch: 1 pq:0 rg:0 | total time: 19.08m | eta: 3577.9m
step 00064/10000 (0.64%) | loss: 6.918637 | gnorm: 6.58 | lrm: 0.33 | dt: 20906.25ms | tok/sec: 1,567 | bf16_mfu: 11.66 | epoch: 1 pq:0 rg:0 | total time: 19.43m | eta: 3575.4m
step 00065/10000 (0.65%) | loss: 6.885192 | gnorm: 5.79 | lrm: 0.33 | dt: 21020.88ms | tok/sec: 1,558 | bf16_mfu: 11.60 | epoch: 1 pq:0 rg:0 | total time: 19.78m | eta: 3573.3m
step 00066/10000 (0.66%) | loss: 6.848130 | gnorm: 9.88 | lrm: 0.34 | dt: 20913.05ms | tok/sec: 1,566 | bf16_mfu: 11.66 | epoch: 1 pq:0 rg:0 | total time: 20.13m | eta: 3571.0m
step 00067/10000 (0.67%) | loss: 6.821154 | gnorm: 7.64 | lrm: 0.34 | dt: 20916.64ms | tok/sec: 1,566 | bf16_mfu: 11.66 | epoch: 1 pq:0 rg:0 | total time: 20.48m | eta: 3568.8m
step 00068/10000 (0.68%) | loss: 6.804520 | gnorm: 6.76 | lrm: 0.34 | dt: 20906.37ms | tok/sec: 1,567 | bf16_mfu: 11.66 | epoch: 1 pq:0 rg:0 | total time: 20.83m | eta: 3566.5m
step 00069/10000 (0.69%) | loss: 6.772249 | gnorm: 5.02 | lrm: 0.35 | dt: 20917.76ms | tok/sec: 1,566 | bf16_mfu: 11.66 | epoch: 1 pq:0 rg:0 | total time: 21.18m | eta: 3564.4m
step 00070/10000 (0.70%) | loss: 6.745879 | gnorm: 4.63 | lrm: 0.35 | dt: 20906.08ms | tok/sec: 1,567 | bf16_mfu: 11.66 | epoch: 1 pq:0 rg:0 | total time: 21.52m | eta: 3562.3m
step 00071/10000 (0.71%) | loss: 6.715627 | gnorm: 6.37 | lrm: 0.36 | dt: 20899.69ms | tok/sec: 1,567 | bf16_mfu: 11.67 | epoch: 1 pq:0 rg:0 | total time: 21.87m | eta: 3560.3m
step 00072/10000 (0.72%) | loss: 6.689509 | gnorm: 6.76 | lrm: 0.36 | dt: 20915.21ms | tok/sec: 1,566 | bf16_mfu: 11.66 | epoch: 1 pq:0 rg:0 | total time: 22.22m | eta: 3558.3m
step 00073/10000 (0.73%) | loss: 6.673525 | gnorm: 10.61 | lrm: 0.37 | dt: 20909.42ms | tok/sec: 1,567 | bf16_mfu: 11.66 | epoch: 1 pq:0 rg:0 | total time: 22.57m | eta: 3556.4m
step 00074/10000 (0.74%) | loss: 6.658146 | gnorm: 5.88 | lrm: 0.38 | dt: 20899.70ms | tok/sec: 1,567 | bf16_mfu: 11.67 | epoch: 1 pq:0 rg:0 | total time: 22.92m | eta: 3554.5m
step 00075/10000 (0.75%) | loss: 6.631106 | gnorm: 7.78 | lrm: 0.38 | dt: 20911.57ms | tok/sec: 1,566 | bf16_mfu: 11.66 | epoch: 1 pq:0 rg:0 | total time: 23.27m | eta: 3552.7m
step 00076/10000 (0.76%) | loss: 6.615138 | gnorm: 4.98 | lrm: 0.39 | dt: 21246.78ms | tok/sec: 1,542 | bf16_mfu: 11.48 | epoch: 1 pq:0 rg:0 | total time: 23.62m | eta: 3551.7m
step 00077/10000 (0.77%) | loss: 6.585491 | gnorm: 6.80 | lrm: 0.39 | dt: 21016.62ms | tok/sec: 1,559 | bf16_mfu: 11.60 | epoch: 1 pq:0 rg:0 | total time: 23.97m | eta: 3550.3m
step 00078/10000 (0.78%) | loss: 6.545147 | gnorm: 8.53 | lrm: 0.40 | dt: 20909.78ms | tok/sec: 1,567 | bf16_mfu: 11.66 | epoch: 1 pq:0 rg:0 | total time: 24.32m | eta: 3548.5m
step 00079/10000 (0.79%) | loss: 6.502439 | gnorm: 5.90 | lrm: 0.40 | dt: 20912.66ms | tok/sec: 1,566 | bf16_mfu: 11.66 | epoch: 1 pq:0 rg:0 | total time: 24.67m | eta: 3546.9m
step 00080/10000 (0.80%) | loss: 6.471248 | gnorm: 4.45 | lrm: 0.41 | dt: 21413.72ms | tok/sec: 1,530 | bf16_mfu: 11.39 | epoch: 1 pq:0 rg:0 | total time: 25.03m | eta: 3546.4m
step 00081/10000 (0.81%) | loss: 6.567881 | gnorm: 9.98 | lrm: 0.41 | dt: 21137.99ms | tok/sec: 1,550 | bf16_mfu: 11.53 | epoch: 1 pq:0 rg:0 | total time: 25.38m | eta: 3545.4m
step 00082/10000 (0.82%) | loss: 6.605116 | gnorm: 6.96 | lrm: 0.41 | dt: 21004.25ms | tok/sec: 1,560 | bf16_mfu: 11.61 | epoch: 1 pq:0 rg:0 | total time: 25.73m | eta: 3544.0m
step 00083/10000 (0.83%) | loss: 6.692387 | gnorm: 13.03 | lrm: 0.42 | dt: 21063.89ms | tok/sec: 1,555 | bf16_mfu: 11.58 | epoch: 1 pq:0 rg:0 | total time: 26.08m | eta: 3542.8m
step 00084/10000 (0.84%) | loss: 6.769306 | gnorm: 8.16 | lrm: 0.42 | dt: 21149.47ms | tok/sec: 1,549 | bf16_mfu: 11.53 | epoch: 1 pq:0 rg:0 | total time: 26.43m | eta: 3541.8m
step 00085/10000 (0.85%) | loss: 6.827531 | gnorm: 18.88 | lrm: 0.43 | dt: 21290.91ms | tok/sec: 1,539 | bf16_mfu: 11.45 | epoch: 1 pq:0 rg:0 | total time: 26.79m | eta: 3541.1m
step 00086/10000 (0.86%) | loss: 6.888155 | gnorm: 14.63 | lrm: 0.43 | dt: 20933.32ms | tok/sec: 1,565 | bf16_mfu: 11.65 | epoch: 1 pq:0 rg:0 | total time: 27.13m | eta: 3539.7m
step 00087/10000 (0.87%) | loss: 6.912739 | gnorm: 7.15 | lrm: 0.44 | dt: 20901.70ms | tok/sec: 1,567 | bf16_mfu: 11.67 | epoch: 1 pq:0 rg:0 | total time: 27.48m | eta: 3538.2m
step 00088/10000 (0.88%) | loss: 6.913915 | gnorm: 10.14 | lrm: 0.45 | dt: 21100.44ms | tok/sec: 1,552 | bf16_mfu: 11.56 | epoch: 1 pq:0 rg:0 | total time: 27.83m | eta: 3537.2m
step 00089/10000 (0.89%) | loss: 6.920604 | gnorm: 21.01 | lrm: 0.45 | dt: 20909.41ms | tok/sec: 1,567 | bf16_mfu: 11.66 | epoch: 1 pq:0 rg:0 | total time: 28.18m | eta: 3535.8m
step 00090/10000 (0.90%) | loss: 6.929754 | gnorm: 8.11 | lrm: 0.46 | dt: 20904.17ms | tok/sec: 1,567 | bf16_mfu: 11.66 | epoch: 1 pq:0 rg:0 | total time: 28.53m | eta: 3534.4m
step 00091/10000 (0.91%) | loss: 6.927937 | gnorm: 20.22 | lrm: 0.46 | dt: 20917.83ms | tok/sec: 1,566 | bf16_mfu: 11.66 | epoch: 1 pq:0 rg:0 | total time: 28.88m | eta: 3533.0m
step 00092/10000 (0.92%) | loss: 6.989260 | gnorm: 10.83 | lrm: 0.47 | dt: 20906.35ms | tok/sec: 1,567 | bf16_mfu: 11.66 | epoch: 1 pq:0 rg:0 | total time: 29.23m | eta: 3531.7m
step 00093/10000 (0.93%) | loss: 6.991548 | gnorm: 5.73 | lrm: 0.47 | dt: 21138.69ms | tok/sec: 1,550 | bf16_mfu: 11.53 | epoch: 1 pq:0 rg:0 | total time: 29.58m | eta: 3530.9m
step 00094/10000 (0.94%) | loss: 7.002012 | gnorm: 7.34 | lrm: 0.47 | dt: 20917.72ms | tok/sec: 1,566 | bf16_mfu: 11.66 | epoch: 1 pq:0 rg:0 | total time: 29.93m | eta: 3529.6m
step 00095/10000 (0.95%) | loss: 6.985938 | gnorm: 18.78 | lrm: 0.48 | dt: 21047.73ms | tok/sec: 1,556 | bf16_mfu: 11.58 | epoch: 1 pq:0 rg:0 | total time: 30.28m | eta: 3528.6m
step 00096/10000 (0.96%) | loss: 6.964805 | gnorm: 19.55 | lrm: 0.48 | dt: 21091.54ms | tok/sec: 1,553 | bf16_mfu: 11.56 | epoch: 1 pq:0 rg:0 | total time: 30.63m | eta: 3527.7m
step 00097/10000 (0.97%) | loss: 6.929052 | gnorm: 10.86 | lrm: 0.49 | dt: 24349.50ms | tok/sec: 1,345 | bf16_mfu: 10.01 | epoch: 1 pq:0 rg:0 | total time: 31.04m | eta: 3533.0m
step 00098/10000 (0.98%) | loss: 6.949854 | gnorm: 7.68 | lrm: 0.49 | dt: 22082.80ms | tok/sec: 1,483 | bf16_mfu: 11.04 | epoch: 1 pq:0 rg:0 | total time: 31.41m | eta: 3533.9m
step 00099/10000 (0.99%) | loss: 6.948923 | gnorm: 8.46 | lrm: 0.50 | dt: 20991.21ms | tok/sec: 1,561 | bf16_mfu: 11.62 | epoch: 1 pq:0 rg:0 | total time: 31.76m | eta: 3532.8m
step 00100/10000 (1.00%) | loss: 7.047500 | gnorm: 14.45 | lrm: 0.51 | dt: 21112.02ms | tok/sec: 1,552 | bf16_mfu: 11.55 | epoch: 1 pq:0 rg:0 | total time: 32.11m | eta: 3531.9m
```

CUDA(Tesla T4)预训练日志:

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
[ARENA-TRAIN-ALLOC] bytes=578814208 buffer_id=134882239971328
[OPTIMIZER-STATE-TOTAL] state_mode=mini total_bytes=140324800 m_bytes=135413760 v_bytes=681664 meta_bytes=4229376 param_bytes=541212672 bytes_per_param=0.259278
Step 00000 | Validation bpb: 3.627411
step 000000/010000 (0.01%) | loss: 10.409561 | gnorm: 2.14 | lrm: 0.01 | dt: 2165.83ms | tok/sec: 15,129 | bf16_mfu: 112.58 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000001/010000 (0.02%) | loss: 10.400827 | gnorm: 2.25 | lrm: 0.01 | dt: 2166.70ms | tok/sec: 15,123 | bf16_mfu: 112.53 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000002/010000 (0.03%) | loss: 10.385293 | gnorm: 2.38 | lrm: 0.01 | dt: 2181.75ms | tok/sec: 15,019 | bf16_mfu: 111.76 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000003/010000 (0.04%) | loss: 10.363381 | gnorm: 2.40 | lrm: 0.02 | dt: 2190.83ms | tok/sec: 14,956 | bf16_mfu: 111.29 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000004/010000 (0.05%) | loss: 10.335746 | gnorm: 2.57 | lrm: 0.03 | dt: 2199.52ms | tok/sec: 14,897 | bf16_mfu: 110.85 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000005/010000 (0.06%) | loss: 10.300511 | gnorm: 2.79 | lrm: 0.03 | dt: 2215.79ms | tok/sec: 14,788 | bf16_mfu: 110.04 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000006/010000 (0.07%) | loss: 10.253901 | gnorm: 3.26 | lrm: 0.04 | dt: 2216.21ms | tok/sec: 14,785 | bf16_mfu: 110.02 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000007/010000 (0.08%) | loss: 10.200101 | gnorm: 3.40 | lrm: 0.04 | dt: 2213.12ms | tok/sec: 14,806 | bf16_mfu: 110.17 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000008/010000 (0.09%) | loss: 10.134739 | gnorm: 3.76 | lrm: 0.04 | dt: 2224.32ms | tok/sec: 14,731 | bf16_mfu: 109.62 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000009/010000 (0.10%) | loss: 10.054013 | gnorm: 4.35 | lrm: 0.05 | dt: 2221.91ms | tok/sec: 14,747 | bf16_mfu: 109.74 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000010/010000 (0.11%) | loss: 9.960079 | gnorm: 4.87 | lrm: 0.06 | dt: 2223.64ms | tok/sec: 14,736 | bf16_mfu: 109.65 | epoch: 1 pq:0 rg:0 | total time: 0.04m | eta: 370.2m
step 000011/010000 (0.12%) | loss: 9.839658 | gnorm: 5.48 | lrm: 0.06 | dt: 2222.60ms | tok/sec: 14,743 | bf16_mfu: 109.70 | epoch: 1 pq:0 rg:0 | total time: 0.07m | eta: 370.1m
step 000012/010000 (0.13%) | loss: 9.709459 | gnorm: 5.56 | lrm: 0.07 | dt: 2219.76ms | tok/sec: 14,761 | bf16_mfu: 109.84 | epoch: 1 pq:0 rg:0 | total time: 0.11m | eta: 369.9m
step 000013/010000 (0.14%) | loss: 9.583372 | gnorm: 10.89 | lrm: 0.07 | dt: 2225.09ms | tok/sec: 14,726 | bf16_mfu: 109.58 | epoch: 1 pq:0 rg:0 | total time: 0.15m | eta: 370.0m
step 000014/010000 (0.15%) | loss: 9.461371 | gnorm: 21.10 | lrm: 0.07 | dt: 2226.78ms | tok/sec: 14,715 | bf16_mfu: 109.50 | epoch: 1 pq:0 rg:0 | total time: 0.19m | eta: 370.1m
step 000015/010000 (0.16%) | loss: 9.350549 | gnorm: 27.21 | lrm: 0.08 | dt: 2227.99ms | tok/sec: 14,707 | bf16_mfu: 109.44 | epoch: 1 pq:0 rg:0 | total time: 0.22m | eta: 370.2m
step 000016/010000 (0.17%) | loss: 9.244784 | gnorm: 32.98 | lrm: 0.09 | dt: 2238.28ms | tok/sec: 14,639 | bf16_mfu: 108.93 | epoch: 1 pq:0 rg:0 | total time: 0.26m | eta: 370.5m
step 000017/010000 (0.18%) | loss: 9.167035 | gnorm: 41.56 | lrm: 0.09 | dt: 2241.78ms | tok/sec: 14,616 | bf16_mfu: 108.76 | epoch: 1 pq:0 rg:0 | total time: 0.30m | eta: 370.7m
step 000018/010000 (0.19%) | loss: 9.075729 | gnorm: 41.95 | lrm: 0.10 | dt: 2239.08ms | tok/sec: 14,634 | bf16_mfu: 108.89 | epoch: 1 pq:0 rg:0 | total time: 0.33m | eta: 370.9m
step 000019/010000 (0.20%) | loss: 8.965268 | gnorm: 33.05 | lrm: 0.10 | dt: 2244.44ms | tok/sec: 14,599 | bf16_mfu: 108.63 | epoch: 1 pq:0 rg:0 | total time: 0.37m | eta: 371.1m
step 000020/010000 (0.21%) | loss: 8.860402 | gnorm: 26.94 | lrm: 0.10 | dt: 2249.27ms | tok/sec: 14,568 | bf16_mfu: 108.40 | epoch: 1 pq:0 rg:0 | total time: 0.41m | eta: 371.4m
step 000021/010000 (0.22%) | loss: 8.743831 | gnorm: 26.34 | lrm: 0.11 | dt: 2256.86ms | tok/sec: 14,519 | bf16_mfu: 108.04 | epoch: 1 pq:0 rg:0 | total time: 0.45m | eta: 371.7m
step 000022/010000 (0.23%) | loss: 8.639995 | gnorm: 23.88 | lrm: 0.12 | dt: 2253.00ms | tok/sec: 14,544 | bf16_mfu: 108.22 | epoch: 1 pq:0 rg:0 | total time: 0.48m | eta: 371.9m
step 000023/010000 (0.24%) | loss: 8.520179 | gnorm: 18.59 | lrm: 0.12 | dt: 2268.60ms | tok/sec: 14,444 | bf16_mfu: 107.48 | epoch: 1 pq:0 rg:0 | total time: 0.52m | eta: 372.2m
step 000024/010000 (0.25%) | loss: 8.416842 | gnorm: 14.49 | lrm: 0.12 | dt: 2268.62ms | tok/sec: 14,443 | bf16_mfu: 107.48 | epoch: 1 pq:0 rg:0 | total time: 0.56m | eta: 372.5m
step 000025/010000 (0.26%) | loss: 8.306316 | gnorm: 11.13 | lrm: 0.13 | dt: 2281.07ms | tok/sec: 14,365 | bf16_mfu: 106.89 | epoch: 1 pq:0 rg:0 | total time: 0.60m | eta: 372.9m
step 000026/010000 (0.27%) | loss: 8.192271 | gnorm: 10.25 | lrm: 0.14 | dt: 2290.82ms | tok/sec: 14,304 | bf16_mfu: 106.43 | epoch: 1 pq:0 rg:0 | total time: 0.64m | eta: 373.3m
step 000027/010000 (0.28%) | loss: 8.095806 | gnorm: 8.20 | lrm: 0.14 | dt: 2295.07ms | tok/sec: 14,277 | bf16_mfu: 106.24 | epoch: 1 pq:0 rg:0 | total time: 0.67m | eta: 373.7m
step 000028/010000 (0.29%) | loss: 7.995777 | gnorm: 7.83 | lrm: 0.14 | dt: 2305.88ms | tok/sec: 14,210 | bf16_mfu: 105.74 | epoch: 1 pq:0 rg:0 | total time: 0.71m | eta: 374.2m
step 000029/010000 (0.30%) | loss: 7.908982 | gnorm: 8.85 | lrm: 0.15 | dt: 2307.94ms | tok/sec: 14,197 | bf16_mfu: 105.64 | epoch: 1 pq:0 rg:0 | total time: 0.75m | eta: 374.6m
step 000030/010000 (0.31%) | loss: 7.819822 | gnorm: 7.29 | lrm: 0.15 | dt: 2322.99ms | tok/sec: 14,105 | bf16_mfu: 104.96 | epoch: 1 pq:0 rg:0 | total time: 0.79m | eta: 375.1m
step 000031/010000 (0.32%) | loss: 7.754710 | gnorm: 9.34 | lrm: 0.16 | dt: 2325.58ms | tok/sec: 14,090 | bf16_mfu: 104.84 | epoch: 1 pq:0 rg:0 | total time: 0.83m | eta: 375.6m
step 000032/010000 (0.33%) | loss: 7.685775 | gnorm: 10.19 | lrm: 0.17 | dt: 2328.78ms | tok/sec: 14,070 | bf16_mfu: 104.70 | epoch: 1 pq:0 rg:0 | total time: 0.87m | eta: 376.1m
step 000033/010000 (0.34%) | loss: 7.639399 | gnorm: 7.94 | lrm: 0.17 | dt: 2353.70ms | tok/sec: 13,921 | bf16_mfu: 103.59 | epoch: 1 pq:0 rg:0 | total time: 0.91m | eta: 376.7m
step 000034/010000 (0.35%) | loss: 7.570154 | gnorm: 5.80 | lrm: 0.17 | dt: 2356.76ms | tok/sec: 13,903 | bf16_mfu: 103.46 | epoch: 1 pq:0 rg:0 | total time: 0.95m | eta: 377.2m
step 000035/010000 (0.36%) | loss: 7.534162 | gnorm: 4.63 | lrm: 0.18 | dt: 2368.17ms | tok/sec: 13,836 | bf16_mfu: 102.96 | epoch: 1 pq:0 rg:0 | total time: 0.99m | eta: 377.8m
step 000036/010000 (0.37%) | loss: 7.484615 | gnorm: 5.36 | lrm: 0.18 | dt: 2377.92ms | tok/sec: 13,780 | bf16_mfu: 102.54 | epoch: 1 pq:0 rg:0 | total time: 1.03m | eta: 378.4m
step 000037/010000 (0.38%) | loss: 7.444419 | gnorm: 5.97 | lrm: 0.19 | dt: 2377.35ms | tok/sec: 13,783 | bf16_mfu: 102.56 | epoch: 1 pq:0 rg:0 | total time: 1.06m | eta: 378.9m
step 000038/010000 (0.39%) | loss: 7.396390 | gnorm: 3.57 | lrm: 0.20 | dt: 2397.83ms | tok/sec: 13,665 | bf16_mfu: 101.68 | epoch: 1 pq:0 rg:0 | total time: 1.10m | eta: 379.6m
step 000039/010000 (0.40%) | loss: 7.352910 | gnorm: 3.45 | lrm: 0.20 | dt: 2366.37ms | tok/sec: 13,847 | bf16_mfu: 103.04 | epoch: 1 pq:0 rg:0 | total time: 1.14m | eta: 380.0m
step 000040/010000 (0.41%) | loss: 7.317648 | gnorm: 4.46 | lrm: 0.20 | dt: 2365.66ms | tok/sec: 13,851 | bf16_mfu: 103.07 | epoch: 1 pq:0 rg:0 | total time: 1.18m | eta: 380.3m
step 000041/010000 (0.42%) | loss: 7.275700 | gnorm: 3.35 | lrm: 0.21 | dt: 2372.02ms | tok/sec: 13,814 | bf16_mfu: 102.79 | epoch: 1 pq:0 rg:0 | total time: 1.22m | eta: 380.7m
step 000042/010000 (0.43%) | loss: 7.245720 | gnorm: 2.77 | lrm: 0.21 | dt: 2379.27ms | tok/sec: 13,772 | bf16_mfu: 102.48 | epoch: 1 pq:0 rg:0 | total time: 1.26m | eta: 381.1m
step 000043/010000 (0.44%) | loss: 7.213214 | gnorm: 2.74 | lrm: 0.22 | dt: 2387.36ms | tok/sec: 13,725 | bf16_mfu: 102.13 | epoch: 1 pq:0 rg:0 | total time: 1.30m | eta: 381.5m
step 000044/010000 (0.45%) | loss: 7.191516 | gnorm: 2.31 | lrm: 0.23 | dt: 2398.50ms | tok/sec: 13,661 | bf16_mfu: 101.66 | epoch: 1 pq:0 rg:0 | total time: 1.34m | eta: 382.0m
step 000045/010000 (0.46%) | loss: 7.155736 | gnorm: 1.83 | lrm: 0.23 | dt: 2390.24ms | tok/sec: 13,709 | bf16_mfu: 102.01 | epoch: 1 pq:0 rg:0 | total time: 1.38m | eta: 382.3m
step 000046/010000 (0.47%) | loss: 7.129459 | gnorm: 3.67 | lrm: 0.23 | dt: 2408.87ms | tok/sec: 13,603 | bf16_mfu: 101.22 | epoch: 1 pq:0 rg:0 | total time: 1.42m | eta: 382.8m
step 000047/010000 (0.48%) | loss: 7.114984 | gnorm: 2.39 | lrm: 0.24 | dt: 2406.80ms | tok/sec: 13,614 | bf16_mfu: 101.31 | epoch: 1 pq:0 rg:0 | total time: 1.46m | eta: 383.1m
step 000048/010000 (0.49%) | loss: 7.086151 | gnorm: 3.77 | lrm: 0.24 | dt: 2410.59ms | tok/sec: 13,593 | bf16_mfu: 101.15 | epoch: 1 pq:0 rg:0 | total time: 1.50m | eta: 383.5m
step 000049/010000 (0.50%) | loss: 7.077924 | gnorm: 2.83 | lrm: 0.25 | dt: 2425.11ms | tok/sec: 13,511 | bf16_mfu: 100.54 | epoch: 1 pq:0 rg:0 | total time: 1.54m | eta: 384.0m
step 000050/010000 (0.51%) | loss: 7.056224 | gnorm: 3.49 | lrm: 0.26 | dt: 2419.38ms | tok/sec: 13,543 | bf16_mfu: 100.78 | epoch: 1 pq:0 rg:0 | total time: 1.58m | eta: 384.4m
step 000051/010000 (0.52%) | loss: 7.050580 | gnorm: 2.05 | lrm: 0.26 | dt: 2427.93ms | tok/sec: 13,496 | bf16_mfu: 100.42 | epoch: 1 pq:0 rg:0 | total time: 1.62m | eta: 384.7m
step 000052/010000 (0.53%) | loss: 7.036753 | gnorm: 2.57 | lrm: 0.27 | dt: 2429.92ms | tok/sec: 13,485 | bf16_mfu: 100.34 | epoch: 1 pq:0 rg:0 | total time: 1.66m | eta: 385.1m
step 000053/010000 (0.54%) | loss: 7.022195 | gnorm: 3.22 | lrm: 0.27 | dt: 2448.55ms | tok/sec: 13,382 | bf16_mfu: 99.58 | epoch: 1 pq:0 rg:0 | total time: 1.71m | eta: 385.6m
step 000054/010000 (0.55%) | loss: 7.000922 | gnorm: 2.85 | lrm: 0.28 | dt: 2461.05ms | tok/sec: 13,314 | bf16_mfu: 99.07 | epoch: 1 pq:0 rg:0 | total time: 1.75m | eta: 386.0m
step 000055/010000 (0.56%) | loss: 6.983020 | gnorm: 2.87 | lrm: 0.28 | dt: 2463.29ms | tok/sec: 13,302 | bf16_mfu: 98.98 | epoch: 1 pq:0 rg:0 | total time: 1.79m | eta: 386.5m
step 000056/010000 (0.57%) | loss: 6.970372 | gnorm: 2.17 | lrm: 0.28 | dt: 2481.41ms | tok/sec: 13,205 | bf16_mfu: 98.26 | epoch: 1 pq:0 rg:0 | total time: 1.83m | eta: 387.0m
step 000057/010000 (0.58%) | loss: 6.943769 | gnorm: 1.83 | lrm: 0.29 | dt: 2498.86ms | tok/sec: 13,113 | bf16_mfu: 97.57 | epoch: 1 pq:0 rg:0 | total time: 1.87m | eta: 387.5m
step 000058/010000 (0.59%) | loss: 6.930897 | gnorm: 2.63 | lrm: 0.29 | dt: 2507.99ms | tok/sec: 13,065 | bf16_mfu: 97.22 | epoch: 1 pq:0 rg:0 | total time: 1.91m | eta: 388.0m
step 000059/010000 (0.60%) | loss: 6.901564 | gnorm: 2.89 | lrm: 0.30 | dt: 2537.69ms | tok/sec: 12,912 | bf16_mfu: 96.08 | epoch: 1 pq:0 rg:0 | total time: 1.95m | eta: 388.6m
step 000060/010000 (0.61%) | loss: 6.880738 | gnorm: 1.90 | lrm: 0.30 | dt: 2564.36ms | tok/sec: 12,778 | bf16_mfu: 95.08 | epoch: 1 pq:0 rg:0 | total time: 2.00m | eta: 389.3m
step 000061/010000 (0.62%) | loss: 6.856787 | gnorm: 4.26 | lrm: 0.31 | dt: 2579.27ms | tok/sec: 12,704 | bf16_mfu: 94.53 | epoch: 1 pq:0 rg:0 | total time: 2.04m | eta: 390.0m
step 000062/010000 (0.63%) | loss: 6.849465 | gnorm: 3.40 | lrm: 0.32 | dt: 2605.40ms | tok/sec: 12,576 | bf16_mfu: 93.58 | epoch: 1 pq:0 rg:0 | total time: 2.08m | eta: 390.7m
step 000063/010000 (0.64%) | loss: 6.830814 | gnorm: 5.17 | lrm: 0.32 | dt: 2611.47ms | tok/sec: 12,547 | bf16_mfu: 93.37 | epoch: 1 pq:0 rg:0 | total time: 2.13m | eta: 391.5m
step 000064/010000 (0.65%) | loss: 6.804498 | gnorm: 3.33 | lrm: 0.33 | dt: 2627.62ms | tok/sec: 12,470 | bf16_mfu: 92.79 | epoch: 1 pq:0 rg:0 | total time: 2.17m | eta: 392.2m
step 000065/010000 (0.66%) | loss: 6.804770 | gnorm: 5.06 | lrm: 0.33 | dt: 2624.15ms | tok/sec: 12,487 | bf16_mfu: 92.91 | epoch: 1 pq:0 rg:0 | total time: 2.21m | eta: 392.9m
step 000066/010000 (0.67%) | loss: 6.789326 | gnorm: 3.09 | lrm: 0.34 | dt: 2623.60ms | tok/sec: 12,489 | bf16_mfu: 92.93 | epoch: 1 pq:0 rg:0 | total time: 2.26m | eta: 393.6m
step 000067/010000 (0.68%) | loss: 6.768951 | gnorm: 4.23 | lrm: 0.34 | dt: 2604.08ms | tok/sec: 12,583 | bf16_mfu: 93.63 | epoch: 1 pq:0 rg:0 | total time: 2.30m | eta: 394.2m
step 000068/010000 (0.69%) | loss: 6.750784 | gnorm: 2.10 | lrm: 0.34 | dt: 2602.75ms | tok/sec: 12,589 | bf16_mfu: 93.68 | epoch: 1 pq:0 rg:0 | total time: 2.35m | eta: 394.8m
step 000069/010000 (0.70%) | loss: 6.728569 | gnorm: 5.21 | lrm: 0.35 | dt: 2587.35ms | tok/sec: 12,664 | bf16_mfu: 94.24 | epoch: 1 pq:0 rg:0 | total time: 2.39m | eta: 395.3m
step 000070/010000 (0.71%) | loss: 6.703053 | gnorm: 3.51 | lrm: 0.35 | dt: 2575.68ms | tok/sec: 12,722 | bf16_mfu: 94.66 | epoch: 1 pq:0 rg:0 | total time: 2.43m | eta: 395.8m
step 000071/010000 (0.72%) | loss: 6.681662 | gnorm: 2.88 | lrm: 0.36 | dt: 2565.20ms | tok/sec: 12,774 | bf16_mfu: 95.05 | epoch: 1 pq:0 rg:0 | total time: 2.47m | eta: 396.2m
step 000072/010000 (0.73%) | loss: 6.651211 | gnorm: 2.67 | lrm: 0.36 | dt: 2561.65ms | tok/sec: 12,791 | bf16_mfu: 95.18 | epoch: 1 pq:0 rg:0 | total time: 2.52m | eta: 396.6m
step 000073/010000 (0.74%) | loss: 6.626327 | gnorm: 2.55 | lrm: 0.37 | dt: 2541.15ms | tok/sec: 12,894 | bf16_mfu: 95.95 | epoch: 1 pq:0 rg:0 | total time: 2.56m | eta: 397.0m
step 000074/010000 (0.75%) | loss: 6.612684 | gnorm: 3.28 | lrm: 0.38 | dt: 2534.54ms | tok/sec: 12,928 | bf16_mfu: 96.20 | epoch: 1 pq:0 rg:0 | total time: 2.60m | eta: 397.3m
step 000075/010000 (0.76%) | loss: 6.576062 | gnorm: 2.15 | lrm: 0.38 | dt: 2521.21ms | tok/sec: 12,996 | bf16_mfu: 96.71 | epoch: 1 pq:0 rg:0 | total time: 2.64m | eta: 397.5m
step 000076/010000 (0.77%) | loss: 6.543723 | gnorm: 2.77 | lrm: 0.39 | dt: 2527.87ms | tok/sec: 12,962 | bf16_mfu: 96.45 | epoch: 1 pq:0 rg:0 | total time: 2.69m | eta: 397.8m
step 000077/010000 (0.78%) | loss: 6.517145 | gnorm: 2.51 | lrm: 0.39 | dt: 2508.24ms | tok/sec: 13,064 | bf16_mfu: 97.21 | epoch: 1 pq:0 rg:0 | total time: 2.73m | eta: 398.0m
step 000078/010000 (0.79%) | loss: 6.493214 | gnorm: 2.28 | lrm: 0.40 | dt: 2514.16ms | tok/sec: 13,033 | bf16_mfu: 96.98 | epoch: 1 pq:0 rg:0 | total time: 2.77m | eta: 398.2m
step 000079/010000 (0.80%) | loss: 6.469992 | gnorm: 2.25 | lrm: 0.40 | dt: 2505.37ms | tok/sec: 13,079 | bf16_mfu: 97.32 | epoch: 1 pq:0 rg:0 | total time: 2.81m | eta: 398.4m
step 000080/010000 (0.81%) | loss: 6.434958 | gnorm: 2.97 | lrm: 0.41 | dt: 2503.70ms | tok/sec: 13,087 | bf16_mfu: 97.38 | epoch: 1 pq:0 rg:0 | total time: 2.85m | eta: 398.6m
step 000081/010000 (0.82%) | loss: 6.433768 | gnorm: 2.53 | lrm: 0.41 | dt: 2495.69ms | tok/sec: 13,129 | bf16_mfu: 97.70 | epoch: 1 pq:0 rg:0 | total time: 2.89m | eta: 398.8m
step 000082/010000 (0.83%) | loss: 6.405861 | gnorm: 2.71 | lrm: 0.41 | dt: 2500.01ms | tok/sec: 13,107 | bf16_mfu: 97.53 | epoch: 1 pq:0 rg:0 | total time: 2.94m | eta: 398.9m
step 000083/010000 (0.84%) | loss: 6.377793 | gnorm: 3.05 | lrm: 0.42 | dt: 2487.64ms | tok/sec: 13,172 | bf16_mfu: 98.01 | epoch: 1 pq:0 rg:0 | total time: 2.98m | eta: 399.0m
step 000084/010000 (0.85%) | loss: 6.340465 | gnorm: 2.59 | lrm: 0.42 | dt: 2493.83ms | tok/sec: 13,139 | bf16_mfu: 97.77 | epoch: 1 pq:0 rg:0 | total time: 3.02m | eta: 399.2m
step 000085/010000 (0.86%) | loss: 6.318330 | gnorm: 3.28 | lrm: 0.43 | dt: 2491.00ms | tok/sec: 13,154 | bf16_mfu: 97.88 | epoch: 1 pq:0 rg:0 | total time: 3.06m | eta: 399.3m
step 000086/010000 (0.87%) | loss: 6.297380 | gnorm: 2.30 | lrm: 0.43 | dt: 2496.94ms | tok/sec: 13,123 | bf16_mfu: 97.65 | epoch: 1 pq:0 rg:0 | total time: 3.10m | eta: 399.4m
step 000087/010000 (0.88%) | loss: 6.264082 | gnorm: 2.72 | lrm: 0.44 | dt: 2494.94ms | tok/sec: 13,133 | bf16_mfu: 97.73 | epoch: 1 pq:0 rg:0 | total time: 3.14m | eta: 399.6m
step 000088/010000 (0.89%) | loss: 6.243442 | gnorm: 2.29 | lrm: 0.45 | dt: 2495.73ms | tok/sec: 13,129 | bf16_mfu: 97.70 | epoch: 1 pq:0 rg:0 | total time: 3.19m | eta: 399.7m
step 000089/010000 (0.90%) | loss: 6.228754 | gnorm: 4.76 | lrm: 0.45 | dt: 2503.22ms | tok/sec: 13,090 | bf16_mfu: 97.40 | epoch: 1 pq:0 rg:0 | total time: 3.23m | eta: 399.8m
step 000090/010000 (0.91%) | loss: 6.203449 | gnorm: 3.35 | lrm: 0.46 | dt: 2504.19ms | tok/sec: 13,085 | bf16_mfu: 97.37 | epoch: 1 pq:0 rg:0 | total time: 3.27m | eta: 399.9m
step 000091/010000 (0.92%) | loss: 6.170404 | gnorm: 3.27 | lrm: 0.46 | dt: 2508.77ms | tok/sec: 13,061 | bf16_mfu: 97.19 | epoch: 1 pq:0 rg:0 | total time: 3.31m | eta: 400.1m
step 000092/010000 (0.93%) | loss: 6.166854 | gnorm: 3.55 | lrm: 0.47 | dt: 2523.27ms | tok/sec: 12,986 | bf16_mfu: 96.63 | epoch: 1 pq:0 rg:0 | total time: 3.35m | eta: 400.2m
step 000093/010000 (0.94%) | loss: 6.145806 | gnorm: 2.08 | lrm: 0.47 | dt: 2516.96ms | tok/sec: 13,018 | bf16_mfu: 96.87 | epoch: 1 pq:0 rg:0 | total time: 3.39m | eta: 400.4m
step 000094/010000 (0.95%) | loss: 6.128399 | gnorm: 2.65 | lrm: 0.47 | dt: 2530.24ms | tok/sec: 12,950 | bf16_mfu: 96.36 | epoch: 1 pq:0 rg:0 | total time: 3.44m | eta: 400.5m
step 000095/010000 (0.96%) | loss: 6.093229 | gnorm: 3.26 | lrm: 0.48 | dt: 2523.92ms | tok/sec: 12,983 | bf16_mfu: 96.60 | epoch: 1 pq:0 rg:0 | total time: 3.48m | eta: 400.7m
step 000096/010000 (0.97%) | loss: 6.066990 | gnorm: 2.96 | lrm: 0.48 | dt: 2546.77ms | tok/sec: 12,866 | bf16_mfu: 95.74 | epoch: 1 pq:0 rg:0 | total time: 3.52m | eta: 400.9m
step 000097/010000 (0.98%) | loss: 6.043959 | gnorm: 3.22 | lrm: 0.49 | dt: 2532.75ms | tok/sec: 12,937 | bf16_mfu: 96.27 | epoch: 1 pq:0 rg:0 | total time: 3.56m | eta: 401.0m
step 000098/010000 (0.99%) | loss: 6.001870 | gnorm: 2.71 | lrm: 0.49 | dt: 2547.80ms | tok/sec: 12,861 | bf16_mfu: 95.70 | epoch: 1 pq:0 rg:0 | total time: 3.61m | eta: 401.2m
step 000099/010000 (1.00%) | loss: 6.020368 | gnorm: 3.52 | lrm: 0.50 | dt: 2546.70ms | tok/sec: 12,866 | bf16_mfu: 95.74 | epoch: 1 pq:0 rg:0 | total time: 3.65m | eta: 401.4m
step 000100/010000 (1.01%) | loss: 6.020678 | gnorm: 3.62 | lrm: 0.51 | dt: 2550.08ms | tok/sec: 12,849 | bf16_mfu: 95.61 | epoch: 1 pq:0 rg:0 | total time: 3.69m | eta: 401.6m
```

CUDA(Tesla L4)预训练日志:

```
python -B train_gpt2.py \
  --device-type cuda \
  --use-fp16-gemm 1 \
  --use-bf16 1 \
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
Optimizer & precision   : state=mini, grad=bf16, fp16_gemm=False, bf16=True
[MODEL-WEIGHT-MEMORY] weight_bytes=270680064 weight_grad_bytes=270606336 weight_mib=258.14 weight_grad_mib=258.07 weight_gib=0.2521 weight_grad_gib=0.2520
Training arena need 343998720
[ARENA-TRAIN-ALLOC] bytes=343998720 buffer_id=139707602173952
[OPTIMIZER-STATE-TOTAL] state_mode=mini total_bytes=140324800 m_bytes=135413760 v_bytes=681664 meta_bytes=4229376 param_bytes=270680064 bytes_per_param=0.518416
Step 00000 | Validation bpb: 3.627411
step 000000/010000 (0.01%) | loss: 10.409506 | gnorm: 2.14 | lrm: 0.01 | dt: 928.65ms | tok/sec: 35,285 | bf16_mfu: 262.56 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000001/010000 (0.02%) | loss: 10.400778 | gnorm: 2.25 | lrm: 0.01 | dt: 910.28ms | tok/sec: 35,997 | bf16_mfu: 267.85 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000002/010000 (0.03%) | loss: 10.385242 | gnorm: 2.38 | lrm: 0.01 | dt: 934.50ms | tok/sec: 35,064 | bf16_mfu: 260.91 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000003/010000 (0.04%) | loss: 10.363312 | gnorm: 2.40 | lrm: 0.02 | dt: 931.81ms | tok/sec: 35,165 | bf16_mfu: 261.66 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000004/010000 (0.05%) | loss: 10.335677 | gnorm: 2.57 | lrm: 0.03 | dt: 920.95ms | tok/sec: 35,580 | bf16_mfu: 264.75 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000005/010000 (0.06%) | loss: 10.300453 | gnorm: 2.79 | lrm: 0.03 | dt: 923.62ms | tok/sec: 35,477 | bf16_mfu: 263.99 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000006/010000 (0.07%) | loss: 10.253853 | gnorm: 3.26 | lrm: 0.04 | dt: 932.25ms | tok/sec: 35,149 | bf16_mfu: 261.54 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000007/010000 (0.08%) | loss: 10.200041 | gnorm: 3.40 | lrm: 0.04 | dt: 929.70ms | tok/sec: 35,245 | bf16_mfu: 262.26 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000008/010000 (0.09%) | loss: 10.134671 | gnorm: 3.76 | lrm: 0.04 | dt: 930.68ms | tok/sec: 35,208 | bf16_mfu: 261.98 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000009/010000 (0.10%) | loss: 10.053917 | gnorm: 4.35 | lrm: 0.05 | dt: 924.53ms | tok/sec: 35,442 | bf16_mfu: 263.72 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000010/010000 (0.11%) | loss: 9.959964 | gnorm: 4.87 | lrm: 0.06 | dt: 926.67ms | tok/sec: 35,361 | bf16_mfu: 263.12 | epoch: 1 pq:0 rg:0 | total time: 0.02m | eta: 154.3m
step 000011/010000 (0.12%) | loss: 9.839507 | gnorm: 5.48 | lrm: 0.06 | dt: 937.55ms | tok/sec: 34,950 | bf16_mfu: 260.06 | epoch: 1 pq:0 rg:0 | total time: 0.03m | eta: 155.2m
step 000012/010000 (0.13%) | loss: 9.709243 | gnorm: 5.56 | lrm: 0.07 | dt: 936.74ms | tok/sec: 34,980 | bf16_mfu: 260.29 | epoch: 1 pq:0 rg:0 | total time: 0.05m | eta: 155.4m
step 000013/010000 (0.14%) | loss: 9.583093 | gnorm: 10.87 | lrm: 0.07 | dt: 937.24ms | tok/sec: 34,962 | bf16_mfu: 260.15 | epoch: 1 pq:0 rg:0 | total time: 0.06m | eta: 155.6m
step 000014/010000 (0.15%) | loss: 9.460985 | gnorm: 21.08 | lrm: 0.07 | dt: 931.31ms | tok/sec: 35,184 | bf16_mfu: 261.81 | epoch: 1 pq:0 rg:0 | total time: 0.08m | eta: 155.4m
step 000015/010000 (0.16%) | loss: 9.350104 | gnorm: 27.23 | lrm: 0.08 | dt: 933.56ms | tok/sec: 35,099 | bf16_mfu: 261.17 | epoch: 1 pq:0 rg:0 | total time: 0.09m | eta: 155.4m
step 000016/010000 (0.17%) | loss: 9.244331 | gnorm: 32.98 | lrm: 0.09 | dt: 941.12ms | tok/sec: 34,818 | bf16_mfu: 259.08 | epoch: 1 pq:0 rg:0 | total time: 0.11m | eta: 155.6m
step 000017/010000 (0.18%) | loss: 9.166663 | gnorm: 41.60 | lrm: 0.09 | dt: 936.00ms | tok/sec: 35,008 | bf16_mfu: 260.49 | epoch: 1 pq:0 rg:0 | total time: 0.12m | eta: 155.6m
step 000018/010000 (0.19%) | loss: 9.075632 | gnorm: 42.02 | lrm: 0.10 | dt: 932.36ms | tok/sec: 35,145 | bf16_mfu: 261.51 | epoch: 1 pq:0 rg:0 | total time: 0.14m | eta: 155.5m
step 000019/010000 (0.20%) | loss: 8.965197 | gnorm: 32.99 | lrm: 0.10 | dt: 934.18ms | tok/sec: 35,076 | bf16_mfu: 261.00 | epoch: 1 pq:0 rg:0 | total time: 0.16m | eta: 155.5m
step 000020/010000 (0.21%) | loss: 8.860580 | gnorm: 27.03 | lrm: 0.10 | dt: 936.27ms | tok/sec: 34,998 | bf16_mfu: 260.42 | epoch: 1 pq:0 rg:0 | total time: 0.17m | eta: 155.5m
step 000021/010000 (0.22%) | loss: 8.744313 | gnorm: 26.47 | lrm: 0.11 | dt: 936.77ms | tok/sec: 34,979 | bf16_mfu: 260.28 | epoch: 1 pq:0 rg:0 | total time: 0.19m | eta: 155.5m
step 000022/010000 (0.23%) | loss: 8.640595 | gnorm: 23.92 | lrm: 0.12 | dt: 945.55ms | tok/sec: 34,655 | bf16_mfu: 257.86 | epoch: 1 pq:0 rg:0 | total time: 0.20m | eta: 155.6m
step 000023/010000 (0.24%) | loss: 8.520868 | gnorm: 18.61 | lrm: 0.12 | dt: 939.66ms | tok/sec: 34,872 | bf16_mfu: 259.48 | epoch: 1 pq:0 rg:0 | total time: 0.22m | eta: 155.7m
step 000024/010000 (0.25%) | loss: 8.417571 | gnorm: 14.47 | lrm: 0.12 | dt: 941.92ms | tok/sec: 34,788 | bf16_mfu: 258.86 | epoch: 1 pq:0 rg:0 | total time: 0.23m | eta: 155.7m
step 000025/010000 (0.26%) | loss: 8.307130 | gnorm: 11.15 | lrm: 0.13 | dt: 937.82ms | tok/sec: 34,940 | bf16_mfu: 259.99 | epoch: 1 pq:0 rg:0 | total time: 0.25m | eta: 155.7m
step 000026/010000 (0.27%) | loss: 8.193215 | gnorm: 10.30 | lrm: 0.14 | dt: 940.00ms | tok/sec: 34,859 | bf16_mfu: 259.38 | epoch: 1 pq:0 rg:0 | total time: 0.27m | eta: 155.7m
step 000027/010000 (0.28%) | loss: 8.096771 | gnorm: 8.23 | lrm: 0.14 | dt: 939.56ms | tok/sec: 34,875 | bf16_mfu: 259.51 | epoch: 1 pq:0 rg:0 | total time: 0.28m | eta: 155.7m
step 000028/010000 (0.29%) | loss: 7.996729 | gnorm: 7.81 | lrm: 0.14 | dt: 934.97ms | tok/sec: 35,047 | bf16_mfu: 260.78 | epoch: 1 pq:0 rg:0 | total time: 0.30m | eta: 155.7m
step 000029/010000 (0.30%) | loss: 7.909858 | gnorm: 8.84 | lrm: 0.15 | dt: 940.18ms | tok/sec: 34,852 | bf16_mfu: 259.34 | epoch: 1 pq:0 rg:0 | total time: 0.31m | eta: 155.7m
step 000030/010000 (0.31%) | loss: 7.820607 | gnorm: 7.34 | lrm: 0.15 | dt: 948.74ms | tok/sec: 34,538 | bf16_mfu: 256.99 | epoch: 1 pq:0 rg:0 | total time: 0.33m | eta: 155.8m
step 000031/010000 (0.32%) | loss: 7.755423 | gnorm: 9.36 | lrm: 0.16 | dt: 942.65ms | tok/sec: 34,761 | bf16_mfu: 258.66 | epoch: 1 pq:0 rg:0 | total time: 0.34m | eta: 155.8m
step 000032/010000 (0.33%) | loss: 7.686541 | gnorm: 10.35 | lrm: 0.17 | dt: 945.84ms | tok/sec: 34,644 | bf16_mfu: 257.78 | epoch: 1 pq:0 rg:0 | total time: 0.36m | eta: 155.9m
step 000033/010000 (0.34%) | loss: 7.640219 | gnorm: 8.02 | lrm: 0.17 | dt: 950.72ms | tok/sec: 34,466 | bf16_mfu: 256.46 | epoch: 1 pq:0 rg:0 | total time: 0.38m | eta: 155.9m
step 000034/010000 (0.35%) | loss: 7.570971 | gnorm: 5.81 | lrm: 0.17 | dt: 950.71ms | tok/sec: 34,466 | bf16_mfu: 256.46 | epoch: 1 pq:0 rg:0 | total time: 0.39m | eta: 156.0m
step 000035/010000 (0.36%) | loss: 7.535014 | gnorm: 4.65 | lrm: 0.18 | dt: 941.62ms | tok/sec: 34,799 | bf16_mfu: 258.94 | epoch: 1 pq:0 rg:0 | total time: 0.41m | eta: 156.0m
step 000036/010000 (0.37%) | loss: 7.485476 | gnorm: 5.32 | lrm: 0.18 | dt: 954.31ms | tok/sec: 34,337 | bf16_mfu: 255.50 | epoch: 1 pq:0 rg:0 | total time: 0.42m | eta: 156.1m
step 000037/010000 (0.38%) | loss: 7.445300 | gnorm: 6.04 | lrm: 0.19 | dt: 946.40ms | tok/sec: 34,623 | bf16_mfu: 257.63 | epoch: 1 pq:0 rg:0 | total time: 0.44m | eta: 156.1m
step 000038/010000 (0.39%) | loss: 7.397226 | gnorm: 3.66 | lrm: 0.20 | dt: 947.73ms | tok/sec: 34,575 | bf16_mfu: 257.27 | epoch: 1 pq:0 rg:0 | total time: 0.45m | eta: 156.1m
step 000039/010000 (0.40%) | loss: 7.353696 | gnorm: 3.45 | lrm: 0.20 | dt: 948.23ms | tok/sec: 34,556 | bf16_mfu: 257.13 | epoch: 1 pq:0 rg:0 | total time: 0.47m | eta: 156.1m
step 000040/010000 (0.41%) | loss: 7.318437 | gnorm: 4.50 | lrm: 0.20 | dt: 946.65ms | tok/sec: 34,614 | bf16_mfu: 257.56 | epoch: 1 pq:0 rg:0 | total time: 0.49m | eta: 156.2m
step 000041/010000 (0.42%) | loss: 7.276485 | gnorm: 3.44 | lrm: 0.21 | dt: 949.55ms | tok/sec: 34,509 | bf16_mfu: 256.78 | epoch: 1 pq:0 rg:0 | total time: 0.50m | eta: 156.2m
step 000042/010000 (0.43%) | loss: 7.246465 | gnorm: 2.74 | lrm: 0.21 | dt: 953.48ms | tok/sec: 34,366 | bf16_mfu: 255.72 | epoch: 1 pq:0 rg:0 | total time: 0.52m | eta: 156.2m
step 000043/010000 (0.44%) | loss: 7.213867 | gnorm: 2.75 | lrm: 0.22 | dt: 954.00ms | tok/sec: 34,348 | bf16_mfu: 255.58 | epoch: 1 pq:0 rg:0 | total time: 0.53m | eta: 156.3m
step 000044/010000 (0.45%) | loss: 7.192108 | gnorm: 2.31 | lrm: 0.23 | dt: 951.14ms | tok/sec: 34,451 | bf16_mfu: 256.35 | epoch: 1 pq:0 rg:0 | total time: 0.55m | eta: 156.3m
step 000045/010000 (0.46%) | loss: 7.156267 | gnorm: 1.80 | lrm: 0.23 | dt: 948.66ms | tok/sec: 34,541 | bf16_mfu: 257.02 | epoch: 1 pq:0 rg:0 | total time: 0.57m | eta: 156.3m
step 000046/010000 (0.47%) | loss: 7.130075 | gnorm: 3.79 | lrm: 0.23 | dt: 957.25ms | tok/sec: 34,231 | bf16_mfu: 254.71 | epoch: 1 pq:0 rg:0 | total time: 0.58m | eta: 156.4m
step 000047/010000 (0.48%) | loss: 7.115765 | gnorm: 2.52 | lrm: 0.24 | dt: 954.94ms | tok/sec: 34,314 | bf16_mfu: 255.33 | epoch: 1 pq:0 rg:0 | total time: 0.60m | eta: 156.4m
step 000048/010000 (0.49%) | loss: 7.087021 | gnorm: 3.83 | lrm: 0.24 | dt: 947.87ms | tok/sec: 34,570 | bf16_mfu: 257.23 | epoch: 1 pq:0 rg:0 | total time: 0.61m | eta: 156.4m
step 000049/010000 (0.50%) | loss: 7.078869 | gnorm: 2.88 | lrm: 0.25 | dt: 956.00ms | tok/sec: 34,276 | bf16_mfu: 255.04 | epoch: 1 pq:0 rg:0 | total time: 0.63m | eta: 156.5m
step 000050/010000 (0.51%) | loss: 7.057301 | gnorm: 3.63 | lrm: 0.26 | dt: 953.56ms | tok/sec: 34,363 | bf16_mfu: 255.70 | epoch: 1 pq:0 rg:0 | total time: 0.64m | eta: 156.5m
step 000051/010000 (0.52%) | loss: 7.051846 | gnorm: 2.02 | lrm: 0.26 | dt: 961.27ms | tok/sec: 34,088 | bf16_mfu: 253.65 | epoch: 1 pq:0 rg:0 | total time: 0.66m | eta: 156.5m
step 000052/010000 (0.53%) | loss: 7.038387 | gnorm: 2.80 | lrm: 0.27 | dt: 956.30ms | tok/sec: 34,265 | bf16_mfu: 254.96 | epoch: 1 pq:0 rg:0 | total time: 0.68m | eta: 156.6m
step 000053/010000 (0.54%) | loss: 7.023522 | gnorm: 2.74 | lrm: 0.27 | dt: 964.72ms | tok/sec: 33,966 | bf16_mfu: 252.74 | epoch: 1 pq:0 rg:0 | total time: 0.69m | eta: 156.6m
step 000054/010000 (0.55%) | loss: 7.001975 | gnorm: 2.69 | lrm: 0.28 | dt: 958.84ms | tok/sec: 34,174 | bf16_mfu: 254.29 | epoch: 1 pq:0 rg:0 | total time: 0.71m | eta: 156.7m
step 000055/010000 (0.56%) | loss: 6.983273 | gnorm: 2.56 | lrm: 0.28 | dt: 944.78ms | tok/sec: 34,683 | bf16_mfu: 258.07 | epoch: 1 pq:0 rg:0 | total time: 0.72m | eta: 156.7m
step 000056/010000 (0.57%) | loss: 6.970063 | gnorm: 2.13 | lrm: 0.28 | dt: 963.76ms | tok/sec: 34,000 | bf16_mfu: 252.99 | epoch: 1 pq:0 rg:0 | total time: 0.74m | eta: 156.7m
step 000057/010000 (0.58%) | loss: 6.943270 | gnorm: 1.85 | lrm: 0.29 | dt: 965.14ms | tok/sec: 33,951 | bf16_mfu: 252.63 | epoch: 1 pq:0 rg:0 | total time: 0.76m | eta: 156.8m
step 000058/010000 (0.59%) | loss: 6.929938 | gnorm: 2.70 | lrm: 0.29 | dt: 979.12ms | tok/sec: 33,466 | bf16_mfu: 249.02 | epoch: 1 pq:0 rg:0 | total time: 0.77m | eta: 156.9m
step 000059/010000 (0.60%) | loss: 6.900063 | gnorm: 2.25 | lrm: 0.30 | dt: 963.05ms | tok/sec: 34,025 | bf16_mfu: 253.18 | epoch: 1 pq:0 rg:0 | total time: 0.79m | eta: 156.9m
step 000060/010000 (0.61%) | loss: 6.878719 | gnorm: 1.73 | lrm: 0.30 | dt: 966.79ms | tok/sec: 33,893 | bf16_mfu: 252.20 | epoch: 1 pq:0 rg:0 | total time: 0.81m | eta: 156.9m
step 000061/010000 (0.62%) | loss: 6.858015 | gnorm: 6.04 | lrm: 0.31 | dt: 973.51ms | tok/sec: 33,659 | bf16_mfu: 250.46 | epoch: 1 pq:0 rg:0 | total time: 0.82m | eta: 157.0m
step 000062/010000 (0.63%) | loss: 6.856544 | gnorm: 5.49 | lrm: 0.32 | dt: 969.40ms | tok/sec: 33,802 | bf16_mfu: 251.52 | epoch: 1 pq:0 rg:0 | total time: 0.84m | eta: 157.1m
step 000063/010000 (0.64%) | loss: 6.831752 | gnorm: 4.31 | lrm: 0.32 | dt: 968.51ms | tok/sec: 33,833 | bf16_mfu: 251.75 | epoch: 1 pq:0 rg:0 | total time: 0.85m | eta: 157.1m
step 000064/010000 (0.65%) | loss: 6.807527 | gnorm: 3.50 | lrm: 0.33 | dt: 969.35ms | tok/sec: 33,804 | bf16_mfu: 251.53 | epoch: 1 pq:0 rg:0 | total time: 0.87m | eta: 157.2m
step 000065/010000 (0.66%) | loss: 6.807731 | gnorm: 4.89 | lrm: 0.33 | dt: 976.32ms | tok/sec: 33,562 | bf16_mfu: 249.74 | epoch: 1 pq:0 rg:0 | total time: 0.89m | eta: 157.2m
step 000066/010000 (0.67%) | loss: 6.793201 | gnorm: 4.20 | lrm: 0.34 | dt: 977.03ms | tok/sec: 33,538 | bf16_mfu: 249.55 | epoch: 1 pq:0 rg:0 | total time: 0.90m | eta: 157.3m
step 000067/010000 (0.68%) | loss: 6.771244 | gnorm: 3.92 | lrm: 0.34 | dt: 974.91ms | tok/sec: 33,611 | bf16_mfu: 250.10 | epoch: 1 pq:0 rg:0 | total time: 0.92m | eta: 157.3m
step 000068/010000 (0.69%) | loss: 6.753058 | gnorm: 1.98 | lrm: 0.34 | dt: 980.13ms | tok/sec: 33,432 | bf16_mfu: 248.77 | epoch: 1 pq:0 rg:0 | total time: 0.94m | eta: 157.4m
step 000069/010000 (0.70%) | loss: 6.730233 | gnorm: 3.88 | lrm: 0.35 | dt: 983.29ms | tok/sec: 33,324 | bf16_mfu: 247.97 | epoch: 1 pq:0 rg:0 | total time: 0.95m | eta: 157.5m
step 000070/010000 (0.71%) | loss: 6.702496 | gnorm: 2.40 | lrm: 0.35 | dt: 974.72ms | tok/sec: 33,618 | bf16_mfu: 250.15 | epoch: 1 pq:0 rg:0 | total time: 0.97m | eta: 157.5m
step 000071/010000 (0.72%) | loss: 6.680454 | gnorm: 2.74 | lrm: 0.36 | dt: 975.06ms | tok/sec: 33,606 | bf16_mfu: 250.06 | epoch: 1 pq:0 rg:0 | total time: 0.98m | eta: 157.6m
step 000072/010000 (0.73%) | loss: 6.649637 | gnorm: 2.22 | lrm: 0.36 | dt: 984.82ms | tok/sec: 33,273 | bf16_mfu: 247.58 | epoch: 1 pq:0 rg:0 | total time: 1.00m | eta: 157.6m
step 000073/010000 (0.74%) | loss: 6.625232 | gnorm: 4.31 | lrm: 0.37 | dt: 977.99ms | tok/sec: 33,505 | bf16_mfu: 249.31 | epoch: 1 pq:0 rg:0 | total time: 1.02m | eta: 157.7m
step 000074/010000 (0.75%) | loss: 6.614849 | gnorm: 3.54 | lrm: 0.38 | dt: 981.34ms | tok/sec: 33,391 | bf16_mfu: 248.46 | epoch: 1 pq:0 rg:0 | total time: 1.03m | eta: 157.7m
step 000075/010000 (0.76%) | loss: 6.578868 | gnorm: 2.78 | lrm: 0.38 | dt: 980.96ms | tok/sec: 33,404 | bf16_mfu: 248.56 | epoch: 1 pq:0 rg:0 | total time: 1.05m | eta: 157.8m
step 000076/010000 (0.77%) | loss: 6.547447 | gnorm: 2.78 | lrm: 0.39 | dt: 988.47ms | tok/sec: 33,150 | bf16_mfu: 246.67 | epoch: 1 pq:0 rg:0 | total time: 1.07m | eta: 157.9m
step 000077/010000 (0.78%) | loss: 6.521942 | gnorm: 2.59 | lrm: 0.39 | dt: 979.16ms | tok/sec: 33,465 | bf16_mfu: 249.01 | epoch: 1 pq:0 rg:0 | total time: 1.08m | eta: 157.9m
step 000078/010000 (0.79%) | loss: 6.499549 | gnorm: 3.98 | lrm: 0.40 | dt: 978.19ms | tok/sec: 33,498 | bf16_mfu: 249.26 | epoch: 1 pq:0 rg:0 | total time: 1.10m | eta: 158.0m
step 000079/010000 (0.80%) | loss: 6.478453 | gnorm: 2.92 | lrm: 0.40 | dt: 991.05ms | tok/sec: 33,064 | bf16_mfu: 246.02 | epoch: 1 pq:0 rg:0 | total time: 1.11m | eta: 158.0m
step 000080/010000 (0.81%) | loss: 6.446682 | gnorm: 3.47 | lrm: 0.41 | dt: 981.03ms | tok/sec: 33,401 | bf16_mfu: 248.54 | epoch: 1 pq:0 rg:0 | total time: 1.13m | eta: 158.1m
step 000081/010000 (0.82%) | loss: 6.445581 | gnorm: 2.91 | lrm: 0.41 | dt: 986.19ms | tok/sec: 33,226 | bf16_mfu: 247.24 | epoch: 1 pq:0 rg:0 | total time: 1.15m | eta: 158.1m
step 000082/010000 (0.83%) | loss: 6.418752 | gnorm: 3.01 | lrm: 0.41 | dt: 984.26ms | tok/sec: 33,291 | bf16_mfu: 247.72 | epoch: 1 pq:0 rg:0 | total time: 1.16m | eta: 158.2m
step 000083/010000 (0.84%) | loss: 6.391010 | gnorm: 2.07 | lrm: 0.42 | dt: 983.52ms | tok/sec: 33,317 | bf16_mfu: 247.91 | epoch: 1 pq:0 rg:0 | total time: 1.18m | eta: 158.2m
step 000084/010000 (0.85%) | loss: 6.353849 | gnorm: 3.43 | lrm: 0.42 | dt: 983.03ms | tok/sec: 33,333 | bf16_mfu: 248.03 | epoch: 1 pq:0 rg:0 | total time: 1.20m | eta: 158.2m
step 000085/010000 (0.86%) | loss: 6.331572 | gnorm: 2.21 | lrm: 0.43 | dt: 975.95ms | tok/sec: 33,575 | bf16_mfu: 249.83 | epoch: 1 pq:0 rg:0 | total time: 1.21m | eta: 158.3m
step 000086/010000 (0.87%) | loss: 6.310512 | gnorm: 2.48 | lrm: 0.43 | dt: 984.29ms | tok/sec: 33,290 | bf16_mfu: 247.71 | epoch: 1 pq:0 rg:0 | total time: 1.23m | eta: 158.3m
step 000087/010000 (0.88%) | loss: 6.277752 | gnorm: 3.11 | lrm: 0.44 | dt: 977.50ms | tok/sec: 33,522 | bf16_mfu: 249.44 | epoch: 1 pq:0 rg:0 | total time: 1.25m | eta: 158.3m
step 000088/010000 (0.89%) | loss: 6.258266 | gnorm: 3.50 | lrm: 0.45 | dt: 985.00ms | tok/sec: 33,266 | bf16_mfu: 247.53 | epoch: 1 pq:0 rg:0 | total time: 1.26m | eta: 158.4m
step 000089/010000 (0.90%) | loss: 6.245060 | gnorm: 3.44 | lrm: 0.45 | dt: 984.87ms | tok/sec: 33,271 | bf16_mfu: 247.57 | epoch: 1 pq:0 rg:0 | total time: 1.28m | eta: 158.4m
step 000090/010000 (0.91%) | loss: 6.218999 | gnorm: 3.98 | lrm: 0.46 | dt: 988.32ms | tok/sec: 33,155 | bf16_mfu: 246.70 | epoch: 1 pq:0 rg:0 | total time: 1.30m | eta: 158.5m
step 000091/010000 (0.92%) | loss: 6.185902 | gnorm: 3.12 | lrm: 0.46 | dt: 976.21ms | tok/sec: 33,566 | bf16_mfu: 249.76 | epoch: 1 pq:0 rg:0 | total time: 1.31m | eta: 158.5m
step 000092/010000 (0.93%) | loss: 6.179290 | gnorm: 2.87 | lrm: 0.47 | dt: 990.81ms | tok/sec: 33,072 | bf16_mfu: 246.08 | epoch: 1 pq:0 rg:0 | total time: 1.33m | eta: 158.5m
step 000093/010000 (0.94%) | loss: 6.157567 | gnorm: 2.67 | lrm: 0.47 | dt: 994.48ms | tok/sec: 32,949 | bf16_mfu: 245.17 | epoch: 1 pq:0 rg:0 | total time: 1.34m | eta: 158.6m
step 000094/010000 (0.95%) | loss: 6.138125 | gnorm: 2.41 | lrm: 0.47 | dt: 983.52ms | tok/sec: 33,317 | bf16_mfu: 247.91 | epoch: 1 pq:0 rg:0 | total time: 1.36m | eta: 158.6m
step 000095/010000 (0.96%) | loss: 6.102698 | gnorm: 2.81 | lrm: 0.48 | dt: 994.36ms | tok/sec: 32,953 | bf16_mfu: 245.20 | epoch: 1 pq:0 rg:0 | total time: 1.38m | eta: 158.7m
step 000096/010000 (0.97%) | loss: 6.076107 | gnorm: 3.12 | lrm: 0.48 | dt: 989.05ms | tok/sec: 33,130 | bf16_mfu: 246.52 | epoch: 1 pq:0 rg:0 | total time: 1.39m | eta: 158.7m
step 000097/010000 (0.98%) | loss: 6.052473 | gnorm: 2.68 | lrm: 0.49 | dt: 994.98ms | tok/sec: 32,933 | bf16_mfu: 245.05 | epoch: 1 pq:0 rg:0 | total time: 1.41m | eta: 158.7m
step 000098/010000 (0.99%) | loss: 6.011560 | gnorm: 2.89 | lrm: 0.49 | dt: 998.67ms | tok/sec: 32,811 | bf16_mfu: 244.15 | epoch: 1 pq:0 rg:0 | total time: 1.43m | eta: 158.8m
step 000099/010000 (1.00%) | loss: 6.027449 | gnorm: 2.55 | lrm: 0.50 | dt: 988.84ms | tok/sec: 33,137 | bf16_mfu: 246.57 | epoch: 1 pq:0 rg:0 | total time: 1.44m | eta: 158.8m
step 000100/010000 (1.01%) | loss: 6.025513 | gnorm: 2.87 | lrm: 0.51 | dt: 1001.64ms | tok/sec: 32,714 | bf16_mfu: 243.42 | epoch: 1 pq:0 rg:0 | total time: 1.46m | eta: 158.9m
```
