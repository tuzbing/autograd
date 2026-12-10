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
[ARENA-TRAIN-ALLOC] bytes=578814208 buffer_id=135379650871296
[OPTIMIZER-STATE-TOTAL] state_mode=mini total_bytes=140324800 m_bytes=135413760 v_bytes=681664 meta_bytes=4229376 param_bytes=541212672 bytes_per_param=0.259278
Step 00000 | Validation bpb: 3.627411
step 000000/010000 (0.01%) | loss: 10.409562 | gnorm: 2.14 | lrm: 0.01 | dt: 2814.51ms | tok/sec: 11,642 | bf16_mfu: 86.63 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000001/010000 (0.02%) | loss: 10.400828 | gnorm: 2.25 | lrm: 0.01 | dt: 2817.13ms | tok/sec: 11,631 | bf16_mfu: 86.55 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000002/010000 (0.03%) | loss: 10.385293 | gnorm: 2.38 | lrm: 0.01 | dt: 2809.36ms | tok/sec: 11,663 | bf16_mfu: 86.79 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000003/010000 (0.04%) | loss: 10.363381 | gnorm: 2.40 | lrm: 0.02 | dt: 2829.71ms | tok/sec: 11,579 | bf16_mfu: 86.16 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000004/010000 (0.05%) | loss: 10.335746 | gnorm: 2.57 | lrm: 0.03 | dt: 2859.54ms | tok/sec: 11,459 | bf16_mfu: 85.27 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000005/010000 (0.06%) | loss: 10.300511 | gnorm: 2.79 | lrm: 0.03 | dt: 2878.10ms | tok/sec: 11,385 | bf16_mfu: 84.72 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000006/010000 (0.07%) | loss: 10.253901 | gnorm: 3.26 | lrm: 0.04 | dt: 2875.90ms | tok/sec: 11,393 | bf16_mfu: 84.78 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000007/010000 (0.08%) | loss: 10.200100 | gnorm: 3.40 | lrm: 0.04 | dt: 2912.20ms | tok/sec: 11,251 | bf16_mfu: 83.72 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000008/010000 (0.09%) | loss: 10.134738 | gnorm: 3.76 | lrm: 0.04 | dt: 2934.42ms | tok/sec: 11,166 | bf16_mfu: 83.09 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000009/010000 (0.10%) | loss: 10.054012 | gnorm: 4.35 | lrm: 0.05 | dt: 2956.29ms | tok/sec: 11,084 | bf16_mfu: 82.48 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000010/010000 (0.11%) | loss: 9.960077 | gnorm: 4.87 | lrm: 0.06 | dt: 2957.32ms | tok/sec: 11,080 | bf16_mfu: 82.45 | epoch: 1 pq:0 rg:0 | total time: 0.05m | eta: 492.4m
step 000011/010000 (0.12%) | loss: 9.839657 | gnorm: 5.48 | lrm: 0.06 | dt: 3000.80ms | tok/sec: 10,919 | bf16_mfu: 81.25 | epoch: 1 pq:0 rg:0 | total time: 0.10m | eta: 496.0m
step 000012/010000 (0.13%) | loss: 9.709457 | gnorm: 5.56 | lrm: 0.07 | dt: 3007.91ms | tok/sec: 10,893 | bf16_mfu: 81.06 | epoch: 1 pq:0 rg:0 | total time: 0.15m | eta: 497.5m
step 000013/010000 (0.14%) | loss: 9.583371 | gnorm: 10.89 | lrm: 0.07 | dt: 2978.37ms | tok/sec: 11,002 | bf16_mfu: 81.86 | epoch: 1 pq:0 rg:0 | total time: 0.20m | eta: 497.0m
step 000014/010000 (0.15%) | loss: 9.461370 | gnorm: 21.10 | lrm: 0.07 | dt: 3029.81ms | tok/sec: 10,815 | bf16_mfu: 80.47 | epoch: 1 pq:0 rg:0 | total time: 0.25m | eta: 498.4m
step 000015/010000 (0.16%) | loss: 9.350548 | gnorm: 27.21 | lrm: 0.08 | dt: 3049.10ms | tok/sec: 10,746 | bf16_mfu: 79.97 | epoch: 1 pq:0 rg:0 | total time: 0.30m | eta: 499.9m
step 000016/010000 (0.17%) | loss: 9.244783 | gnorm: 32.98 | lrm: 0.09 | dt: 3093.89ms | tok/sec: 10,591 | bf16_mfu: 78.81 | epoch: 1 pq:0 rg:0 | total time: 0.35m | eta: 502.0m
step 000017/010000 (0.18%) | loss: 9.167024 | gnorm: 41.56 | lrm: 0.09 | dt: 3123.18ms | tok/sec: 10,491 | bf16_mfu: 78.07 | epoch: 1 pq:0 rg:0 | total time: 0.40m | eta: 504.1m
step 000018/010000 (0.19%) | loss: 9.075720 | gnorm: 41.94 | lrm: 0.10 | dt: 3164.64ms | tok/sec: 10,354 | bf16_mfu: 77.05 | epoch: 1 pq:0 rg:0 | total time: 0.46m | eta: 506.6m
step 000019/010000 (0.20%) | loss: 8.965252 | gnorm: 33.05 | lrm: 0.10 | dt: 3211.34ms | tok/sec: 10,203 | bf16_mfu: 75.93 | epoch: 1 pq:0 rg:0 | total time: 0.51m | eta: 509.3m
step 000020/010000 (0.21%) | loss: 8.860379 | gnorm: 26.94 | lrm: 0.10 | dt: 3229.13ms | tok/sec: 10,147 | bf16_mfu: 75.51 | epoch: 1 pq:0 rg:0 | total time: 0.56m | eta: 511.8m
step 000021/010000 (0.22%) | loss: 8.743806 | gnorm: 26.34 | lrm: 0.11 | dt: 3288.27ms | tok/sec: 9,965 | bf16_mfu: 74.15 | epoch: 1 pq:0 rg:0 | total time: 0.62m | eta: 514.7m
step 000022/010000 (0.23%) | loss: 8.639972 | gnorm: 23.88 | lrm: 0.12 | dt: 3337.00ms | tok/sec: 9,819 | bf16_mfu: 73.07 | epoch: 1 pq:0 rg:0 | total time: 0.67m | eta: 517.7m
step 000023/010000 (0.24%) | loss: 8.520157 | gnorm: 18.58 | lrm: 0.12 | dt: 3391.61ms | tok/sec: 9,661 | bf16_mfu: 71.89 | epoch: 1 pq:0 rg:0 | total time: 0.73m | eta: 521.0m
step 000024/010000 (0.25%) | loss: 8.416821 | gnorm: 14.49 | lrm: 0.12 | dt: 3419.65ms | tok/sec: 9,582 | bf16_mfu: 71.30 | epoch: 1 pq:0 rg:0 | total time: 0.79m | eta: 524.1m
step 000025/010000 (0.26%) | loss: 8.306298 | gnorm: 11.13 | lrm: 0.13 | dt: 3457.64ms | tok/sec: 9,476 | bf16_mfu: 70.52 | epoch: 1 pq:0 rg:0 | total time: 0.85m | eta: 527.2m
step 000026/010000 (0.27%) | loss: 8.192252 | gnorm: 10.25 | lrm: 0.14 | dt: 3448.03ms | tok/sec: 9,503 | bf16_mfu: 70.71 | epoch: 1 pq:0 rg:0 | total time: 0.90m | eta: 529.9m
step 000027/010000 (0.28%) | loss: 8.095788 | gnorm: 8.21 | lrm: 0.14 | dt: 3406.32ms | tok/sec: 9,619 | bf16_mfu: 71.58 | epoch: 1 pq:0 rg:0 | total time: 0.96m | eta: 531.8m
step 000028/010000 (0.29%) | loss: 7.995760 | gnorm: 7.83 | lrm: 0.14 | dt: 3346.47ms | tok/sec: 9,791 | bf16_mfu: 72.86 | epoch: 1 pq:0 rg:0 | total time: 1.02m | eta: 533.1m
step 000029/010000 (0.30%) | loss: 7.908966 | gnorm: 8.85 | lrm: 0.15 | dt: 3321.97ms | tok/sec: 9,864 | bf16_mfu: 73.40 | epoch: 1 pq:0 rg:0 | total time: 1.07m | eta: 534.0m
step 000030/010000 (0.31%) | loss: 7.819810 | gnorm: 7.29 | lrm: 0.15 | dt: 3271.53ms | tok/sec: 10,016 | bf16_mfu: 74.53 | epoch: 1 pq:0 rg:0 | total time: 1.13m | eta: 534.4m
step 000031/010000 (0.32%) | loss: 7.754700 | gnorm: 9.34 | lrm: 0.16 | dt: 3240.80ms | tok/sec: 10,111 | bf16_mfu: 75.24 | epoch: 1 pq:0 rg:0 | total time: 1.18m | eta: 534.5m
step 000032/010000 (0.33%) | loss: 7.685769 | gnorm: 10.19 | lrm: 0.17 | dt: 3216.28ms | tok/sec: 10,188 | bf16_mfu: 75.81 | epoch: 1 pq:0 rg:0 | total time: 1.23m | eta: 534.5m
step 000033/010000 (0.34%) | loss: 7.639395 | gnorm: 7.94 | lrm: 0.17 | dt: 3199.08ms | tok/sec: 10,242 | bf16_mfu: 76.22 | epoch: 1 pq:0 rg:0 | total time: 1.29m | eta: 534.3m
step 000034/010000 (0.35%) | loss: 7.570149 | gnorm: 5.80 | lrm: 0.17 | dt: 3180.69ms | tok/sec: 10,302 | bf16_mfu: 76.66 | epoch: 1 pq:0 rg:0 | total time: 1.34m | eta: 534.0m
step 000035/010000 (0.36%) | loss: 7.534156 | gnorm: 4.63 | lrm: 0.18 | dt: 3140.99ms | tok/sec: 10,432 | bf16_mfu: 77.63 | epoch: 1 pq:0 rg:0 | total time: 1.39m | eta: 533.5m
step 000036/010000 (0.37%) | loss: 7.484610 | gnorm: 5.36 | lrm: 0.18 | dt: 3141.34ms | tok/sec: 10,431 | bf16_mfu: 77.62 | epoch: 1 pq:0 rg:0 | total time: 1.44m | eta: 533.0m
step 000037/010000 (0.38%) | loss: 7.444414 | gnorm: 5.97 | lrm: 0.19 | dt: 3135.71ms | tok/sec: 10,449 | bf16_mfu: 77.76 | epoch: 1 pq:0 rg:0 | total time: 1.50m | eta: 532.5m
step 000038/010000 (0.39%) | loss: 7.396384 | gnorm: 3.57 | lrm: 0.20 | dt: 3123.09ms | tok/sec: 10,492 | bf16_mfu: 78.07 | epoch: 1 pq:0 rg:0 | total time: 1.55m | eta: 531.9m
step 000039/010000 (0.40%) | loss: 7.352903 | gnorm: 3.45 | lrm: 0.20 | dt: 3118.94ms | tok/sec: 10,506 | bf16_mfu: 78.17 | epoch: 1 pq:0 rg:0 | total time: 1.60m | eta: 531.4m
step 000040/010000 (0.41%) | loss: 7.317642 | gnorm: 4.46 | lrm: 0.20 | dt: 3116.96ms | tok/sec: 10,512 | bf16_mfu: 78.22 | epoch: 1 pq:0 rg:0 | total time: 1.65m | eta: 530.9m
step 000041/010000 (0.42%) | loss: 7.275695 | gnorm: 3.35 | lrm: 0.21 | dt: 3122.37ms | tok/sec: 10,494 | bf16_mfu: 78.09 | epoch: 1 pq:0 rg:0 | total time: 1.70m | eta: 530.5m
step 000042/010000 (0.43%) | loss: 7.245716 | gnorm: 2.77 | lrm: 0.21 | dt: 3144.32ms | tok/sec: 10,421 | bf16_mfu: 77.54 | epoch: 1 pq:0 rg:0 | total time: 1.76m | eta: 530.2m
step 000043/010000 (0.44%) | loss: 7.213210 | gnorm: 2.74 | lrm: 0.22 | dt: 3152.45ms | tok/sec: 10,394 | bf16_mfu: 77.34 | epoch: 1 pq:0 rg:0 | total time: 1.81m | eta: 529.9m
step 000044/010000 (0.45%) | loss: 7.191511 | gnorm: 2.31 | lrm: 0.23 | dt: 3162.73ms | tok/sec: 10,360 | bf16_mfu: 77.09 | epoch: 1 pq:0 rg:0 | total time: 1.86m | eta: 529.7m
step 000045/010000 (0.46%) | loss: 7.155730 | gnorm: 1.83 | lrm: 0.23 | dt: 3197.16ms | tok/sec: 10,249 | bf16_mfu: 76.26 | epoch: 1 pq:0 rg:0 | total time: 1.92m | eta: 529.7m
step 000046/010000 (0.47%) | loss: 7.129446 | gnorm: 3.66 | lrm: 0.23 | dt: 3208.97ms | tok/sec: 10,211 | bf16_mfu: 75.98 | epoch: 1 pq:0 rg:0 | total time: 1.97m | eta: 529.7m
step 000047/010000 (0.48%) | loss: 7.114963 | gnorm: 2.39 | lrm: 0.24 | dt: 3224.91ms | tok/sec: 10,160 | bf16_mfu: 75.61 | epoch: 1 pq:0 rg:0 | total time: 2.02m | eta: 529.8m
step 000048/010000 (0.49%) | loss: 7.086121 | gnorm: 3.76 | lrm: 0.24 | dt: 3230.47ms | tok/sec: 10,143 | bf16_mfu: 75.48 | epoch: 1 pq:0 rg:0 | total time: 2.08m | eta: 529.9m
step 000049/010000 (0.50%) | loss: 7.077893 | gnorm: 2.83 | lrm: 0.25 | dt: 3260.31ms | tok/sec: 10,050 | bf16_mfu: 74.78 | epoch: 1 pq:0 rg:0 | total time: 2.13m | eta: 530.1m
step 000050/010000 (0.51%) | loss: 7.056184 | gnorm: 3.48 | lrm: 0.26 | dt: 3267.92ms | tok/sec: 10,027 | bf16_mfu: 74.61 | epoch: 1 pq:0 rg:0 | total time: 2.19m | eta: 530.3m
step 000051/010000 (0.52%) | loss: 7.050530 | gnorm: 2.06 | lrm: 0.26 | dt: 3283.40ms | tok/sec: 9,979 | bf16_mfu: 74.26 | epoch: 1 pq:0 rg:0 | total time: 2.24m | eta: 530.6m
step 000052/010000 (0.53%) | loss: 7.036681 | gnorm: 2.56 | lrm: 0.27 | dt: 3273.10ms | tok/sec: 10,011 | bf16_mfu: 74.49 | epoch: 1 pq:0 rg:0 | total time: 2.29m | eta: 530.9m
step 000053/010000 (0.54%) | loss: 7.022143 | gnorm: 3.25 | lrm: 0.27 | dt: 3277.29ms | tok/sec: 9,998 | bf16_mfu: 74.40 | epoch: 1 pq:0 rg:0 | total time: 2.35m | eta: 531.1m
step 000054/010000 (0.55%) | loss: 7.000883 | gnorm: 2.86 | lrm: 0.28 | dt: 3277.22ms | tok/sec: 9,998 | bf16_mfu: 74.40 | epoch: 1 pq:0 rg:0 | total time: 2.40m | eta: 531.3m
step 000055/010000 (0.56%) | loss: 6.983023 | gnorm: 2.89 | lrm: 0.28 | dt: 3263.72ms | tok/sec: 10,040 | bf16_mfu: 74.71 | epoch: 1 pq:0 rg:0 | total time: 2.46m | eta: 531.5m
step 000056/010000 (0.57%) | loss: 6.970402 | gnorm: 2.17 | lrm: 0.28 | dt: 3275.53ms | tok/sec: 10,003 | bf16_mfu: 74.44 | epoch: 1 pq:0 rg:0 | total time: 2.51m | eta: 531.7m
step 000057/010000 (0.58%) | loss: 6.943808 | gnorm: 1.83 | lrm: 0.29 | dt: 3263.42ms | tok/sec: 10,041 | bf16_mfu: 74.71 | epoch: 1 pq:0 rg:0 | total time: 2.57m | eta: 531.8m
step 000058/010000 (0.59%) | loss: 6.930951 | gnorm: 2.63 | lrm: 0.29 | dt: 3249.77ms | tok/sec: 10,083 | bf16_mfu: 75.03 | epoch: 1 pq:0 rg:0 | total time: 2.62m | eta: 531.9m
step 000059/010000 (0.60%) | loss: 6.901635 | gnorm: 2.92 | lrm: 0.30 | dt: 3242.92ms | tok/sec: 10,104 | bf16_mfu: 75.19 | epoch: 1 pq:0 rg:0 | total time: 2.68m | eta: 531.9m
step 000060/010000 (0.61%) | loss: 6.880807 | gnorm: 2.54 | lrm: 0.30 | dt: 3230.39ms | tok/sec: 10,143 | bf16_mfu: 75.48 | epoch: 1 pq:0 rg:0 | total time: 2.73m | eta: 531.9m
step 000061/010000 (0.62%) | loss: 6.854821 | gnorm: 2.93 | lrm: 0.31 | dt: 3235.23ms | tok/sec: 10,128 | bf16_mfu: 75.36 | epoch: 1 pq:0 rg:0 | total time: 2.78m | eta: 532.0m
step 000062/010000 (0.63%) | loss: 6.844866 | gnorm: 2.20 | lrm: 0.32 | dt: 3216.74ms | tok/sec: 10,186 | bf16_mfu: 75.80 | epoch: 1 pq:0 rg:0 | total time: 2.84m | eta: 531.9m
step 000063/010000 (0.64%) | loss: 6.818406 | gnorm: 3.66 | lrm: 0.32 | dt: 3220.76ms | tok/sec: 10,173 | bf16_mfu: 75.70 | epoch: 1 pq:0 rg:0 | total time: 2.89m | eta: 531.9m
step 000064/010000 (0.65%) | loss: 6.796506 | gnorm: 5.69 | lrm: 0.33 | dt: 3223.69ms | tok/sec: 10,164 | bf16_mfu: 75.63 | epoch: 1 pq:0 rg:0 | total time: 2.94m | eta: 531.9m
step 000065/010000 (0.66%) | loss: 6.798338 | gnorm: 4.76 | lrm: 0.33 | dt: 3212.77ms | tok/sec: 10,199 | bf16_mfu: 75.89 | epoch: 1 pq:0 rg:0 | total time: 3.00m | eta: 531.8m
step 000066/010000 (0.67%) | loss: 6.785229 | gnorm: 3.84 | lrm: 0.34 | dt: 3215.49ms | tok/sec: 10,190 | bf16_mfu: 75.83 | epoch: 1 pq:0 rg:0 | total time: 3.05m | eta: 531.8m
step 000067/010000 (0.68%) | loss: 6.761030 | gnorm: 3.65 | lrm: 0.34 | dt: 3212.09ms | tok/sec: 10,201 | bf16_mfu: 75.91 | epoch: 1 pq:0 rg:0 | total time: 3.10m | eta: 531.7m
step 000068/010000 (0.69%) | loss: 6.745367 | gnorm: 2.22 | lrm: 0.34 | dt: 3211.82ms | tok/sec: 10,202 | bf16_mfu: 75.91 | epoch: 1 pq:0 rg:0 | total time: 3.16m | eta: 531.7m
step 000069/010000 (0.70%) | loss: 6.721230 | gnorm: 2.94 | lrm: 0.35 | dt: 3204.43ms | tok/sec: 10,225 | bf16_mfu: 76.09 | epoch: 1 pq:0 rg:0 | total time: 3.21m | eta: 531.6m
step 000070/010000 (0.71%) | loss: 6.692813 | gnorm: 2.56 | lrm: 0.35 | dt: 3202.19ms | tok/sec: 10,232 | bf16_mfu: 76.14 | epoch: 1 pq:0 rg:0 | total time: 3.27m | eta: 531.5m
step 000071/010000 (0.72%) | loss: 6.670349 | gnorm: 1.83 | lrm: 0.36 | dt: 3220.71ms | tok/sec: 10,174 | bf16_mfu: 75.70 | epoch: 1 pq:0 rg:0 | total time: 3.32m | eta: 531.5m
step 000072/010000 (0.73%) | loss: 6.638134 | gnorm: 2.80 | lrm: 0.36 | dt: 3209.90ms | tok/sec: 10,208 | bf16_mfu: 75.96 | epoch: 1 pq:0 rg:0 | total time: 3.37m | eta: 531.4m
step 000073/010000 (0.74%) | loss: 6.611716 | gnorm: 1.92 | lrm: 0.37 | dt: 3216.89ms | tok/sec: 10,186 | bf16_mfu: 75.79 | epoch: 1 pq:0 rg:0 | total time: 3.43m | eta: 531.4m
step 000074/010000 (0.75%) | loss: 6.596610 | gnorm: 1.92 | lrm: 0.38 | dt: 3224.60ms | tok/sec: 10,161 | bf16_mfu: 75.61 | epoch: 1 pq:0 rg:0 | total time: 3.48m | eta: 531.4m
step 000075/010000 (0.76%) | loss: 6.559022 | gnorm: 2.88 | lrm: 0.38 | dt: 3230.07ms | tok/sec: 10,144 | bf16_mfu: 75.49 | epoch: 1 pq:0 rg:0 | total time: 3.53m | eta: 531.4m
step 000076/010000 (0.77%) | loss: 6.524813 | gnorm: 2.35 | lrm: 0.39 | dt: 3226.86ms | tok/sec: 10,154 | bf16_mfu: 75.56 | epoch: 1 pq:0 rg:0 | total time: 3.59m | eta: 531.4m
step 000077/010000 (0.78%) | loss: 6.496808 | gnorm: 2.54 | lrm: 0.39 | dt: 3246.28ms | tok/sec: 10,094 | bf16_mfu: 75.11 | epoch: 1 pq:0 rg:0 | total time: 3.64m | eta: 531.4m
step 000078/010000 (0.79%) | loss: 6.474010 | gnorm: 2.95 | lrm: 0.40 | dt: 3235.35ms | tok/sec: 10,128 | bf16_mfu: 75.36 | epoch: 1 pq:0 rg:0 | total time: 3.70m | eta: 531.4m
step 000079/010000 (0.80%) | loss: 6.451080 | gnorm: 2.19 | lrm: 0.40 | dt: 3238.25ms | tok/sec: 10,119 | bf16_mfu: 75.29 | epoch: 1 pq:0 rg:0 | total time: 3.75m | eta: 531.4m
step 000080/010000 (0.81%) | loss: 6.416772 | gnorm: 3.13 | lrm: 0.41 | dt: 3239.50ms | tok/sec: 10,115 | bf16_mfu: 75.27 | epoch: 1 pq:0 rg:0 | total time: 3.80m | eta: 531.4m
step 000081/010000 (0.82%) | loss: 6.418740 | gnorm: 3.16 | lrm: 0.41 | dt: 3236.35ms | tok/sec: 10,124 | bf16_mfu: 75.34 | epoch: 1 pq:0 rg:0 | total time: 3.86m | eta: 531.4m
step 000082/010000 (0.83%) | loss: 6.392913 | gnorm: 3.36 | lrm: 0.41 | dt: 3237.42ms | tok/sec: 10,121 | bf16_mfu: 75.31 | epoch: 1 pq:0 rg:0 | total time: 3.91m | eta: 531.4m
step 000083/010000 (0.84%) | loss: 6.365646 | gnorm: 2.64 | lrm: 0.42 | dt: 3243.83ms | tok/sec: 10,101 | bf16_mfu: 75.16 | epoch: 1 pq:0 rg:0 | total time: 3.97m | eta: 531.4m
step 000084/010000 (0.85%) | loss: 6.331045 | gnorm: 4.03 | lrm: 0.42 | dt: 3240.30ms | tok/sec: 10,112 | bf16_mfu: 75.25 | epoch: 1 pq:0 rg:0 | total time: 4.02m | eta: 531.4m
step 000085/010000 (0.86%) | loss: 6.310603 | gnorm: 3.12 | lrm: 0.43 | dt: 3260.48ms | tok/sec: 10,050 | bf16_mfu: 74.78 | epoch: 1 pq:0 rg:0 | total time: 4.07m | eta: 531.4m
step 000086/010000 (0.87%) | loss: 6.289789 | gnorm: 3.01 | lrm: 0.43 | dt: 3259.52ms | tok/sec: 10,053 | bf16_mfu: 74.80 | epoch: 1 pq:0 rg:0 | total time: 4.13m | eta: 531.5m
step 000087/010000 (0.88%) | loss: 6.257411 | gnorm: 3.83 | lrm: 0.44 | dt: 3258.91ms | tok/sec: 10,054 | bf16_mfu: 74.82 | epoch: 1 pq:0 rg:0 | total time: 4.18m | eta: 531.5m
step 000088/010000 (0.89%) | loss: 6.238598 | gnorm: 3.52 | lrm: 0.45 | dt: 3237.91ms | tok/sec: 10,120 | bf16_mfu: 75.30 | epoch: 1 pq:0 rg:0 | total time: 4.24m | eta: 531.5m
step 000089/010000 (0.90%) | loss: 6.223396 | gnorm: 3.23 | lrm: 0.45 | dt: 3250.30ms | tok/sec: 10,081 | bf16_mfu: 75.02 | epoch: 1 pq:0 rg:0 | total time: 4.29m | eta: 531.5m
step 000090/010000 (0.91%) | loss: 6.196922 | gnorm: 2.66 | lrm: 0.46 | dt: 3251.21ms | tok/sec: 10,078 | bf16_mfu: 74.99 | epoch: 1 pq:0 rg:0 | total time: 4.34m | eta: 531.5m
step 000091/010000 (0.92%) | loss: 6.162756 | gnorm: 3.05 | lrm: 0.46 | dt: 3245.86ms | tok/sec: 10,095 | bf16_mfu: 75.12 | epoch: 1 pq:0 rg:0 | total time: 4.40m | eta: 531.5m
step 000092/010000 (0.93%) | loss: 6.156037 | gnorm: 3.05 | lrm: 0.47 | dt: 3257.42ms | tok/sec: 10,059 | bf16_mfu: 74.85 | epoch: 1 pq:0 rg:0 | total time: 4.45m | eta: 531.6m
step 000093/010000 (0.94%) | loss: 6.134870 | gnorm: 3.11 | lrm: 0.47 | dt: 3248.30ms | tok/sec: 10,087 | bf16_mfu: 75.06 | epoch: 1 pq:0 rg:0 | total time: 4.51m | eta: 531.6m
step 000094/010000 (0.95%) | loss: 6.119141 | gnorm: 2.71 | lrm: 0.47 | dt: 3251.93ms | tok/sec: 10,076 | bf16_mfu: 74.98 | epoch: 1 pq:0 rg:0 | total time: 4.56m | eta: 531.6m
step 000095/010000 (0.96%) | loss: 6.086853 | gnorm: 5.87 | lrm: 0.48 | dt: 3252.66ms | tok/sec: 10,074 | bf16_mfu: 74.96 | epoch: 1 pq:0 rg:0 | total time: 4.62m | eta: 531.6m
step 000096/010000 (0.97%) | loss: 6.066208 | gnorm: 3.61 | lrm: 0.48 | dt: 3256.99ms | tok/sec: 10,060 | bf16_mfu: 74.86 | epoch: 1 pq:0 rg:0 | total time: 4.67m | eta: 531.6m
step 000097/010000 (0.98%) | loss: 6.045549 | gnorm: 3.72 | lrm: 0.49 | dt: 3243.27ms | tok/sec: 10,103 | bf16_mfu: 75.18 | epoch: 1 pq:0 rg:0 | total time: 4.72m | eta: 531.6m
step 000098/010000 (0.99%) | loss: 6.009442 | gnorm: 3.86 | lrm: 0.49 | dt: 3248.25ms | tok/sec: 10,087 | bf16_mfu: 75.06 | epoch: 1 pq:0 rg:0 | total time: 4.78m | eta: 531.6m
step 000099/010000 (1.00%) | loss: 6.028572 | gnorm: 4.10 | lrm: 0.50 | dt: 3256.01ms | tok/sec: 10,063 | bf16_mfu: 74.88 | epoch: 1 pq:0 rg:0 | total time: 4.83m | eta: 531.6m
step 000100/010000 (1.01%) | loss: 6.025395 | gnorm: 3.56 | lrm: 0.51 | dt: 3250.78ms | tok/sec: 10,080 | bf16_mfu: 75.00 | epoch: 1 pq:0 rg:0 | total time: 4.89m | eta: 531.6m
```
