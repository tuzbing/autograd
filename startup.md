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

CUDA预训练日志:

```
python -B train_gpt2.py   --device-type cuda   --use-fp16-gemm 1   --data-dir ../dataset/p19   --tokenizer-dir ../tokenizer   --depth 12   --aspect-ratio 64   --head-dim 64   --max-seq-len 1024   --device-batch-size 8   --total-batch-size 32768   --optimizer-state mini   --grad-dtype bf16   --matrix-lr 0.0024   --warmup-steps 200   --max-norm 1.0   --eval-every 200   --eval-tokens 524288   --num-iterations 10000   --save-every 1000   --model-out '../checkpoint/gpt2_d12/model_{step:06d}.gguf'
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
[ARENA-TRAIN-ALLOC] bytes=578814208 buffer_id=136466311151616
[OPTIMIZER-STATE-TOTAL] state_mode=mini total_bytes=140324800 m_bytes=135413760 v_bytes=681664 meta_bytes=4229376 param_bytes=541212672 bytes_per_param=0.259278
Step 00000 | Validation bpb: 3.627411
step 000000/010000 (0.01%) | loss: 10.409562 | gnorm: 2.14 | lrm: 0.01 | dt: 3000.96ms | tok/sec: 10,919 | bf16_mfu: 81.25 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000001/010000 (0.02%) | loss: 10.400828 | gnorm: 2.25 | lrm: 0.01 | dt: 3022.75ms | tok/sec: 10,840 | bf16_mfu: 80.66 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000002/010000 (0.03%) | loss: 10.385293 | gnorm: 2.38 | lrm: 0.01 | dt: 3028.54ms | tok/sec: 10,819 | bf16_mfu: 80.51 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000003/010000 (0.04%) | loss: 10.363381 | gnorm: 2.40 | lrm: 0.02 | dt: 3036.67ms | tok/sec: 10,790 | bf16_mfu: 80.29 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000004/010000 (0.05%) | loss: 10.335746 | gnorm: 2.57 | lrm: 0.03 | dt: 3040.26ms | tok/sec: 10,778 | bf16_mfu: 80.20 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000005/010000 (0.06%) | loss: 10.300511 | gnorm: 2.79 | lrm: 0.03 | dt: 3052.33ms | tok/sec: 10,735 | bf16_mfu: 79.88 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000006/010000 (0.07%) | loss: 10.253901 | gnorm: 3.26 | lrm: 0.04 | dt: 3062.07ms | tok/sec: 10,701 | bf16_mfu: 79.63 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000007/010000 (0.08%) | loss: 10.200102 | gnorm: 3.40 | lrm: 0.04 | dt: 3078.98ms | tok/sec: 10,642 | bf16_mfu: 79.19 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000008/010000 (0.09%) | loss: 10.134739 | gnorm: 3.76 | lrm: 0.04 | dt: 3055.02ms | tok/sec: 10,725 | bf16_mfu: 79.81 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000009/010000 (0.10%) | loss: 10.054013 | gnorm: 4.35 | lrm: 0.05 | dt: 3034.66ms | tok/sec: 10,797 | bf16_mfu: 80.35 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000010/010000 (0.11%) | loss: 9.960079 | gnorm: 4.87 | lrm: 0.06 | dt: 3057.08ms | tok/sec: 10,718 | bf16_mfu: 79.76 | epoch: 1 pq:0 rg:0 | total time: 0.05m | eta: 509.0m
step 000011/010000 (0.12%) | loss: 9.839659 | gnorm: 5.48 | lrm: 0.06 | dt: 3073.73ms | tok/sec: 10,660 | bf16_mfu: 79.32 | epoch: 1 pq:0 rg:0 | total time: 0.10m | eta: 510.3m
step 000012/010000 (0.13%) | loss: 9.709460 | gnorm: 5.56 | lrm: 0.07 | dt: 3111.87ms | tok/sec: 10,530 | bf16_mfu: 78.35 | epoch: 1 pq:0 rg:0 | total time: 0.15m | eta: 512.9m
step 000013/010000 (0.14%) | loss: 9.583374 | gnorm: 10.89 | lrm: 0.07 | dt: 3094.53ms | tok/sec: 10,589 | bf16_mfu: 78.79 | epoch: 1 pq:0 rg:0 | total time: 0.21m | eta: 513.4m
step 000014/010000 (0.15%) | loss: 9.461373 | gnorm: 21.10 | lrm: 0.07 | dt: 3115.28ms | tok/sec: 10,518 | bf16_mfu: 78.27 | epoch: 1 pq:0 rg:0 | total time: 0.26m | eta: 514.4m
step 000015/010000 (0.16%) | loss: 9.350551 | gnorm: 27.21 | lrm: 0.08 | dt: 3133.35ms | tok/sec: 10,457 | bf16_mfu: 77.82 | epoch: 1 pq:0 rg:0 | total time: 0.31m | eta: 515.5m
step 000016/010000 (0.17%) | loss: 9.244787 | gnorm: 32.98 | lrm: 0.09 | dt: 3136.66ms | tok/sec: 10,446 | bf16_mfu: 77.73 | epoch: 1 pq:0 rg:0 | total time: 0.36m | eta: 516.4m
step 000017/010000 (0.18%) | loss: 9.167039 | gnorm: 41.56 | lrm: 0.09 | dt: 3148.34ms | tok/sec: 10,408 | bf16_mfu: 77.44 | epoch: 1 pq:0 rg:0 | total time: 0.41m | eta: 517.3m
step 000018/010000 (0.19%) | loss: 9.075736 | gnorm: 41.95 | lrm: 0.10 | dt: 3171.71ms | tok/sec: 10,331 | bf16_mfu: 76.87 | epoch: 1 pq:0 rg:0 | total time: 0.47m | eta: 518.4m
step 000019/010000 (0.20%) | loss: 8.965273 | gnorm: 33.05 | lrm: 0.10 | dt: 3200.12ms | tok/sec: 10,239 | bf16_mfu: 76.19 | epoch: 1 pq:0 rg:0 | total time: 0.52m | eta: 519.7m
step 000020/010000 (0.21%) | loss: 8.860403 | gnorm: 26.94 | lrm: 0.10 | dt: 3201.98ms | tok/sec: 10,233 | bf16_mfu: 76.15 | epoch: 1 pq:0 rg:0 | total time: 0.57m | eta: 520.8m
step 000021/010000 (0.22%) | loss: 8.743828 | gnorm: 26.34 | lrm: 0.11 | dt: 3214.32ms | tok/sec: 10,194 | bf16_mfu: 75.85 | epoch: 1 pq:0 rg:0 | total time: 0.63m | eta: 521.9m
step 000022/010000 (0.23%) | loss: 8.639995 | gnorm: 23.88 | lrm: 0.12 | dt: 3249.32ms | tok/sec: 10,084 | bf16_mfu: 75.04 | epoch: 1 pq:0 rg:0 | total time: 0.68m | eta: 523.3m
step 000023/010000 (0.24%) | loss: 8.520180 | gnorm: 18.59 | lrm: 0.12 | dt: 3245.88ms | tok/sec: 10,095 | bf16_mfu: 75.12 | epoch: 1 pq:0 rg:0 | total time: 0.74m | eta: 524.4m
step 000024/010000 (0.25%) | loss: 8.416844 | gnorm: 14.49 | lrm: 0.12 | dt: 3284.09ms | tok/sec: 9,977 | bf16_mfu: 74.24 | epoch: 1 pq:0 rg:0 | total time: 0.79m | eta: 525.8m
step 000025/010000 (0.26%) | loss: 8.306320 | gnorm: 11.13 | lrm: 0.13 | dt: 3274.69ms | tok/sec: 10,006 | bf16_mfu: 74.46 | epoch: 1 pq:0 rg:0 | total time: 0.85m | eta: 526.9m
step 000026/010000 (0.27%) | loss: 8.192275 | gnorm: 10.25 | lrm: 0.14 | dt: 3309.93ms | tok/sec: 9,899 | bf16_mfu: 73.66 | epoch: 1 pq:0 rg:0 | total time: 0.90m | eta: 528.3m
step 000027/010000 (0.28%) | loss: 8.095812 | gnorm: 8.21 | lrm: 0.14 | dt: 3309.23ms | tok/sec: 9,902 | bf16_mfu: 73.68 | epoch: 1 pq:0 rg:0 | total time: 0.96m | eta: 529.4m
step 000028/010000 (0.29%) | loss: 7.995784 | gnorm: 7.83 | lrm: 0.14 | dt: 3343.25ms | tok/sec: 9,801 | bf16_mfu: 72.93 | epoch: 1 pq:0 rg:0 | total time: 1.01m | eta: 530.7m
step 000029/010000 (0.30%) | loss: 7.908988 | gnorm: 8.85 | lrm: 0.15 | dt: 3359.27ms | tok/sec: 9,754 | bf16_mfu: 72.58 | epoch: 1 pq:0 rg:0 | total time: 1.07m | eta: 532.1m
step 000030/010000 (0.31%) | loss: 7.819829 | gnorm: 7.29 | lrm: 0.15 | dt: 3305.06ms | tok/sec: 9,914 | bf16_mfu: 73.77 | epoch: 1 pq:0 rg:0 | total time: 1.12m | eta: 532.8m
step 000031/010000 (0.32%) | loss: 7.754716 | gnorm: 9.34 | lrm: 0.16 | dt: 3295.22ms | tok/sec: 9,944 | bf16_mfu: 73.99 | epoch: 1 pq:0 rg:0 | total time: 1.18m | eta: 533.5m
step 000032/010000 (0.33%) | loss: 7.685779 | gnorm: 10.19 | lrm: 0.17 | dt: 3316.93ms | tok/sec: 9,879 | bf16_mfu: 73.51 | epoch: 1 pq:0 rg:0 | total time: 1.23m | eta: 534.2m
step 000033/010000 (0.34%) | loss: 7.639403 | gnorm: 7.95 | lrm: 0.17 | dt: 3316.08ms | tok/sec: 9,881 | bf16_mfu: 73.53 | epoch: 1 pq:0 rg:0 | total time: 1.29m | eta: 534.8m
step 000034/010000 (0.35%) | loss: 7.570160 | gnorm: 5.80 | lrm: 0.17 | dt: 3307.58ms | tok/sec: 9,906 | bf16_mfu: 73.72 | epoch: 1 pq:0 rg:0 | total time: 1.34m | eta: 535.3m
step 000035/010000 (0.36%) | loss: 7.534171 | gnorm: 4.63 | lrm: 0.18 | dt: 3325.23ms | tok/sec: 9,854 | bf16_mfu: 73.32 | epoch: 1 pq:0 rg:0 | total time: 1.40m | eta: 535.9m
step 000036/010000 (0.37%) | loss: 7.484624 | gnorm: 5.35 | lrm: 0.18 | dt: 3325.21ms | tok/sec: 9,854 | bf16_mfu: 73.33 | epoch: 1 pq:0 rg:0 | total time: 1.45m | eta: 536.5m
step 000037/010000 (0.38%) | loss: 7.444427 | gnorm: 5.97 | lrm: 0.19 | dt: 3341.79ms | tok/sec: 9,805 | bf16_mfu: 72.96 | epoch: 1 pq:0 rg:0 | total time: 1.51m | eta: 537.1m
step 000038/010000 (0.39%) | loss: 7.396396 | gnorm: 3.57 | lrm: 0.20 | dt: 3342.45ms | tok/sec: 9,803 | bf16_mfu: 72.95 | epoch: 1 pq:0 rg:0 | total time: 1.57m | eta: 537.7m
step 000039/010000 (0.40%) | loss: 7.352913 | gnorm: 3.45 | lrm: 0.20 | dt: 3360.69ms | tok/sec: 9,750 | bf16_mfu: 72.55 | epoch: 1 pq:0 rg:0 | total time: 1.62m | eta: 538.3m
step 000040/010000 (0.41%) | loss: 7.317650 | gnorm: 4.46 | lrm: 0.20 | dt: 3374.85ms | tok/sec: 9,709 | bf16_mfu: 72.25 | epoch: 1 pq:0 rg:0 | total time: 1.68m | eta: 538.9m
step 000041/010000 (0.42%) | loss: 7.275702 | gnorm: 3.35 | lrm: 0.21 | dt: 3388.75ms | tok/sec: 9,669 | bf16_mfu: 71.95 | epoch: 1 pq:0 rg:0 | total time: 1.73m | eta: 539.6m
step 000042/010000 (0.43%) | loss: 7.245721 | gnorm: 2.77 | lrm: 0.21 | dt: 3388.56ms | tok/sec: 9,670 | bf16_mfu: 71.95 | epoch: 1 pq:0 rg:0 | total time: 1.79m | eta: 540.3m
step 000043/010000 (0.44%) | loss: 7.213218 | gnorm: 2.74 | lrm: 0.22 | dt: 3411.60ms | tok/sec: 9,604 | bf16_mfu: 71.47 | epoch: 1 pq:0 rg:0 | total time: 1.85m | eta: 541.0m
step 000044/010000 (0.45%) | loss: 7.191519 | gnorm: 2.31 | lrm: 0.23 | dt: 3424.61ms | tok/sec: 9,568 | bf16_mfu: 71.20 | epoch: 1 pq:0 rg:0 | total time: 1.90m | eta: 541.7m
step 000045/010000 (0.46%) | loss: 7.155739 | gnorm: 1.83 | lrm: 0.23 | dt: 3443.95ms | tok/sec: 9,514 | bf16_mfu: 70.80 | epoch: 1 pq:0 rg:0 | total time: 1.96m | eta: 542.5m
step 000046/010000 (0.47%) | loss: 7.129455 | gnorm: 3.67 | lrm: 0.23 | dt: 3457.29ms | tok/sec: 9,477 | bf16_mfu: 70.52 | epoch: 1 pq:0 rg:0 | total time: 2.02m | eta: 543.3m
step 000047/010000 (0.48%) | loss: 7.114974 | gnorm: 2.39 | lrm: 0.24 | dt: 3474.49ms | tok/sec: 9,431 | bf16_mfu: 70.17 | epoch: 1 pq:0 rg:0 | total time: 2.08m | eta: 544.1m
step 000048/010000 (0.49%) | loss: 7.086125 | gnorm: 3.76 | lrm: 0.24 | dt: 3479.24ms | tok/sec: 9,418 | bf16_mfu: 70.08 | epoch: 1 pq:0 rg:0 | total time: 2.14m | eta: 544.9m
step 000049/010000 (0.50%) | loss: 7.077899 | gnorm: 2.83 | lrm: 0.25 | dt: 3481.29ms | tok/sec: 9,412 | bf16_mfu: 70.04 | epoch: 1 pq:0 rg:0 | total time: 2.19m | eta: 545.6m
step 000050/010000 (0.51%) | loss: 7.056184 | gnorm: 3.47 | lrm: 0.26 | dt: 3497.03ms | tok/sec: 9,370 | bf16_mfu: 69.72 | epoch: 1 pq:0 rg:0 | total time: 2.25m | eta: 546.4m
step 000051/010000 (0.52%) | loss: 7.050520 | gnorm: 2.06 | lrm: 0.26 | dt: 3487.53ms | tok/sec: 9,395 | bf16_mfu: 69.91 | epoch: 1 pq:0 rg:0 | total time: 2.31m | eta: 547.1m
step 000052/010000 (0.53%) | loss: 7.036651 | gnorm: 2.55 | lrm: 0.27 | dt: 3516.41ms | tok/sec: 9,318 | bf16_mfu: 69.34 | epoch: 1 pq:0 rg:0 | total time: 2.37m | eta: 547.9m
step 000053/010000 (0.54%) | loss: 7.022124 | gnorm: 3.27 | lrm: 0.27 | dt: 3521.09ms | tok/sec: 9,306 | bf16_mfu: 69.25 | epoch: 1 pq:0 rg:0 | total time: 2.43m | eta: 548.7m
step 000054/010000 (0.55%) | loss: 7.000875 | gnorm: 2.87 | lrm: 0.28 | dt: 3523.30ms | tok/sec: 9,300 | bf16_mfu: 69.20 | epoch: 1 pq:0 rg:0 | total time: 2.49m | eta: 549.4m
step 000055/010000 (0.56%) | loss: 6.983052 | gnorm: 2.90 | lrm: 0.28 | dt: 3511.59ms | tok/sec: 9,331 | bf16_mfu: 69.43 | epoch: 1 pq:0 rg:0 | total time: 2.54m | eta: 550.0m
step 000056/010000 (0.57%) | loss: 6.970457 | gnorm: 2.18 | lrm: 0.28 | dt: 3522.71ms | tok/sec: 9,301 | bf16_mfu: 69.21 | epoch: 1 pq:0 rg:0 | total time: 2.60m | eta: 550.7m
step 000057/010000 (0.58%) | loss: 6.943880 | gnorm: 1.83 | lrm: 0.29 | dt: 3532.71ms | tok/sec: 9,275 | bf16_mfu: 69.02 | epoch: 1 pq:0 rg:0 | total time: 2.66m | eta: 551.4m
step 000058/010000 (0.59%) | loss: 6.931055 | gnorm: 2.65 | lrm: 0.29 | dt: 3526.81ms | tok/sec: 9,291 | bf16_mfu: 69.13 | epoch: 1 pq:0 rg:0 | total time: 2.72m | eta: 552.0m
step 000059/010000 (0.60%) | loss: 6.901773 | gnorm: 2.93 | lrm: 0.30 | dt: 3527.46ms | tok/sec: 9,289 | bf16_mfu: 69.12 | epoch: 1 pq:0 rg:0 | total time: 2.78m | eta: 552.6m
step 000060/010000 (0.61%) | loss: 6.880959 | gnorm: 1.88 | lrm: 0.30 | dt: 3516.62ms | tok/sec: 9,318 | bf16_mfu: 69.33 | epoch: 1 pq:0 rg:0 | total time: 2.84m | eta: 553.1m
step 000061/010000 (0.62%) | loss: 6.856678 | gnorm: 4.09 | lrm: 0.31 | dt: 3523.26ms | tok/sec: 9,300 | bf16_mfu: 69.20 | epoch: 1 pq:0 rg:0 | total time: 2.90m | eta: 553.7m
step 000062/010000 (0.63%) | loss: 6.848854 | gnorm: 3.24 | lrm: 0.32 | dt: 3549.54ms | tok/sec: 9,231 | bf16_mfu: 68.69 | epoch: 1 pq:0 rg:0 | total time: 2.96m | eta: 554.3m
step 000063/010000 (0.64%) | loss: 6.830246 | gnorm: 5.18 | lrm: 0.32 | dt: 3555.23ms | tok/sec: 9,216 | bf16_mfu: 68.58 | epoch: 1 pq:0 rg:0 | total time: 3.02m | eta: 554.8m
step 000064/010000 (0.65%) | loss: 6.803929 | gnorm: 3.32 | lrm: 0.33 | dt: 3571.96ms | tok/sec: 9,173 | bf16_mfu: 68.26 | epoch: 1 pq:0 rg:0 | total time: 3.07m | eta: 555.4m
step 000065/010000 (0.66%) | loss: 6.803721 | gnorm: 4.90 | lrm: 0.33 | dt: 3565.98ms | tok/sec: 9,189 | bf16_mfu: 68.37 | epoch: 1 pq:0 rg:0 | total time: 3.13m | eta: 556.0m
step 000066/010000 (0.67%) | loss: 6.787976 | gnorm: 2.82 | lrm: 0.34 | dt: 3578.05ms | tok/sec: 9,158 | bf16_mfu: 68.14 | epoch: 1 pq:0 rg:0 | total time: 3.19m | eta: 556.6m
step 000067/010000 (0.68%) | loss: 6.766354 | gnorm: 4.03 | lrm: 0.34 | dt: 3583.45ms | tok/sec: 9,144 | bf16_mfu: 68.04 | epoch: 1 pq:0 rg:0 | total time: 3.25m | eta: 557.2m
step 000068/010000 (0.69%) | loss: 6.748214 | gnorm: 1.88 | lrm: 0.34 | dt: 3598.16ms | tok/sec: 9,106 | bf16_mfu: 67.76 | epoch: 1 pq:0 rg:0 | total time: 3.31m | eta: 557.8m
step 000069/010000 (0.70%) | loss: 6.723985 | gnorm: 3.96 | lrm: 0.35 | dt: 3613.08ms | tok/sec: 9,069 | bf16_mfu: 67.48 | epoch: 1 pq:0 rg:0 | total time: 3.37m | eta: 558.4m
step 000070/010000 (0.71%) | loss: 6.695728 | gnorm: 2.42 | lrm: 0.35 | dt: 3605.71ms | tok/sec: 9,087 | bf16_mfu: 67.62 | epoch: 1 pq:0 rg:0 | total time: 3.43m | eta: 559.0m
step 000071/010000 (0.72%) | loss: 6.673397 | gnorm: 2.52 | lrm: 0.36 | dt: 3620.88ms | tok/sec: 9,049 | bf16_mfu: 67.34 | epoch: 1 pq:0 rg:0 | total time: 3.49m | eta: 559.6m
step 000072/010000 (0.73%) | loss: 6.642045 | gnorm: 1.88 | lrm: 0.36 | dt: 3623.24ms | tok/sec: 9,043 | bf16_mfu: 67.29 | epoch: 1 pq:0 rg:0 | total time: 3.55m | eta: 560.1m
step 000073/010000 (0.74%) | loss: 6.615764 | gnorm: 3.08 | lrm: 0.37 | dt: 3625.77ms | tok/sec: 9,037 | bf16_mfu: 67.25 | epoch: 1 pq:0 rg:0 | total time: 3.61m | eta: 560.7m
step 000074/010000 (0.75%) | loss: 6.604321 | gnorm: 2.81 | lrm: 0.38 | dt: 3621.50ms | tok/sec: 9,048 | bf16_mfu: 67.33 | epoch: 1 pq:0 rg:0 | total time: 3.68m | eta: 561.2m
step 000075/010000 (0.76%) | loss: 6.567395 | gnorm: 2.37 | lrm: 0.38 | dt: 3627.67ms | tok/sec: 9,032 | bf16_mfu: 67.21 | epoch: 1 pq:0 rg:0 | total time: 3.74m | eta: 561.8m
step 000076/010000 (0.77%) | loss: 6.534319 | gnorm: 2.59 | lrm: 0.39 | dt: 3631.63ms | tok/sec: 9,022 | bf16_mfu: 67.14 | epoch: 1 pq:0 rg:0 | total time: 3.80m | eta: 562.3m
step 000077/010000 (0.78%) | loss: 6.507818 | gnorm: 2.15 | lrm: 0.39 | dt: 3640.16ms | tok/sec: 9,001 | bf16_mfu: 66.98 | epoch: 1 pq:0 rg:0 | total time: 3.86m | eta: 562.8m
step 000078/010000 (0.79%) | loss: 6.486379 | gnorm: 4.65 | lrm: 0.40 | dt: 3632.83ms | tok/sec: 9,019 | bf16_mfu: 67.12 | epoch: 1 pq:0 rg:0 | total time: 3.92m | eta: 563.3m
step 000079/010000 (0.80%) | loss: 6.465536 | gnorm: 2.96 | lrm: 0.40 | dt: 3635.29ms | tok/sec: 9,013 | bf16_mfu: 67.07 | epoch: 1 pq:0 rg:0 | total time: 3.98m | eta: 563.8m
step 000080/010000 (0.81%) | loss: 6.437716 | gnorm: 4.15 | lrm: 0.41 | dt: 3637.19ms | tok/sec: 9,009 | bf16_mfu: 67.04 | epoch: 1 pq:0 rg:0 | total time: 4.04m | eta: 564.3m
step 000081/010000 (0.82%) | loss: 6.436723 | gnorm: 2.94 | lrm: 0.41 | dt: 3627.76ms | tok/sec: 9,032 | bf16_mfu: 67.21 | epoch: 1 pq:0 rg:0 | total time: 4.10m | eta: 564.7m
step 000082/010000 (0.83%) | loss: 6.411449 | gnorm: 3.23 | lrm: 0.41 | dt: 3631.92ms | tok/sec: 9,022 | bf16_mfu: 67.13 | epoch: 1 pq:0 rg:0 | total time: 4.16m | eta: 565.1m
step 000083/010000 (0.84%) | loss: 6.384306 | gnorm: 2.52 | lrm: 0.42 | dt: 3634.82ms | tok/sec: 9,015 | bf16_mfu: 67.08 | epoch: 1 pq:0 rg:0 | total time: 4.22m | eta: 565.6m
step 000084/010000 (0.85%) | loss: 6.350614 | gnorm: 3.00 | lrm: 0.42 | dt: 3641.63ms | tok/sec: 8,998 | bf16_mfu: 66.95 | epoch: 1 pq:0 rg:0 | total time: 4.28m | eta: 566.0m
step 000085/010000 (0.86%) | loss: 6.329153 | gnorm: 3.15 | lrm: 0.43 | dt: 3673.89ms | tok/sec: 8,919 | bf16_mfu: 66.37 | epoch: 1 pq:0 rg:0 | total time: 4.34m | eta: 566.5m
step 000086/010000 (0.87%) | loss: 6.307722 | gnorm: 2.66 | lrm: 0.43 | dt: 3681.52ms | tok/sec: 8,900 | bf16_mfu: 66.23 | epoch: 1 pq:0 rg:0 | total time: 4.40m | eta: 567.0m
step 000087/010000 (0.88%) | loss: 6.273579 | gnorm: 2.58 | lrm: 0.44 | dt: 3685.73ms | tok/sec: 8,890 | bf16_mfu: 66.15 | epoch: 1 pq:0 rg:0 | total time: 4.46m | eta: 567.4m
step 000088/010000 (0.89%) | loss: 6.252129 | gnorm: 2.26 | lrm: 0.45 | dt: 3706.95ms | tok/sec: 8,839 | bf16_mfu: 65.77 | epoch: 1 pq:0 rg:0 | total time: 4.53m | eta: 568.0m
step 000089/010000 (0.90%) | loss: 6.237682 | gnorm: 4.02 | lrm: 0.45 | dt: 3707.72ms | tok/sec: 8,837 | bf16_mfu: 65.76 | epoch: 1 pq:0 rg:0 | total time: 4.59m | eta: 568.5m
step 000090/010000 (0.91%) | loss: 6.210800 | gnorm: 2.75 | lrm: 0.46 | dt: 3711.09ms | tok/sec: 8,829 | bf16_mfu: 65.70 | epoch: 1 pq:0 rg:0 | total time: 4.65m | eta: 569.0m
step 000091/010000 (0.92%) | loss: 6.178153 | gnorm: 3.49 | lrm: 0.46 | dt: 3690.38ms | tok/sec: 8,879 | bf16_mfu: 66.07 | epoch: 1 pq:0 rg:0 | total time: 4.71m | eta: 569.4m
step 000092/010000 (0.93%) | loss: 6.171311 | gnorm: 3.23 | lrm: 0.47 | dt: 3698.66ms | tok/sec: 8,859 | bf16_mfu: 65.92 | epoch: 1 pq:0 rg:0 | total time: 4.77m | eta: 569.8m
step 000093/010000 (0.94%) | loss: 6.150575 | gnorm: 2.79 | lrm: 0.47 | dt: 3696.14ms | tok/sec: 8,865 | bf16_mfu: 65.97 | epoch: 1 pq:0 rg:0 | total time: 4.84m | eta: 570.3m
step 000094/010000 (0.95%) | loss: 6.133159 | gnorm: 2.44 | lrm: 0.47 | dt: 3693.22ms | tok/sec: 8,872 | bf16_mfu: 66.02 | epoch: 1 pq:0 rg:0 | total time: 4.90m | eta: 570.7m
step 000095/010000 (0.96%) | loss: 6.096771 | gnorm: 2.82 | lrm: 0.48 | dt: 3685.11ms | tok/sec: 8,892 | bf16_mfu: 66.16 | epoch: 1 pq:0 rg:0 | total time: 4.96m | eta: 571.0m
step 000096/010000 (0.97%) | loss: 6.069975 | gnorm: 2.81 | lrm: 0.48 | dt: 3698.85ms | tok/sec: 8,858 | bf16_mfu: 65.92 | epoch: 1 pq:0 rg:0 | total time: 5.02m | eta: 571.4m
step 000097/010000 (0.98%) | loss: 6.045651 | gnorm: 2.55 | lrm: 0.49 | dt: 3698.11ms | tok/sec: 8,860 | bf16_mfu: 65.93 | epoch: 1 pq:0 rg:0 | total time: 5.08m | eta: 571.8m
step 000098/010000 (0.99%) | loss: 6.003798 | gnorm: 2.37 | lrm: 0.49 | dt: 3687.02ms | tok/sec: 8,887 | bf16_mfu: 66.13 | epoch: 1 pq:0 rg:0 | total time: 5.14m | eta: 572.2m
step 000099/010000 (1.00%) | loss: 6.024517 | gnorm: 4.99 | lrm: 0.50 | dt: 3690.68ms | tok/sec: 8,878 | bf16_mfu: 66.06 | epoch: 1 pq:0 rg:0 | total time: 5.20m | eta: 572.5m
step 000100/010000 (1.01%) | loss: 6.022686 | gnorm: 3.27 | lrm: 0.51 | dt: 3692.66ms | tok/sec: 8,873 | bf16_mfu: 66.03 | epoch: 1 pq:0 rg:0 | total time: 5.27m | eta: 572.9m
```
