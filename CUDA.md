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
[ARENA-TRAIN-ALLOC] bytes=578814208 buffer_id=133265620992000
[OPTIMIZER-STATE-TOTAL] state_mode=mini total_bytes=140324800 m_bytes=135413760 v_bytes=681664 meta_bytes=4229376 param_bytes=541212672 bytes_per_param=0.259278
Step 00000 | Validation bpb: 3.627409
step 000000/010000 (0.01%) | loss: 10.409557 | gnorm: 2.14 | lrm: 0.01 | dt: 9104.92ms | tok/sec: 3,598 | bf16_mfu: 26.78 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000001/010000 (0.02%) | loss: 10.400826 | gnorm: 2.25 | lrm: 0.01 | dt: 9165.94ms | tok/sec: 3,574 | bf16_mfu: 26.60 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000002/010000 (0.03%) | loss: 10.385291 | gnorm: 2.38 | lrm: 0.01 | dt: 9231.09ms | tok/sec: 3,549 | bf16_mfu: 26.41 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000003/010000 (0.04%) | loss: 10.363379 | gnorm: 2.40 | lrm: 0.02 | dt: 9270.30ms | tok/sec: 3,534 | bf16_mfu: 26.30 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000004/010000 (0.05%) | loss: 10.335743 | gnorm: 2.57 | lrm: 0.03 | dt: 9334.00ms | tok/sec: 3,510 | bf16_mfu: 26.12 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000005/010000 (0.06%) | loss: 10.300509 | gnorm: 2.79 | lrm: 0.03 | dt: 9372.74ms | tok/sec: 3,496 | bf16_mfu: 26.01 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000006/010000 (0.07%) | loss: 10.253898 | gnorm: 3.26 | lrm: 0.04 | dt: 9408.19ms | tok/sec: 3,482 | bf16_mfu: 25.92 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000007/010000 (0.08%) | loss: 10.200096 | gnorm: 3.40 | lrm: 0.04 | dt: 9465.88ms | tok/sec: 3,461 | bf16_mfu: 25.76 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000008/010000 (0.09%) | loss: 10.134733 | gnorm: 3.76 | lrm: 0.04 | dt: 9500.13ms | tok/sec: 3,449 | bf16_mfu: 25.67 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000009/010000 (0.10%) | loss: 10.054007 | gnorm: 4.35 | lrm: 0.05 | dt: 9534.27ms | tok/sec: 3,436 | bf16_mfu: 25.57 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000010/010000 (0.11%) | loss: 9.960071 | gnorm: 4.87 | lrm: 0.06 | dt: 9580.88ms | tok/sec: 3,420 | bf16_mfu: 25.45 | epoch: 1 pq:0 rg:0 | total time: 0.16m | eta: 1595.2m
step 000011/010000 (0.12%) | loss: 9.839648 | gnorm: 5.48 | lrm: 0.06 | dt: 9605.57ms | tok/sec: 3,411 | bf16_mfu: 25.38 | epoch: 1 pq:0 rg:0 | total time: 0.32m | eta: 1597.1m
step 000012/010000 (0.13%) | loss: 9.709447 | gnorm: 5.56 | lrm: 0.07 | dt: 9634.43ms | tok/sec: 3,401 | bf16_mfu: 25.31 | epoch: 1 pq:0 rg:0 | total time: 0.48m | eta: 1599.2m
step 000013/010000 (0.14%) | loss: 9.583361 | gnorm: 10.89 | lrm: 0.07 | dt: 9663.75ms | tok/sec: 3,390 | bf16_mfu: 25.23 | epoch: 1 pq:0 rg:0 | total time: 0.64m | eta: 1601.4m
step 000014/010000 (0.15%) | loss: 9.461369 | gnorm: 21.11 | lrm: 0.07 | dt: 9671.72ms | tok/sec: 3,388 | bf16_mfu: 25.21 | epoch: 1 pq:0 rg:0 | total time: 0.80m | eta: 1603.0m
step 000015/010000 (0.16%) | loss: 9.350559 | gnorm: 27.21 | lrm: 0.08 | dt: 9717.29ms | tok/sec: 3,372 | bf16_mfu: 25.09 | epoch: 1 pq:0 rg:0 | total time: 0.96m | eta: 1605.2m
step 000016/010000 (0.17%) | loss: 9.244800 | gnorm: 32.99 | lrm: 0.09 | dt: 9744.05ms | tok/sec: 3,362 | bf16_mfu: 25.02 | epoch: 1 pq:0 rg:0 | total time: 1.13m | eta: 1607.4m
step 000017/010000 (0.18%) | loss: 9.167045 | gnorm: 41.56 | lrm: 0.09 | dt: 9726.22ms | tok/sec: 3,369 | bf16_mfu: 25.07 | epoch: 1 pq:0 rg:0 | total time: 1.29m | eta: 1608.6m
step 000018/010000 (0.19%) | loss: 9.075729 | gnorm: 41.94 | lrm: 0.10 | dt: 9721.04ms | tok/sec: 3,370 | bf16_mfu: 25.08 | epoch: 1 pq:0 rg:0 | total time: 1.45m | eta: 1609.4m
step 000019/010000 (0.20%) | loss: 8.965272 | gnorm: 33.05 | lrm: 0.10 | dt: 9713.34ms | tok/sec: 3,373 | bf16_mfu: 25.10 | epoch: 1 pq:0 rg:0 | total time: 1.61m | eta: 1609.9m
step 000020/010000 (0.21%) | loss: 8.860403 | gnorm: 26.94 | lrm: 0.10 | dt: 9740.86ms | tok/sec: 3,363 | bf16_mfu: 25.03 | epoch: 1 pq:0 rg:0 | total time: 1.78m | eta: 1610.7m
step 000021/010000 (0.22%) | loss: 8.743845 | gnorm: 26.35 | lrm: 0.11 | dt: 9769.86ms | tok/sec: 3,353 | bf16_mfu: 24.96 | epoch: 1 pq:0 rg:0 | total time: 1.94m | eta: 1611.7m
step 000022/010000 (0.23%) | loss: 8.640016 | gnorm: 23.88 | lrm: 0.12 | dt: 9785.13ms | tok/sec: 3,348 | bf16_mfu: 24.92 | epoch: 1 pq:0 rg:0 | total time: 2.10m | eta: 1612.8m
step 000023/010000 (0.24%) | loss: 8.520201 | gnorm: 18.59 | lrm: 0.12 | dt: 9866.91ms | tok/sec: 3,320 | bf16_mfu: 24.71 | epoch: 1 pq:0 rg:0 | total time: 2.27m | eta: 1614.6m
step 000024/010000 (0.25%) | loss: 8.416861 | gnorm: 14.49 | lrm: 0.12 | dt: 10016.40ms | tok/sec: 3,271 | bf16_mfu: 24.34 | epoch: 1 pq:0 rg:0 | total time: 2.43m | eta: 1617.9m
step 000025/010000 (0.26%) | loss: 8.306340 | gnorm: 11.13 | lrm: 0.13 | dt: 10006.64ms | tok/sec: 3,274 | bf16_mfu: 24.37 | epoch: 1 pq:0 rg:0 | total time: 2.60m | eta: 1620.6m
step 000026/010000 (0.27%) | loss: 8.192294 | gnorm: 10.25 | lrm: 0.14 | dt: 9943.89ms | tok/sec: 3,295 | bf16_mfu: 24.52 | epoch: 1 pq:0 rg:0 | total time: 2.77m | eta: 1622.3m
step 000027/010000 (0.28%) | loss: 8.095827 | gnorm: 8.21 | lrm: 0.14 | dt: 9897.38ms | tok/sec: 3,310 | bf16_mfu: 24.64 | epoch: 1 pq:0 rg:0 | total time: 2.93m | eta: 1623.4m
step 000028/010000 (0.29%) | loss: 7.995795 | gnorm: 7.83 | lrm: 0.14 | dt: 9846.78ms | tok/sec: 3,327 | bf16_mfu: 24.76 | epoch: 1 pq:0 rg:0 | total time: 3.09m | eta: 1624.0m
step 000029/010000 (0.30%) | loss: 7.909002 | gnorm: 8.85 | lrm: 0.15 | dt: 9852.46ms | tok/sec: 3,325 | bf16_mfu: 24.75 | epoch: 1 pq:0 rg:0 | total time: 3.26m | eta: 1624.5m
step 000030/010000 (0.31%) | loss: 7.819848 | gnorm: 7.29 | lrm: 0.15 | dt: 9864.42ms | tok/sec: 3,321 | bf16_mfu: 24.72 | epoch: 1 pq:0 rg:0 | total time: 3.42m | eta: 1625.0m
step 000031/010000 (0.32%) | loss: 7.754738 | gnorm: 9.34 | lrm: 0.16 | dt: 9911.84ms | tok/sec: 3,305 | bf16_mfu: 24.60 | epoch: 1 pq:0 rg:0 | total time: 3.59m | eta: 1625.9m
step 000032/010000 (0.33%) | loss: 7.685805 | gnorm: 10.19 | lrm: 0.17 | dt: 9935.43ms | tok/sec: 3,298 | bf16_mfu: 24.54 | epoch: 1 pq:0 rg:0 | total time: 3.75m | eta: 1626.8m
step 000033/010000 (0.34%) | loss: 7.639430 | gnorm: 7.96 | lrm: 0.17 | dt: 9914.08ms | tok/sec: 3,305 | bf16_mfu: 24.59 | epoch: 1 pq:0 rg:0 | total time: 3.92m | eta: 1627.5m
step 000034/010000 (0.35%) | loss: 7.570188 | gnorm: 5.80 | lrm: 0.17 | dt: 9917.46ms | tok/sec: 3,304 | bf16_mfu: 24.59 | epoch: 1 pq:0 rg:0 | total time: 4.08m | eta: 1628.1m
step 000035/010000 (0.36%) | loss: 7.534194 | gnorm: 4.62 | lrm: 0.18 | dt: 9932.87ms | tok/sec: 3,298 | bf16_mfu: 24.55 | epoch: 1 pq:0 rg:0 | total time: 4.25m | eta: 1628.8m
step 000036/010000 (0.37%) | loss: 7.484643 | gnorm: 5.35 | lrm: 0.18 | dt: 9920.44ms | tok/sec: 3,303 | bf16_mfu: 24.58 | epoch: 1 pq:0 rg:0 | total time: 4.42m | eta: 1629.3m
step 000037/010000 (0.38%) | loss: 7.444442 | gnorm: 5.97 | lrm: 0.19 | dt: 9911.86ms | tok/sec: 3,305 | bf16_mfu: 24.60 | epoch: 1 pq:0 rg:0 | total time: 4.58m | eta: 1629.7m
step 000038/010000 (0.39%) | loss: 7.396407 | gnorm: 3.57 | lrm: 0.20 | dt: 9905.86ms | tok/sec: 3,307 | bf16_mfu: 24.61 | epoch: 1 pq:0 rg:0 | total time: 4.75m | eta: 1630.1m
step 000039/010000 (0.40%) | loss: 7.352924 | gnorm: 3.45 | lrm: 0.20 | dt: 9909.45ms | tok/sec: 3,306 | bf16_mfu: 24.60 | epoch: 1 pq:0 rg:0 | total time: 4.91m | eta: 1630.4m
step 000040/010000 (0.41%) | loss: 7.317660 | gnorm: 4.46 | lrm: 0.20 | dt: 9915.13ms | tok/sec: 3,304 | bf16_mfu: 24.59 | epoch: 1 pq:0 rg:0 | total time: 5.08m | eta: 1630.8m
step 000041/010000 (0.42%) | loss: 7.275710 | gnorm: 3.35 | lrm: 0.21 | dt: 9916.18ms | tok/sec: 3,304 | bf16_mfu: 24.59 | epoch: 1 pq:0 rg:0 | total time: 5.24m | eta: 1631.1m
step 000042/010000 (0.43%) | loss: 7.245729 | gnorm: 2.77 | lrm: 0.21 | dt: 9927.27ms | tok/sec: 3,300 | bf16_mfu: 24.56 | epoch: 1 pq:0 rg:0 | total time: 5.41m | eta: 1631.4m
step 000043/010000 (0.44%) | loss: 7.213221 | gnorm: 2.74 | lrm: 0.22 | dt: 9938.98ms | tok/sec: 3,296 | bf16_mfu: 24.53 | epoch: 1 pq:0 rg:0 | total time: 5.57m | eta: 1631.8m
step 000044/010000 (0.45%) | loss: 7.191519 | gnorm: 2.31 | lrm: 0.23 | dt: 9922.18ms | tok/sec: 3,302 | bf16_mfu: 24.57 | epoch: 1 pq:0 rg:0 | total time: 5.74m | eta: 1632.1m
step 000045/010000 (0.46%) | loss: 7.155738 | gnorm: 1.83 | lrm: 0.23 | dt: 9948.66ms | tok/sec: 3,293 | bf16_mfu: 24.51 | epoch: 1 pq:0 rg:0 | total time: 5.90m | eta: 1632.4m
step 000046/010000 (0.47%) | loss: 7.129458 | gnorm: 3.67 | lrm: 0.23 | dt: 9947.68ms | tok/sec: 3,294 | bf16_mfu: 24.51 | epoch: 1 pq:0 rg:0 | total time: 6.07m | eta: 1632.7m
step 000047/010000 (0.48%) | loss: 7.114981 | gnorm: 2.39 | lrm: 0.24 | dt: 9936.44ms | tok/sec: 3,297 | bf16_mfu: 24.54 | epoch: 1 pq:0 rg:0 | total time: 6.23m | eta: 1633.0m
step 000048/010000 (0.49%) | loss: 7.086145 | gnorm: 3.76 | lrm: 0.24 | dt: 9957.22ms | tok/sec: 3,290 | bf16_mfu: 24.49 | epoch: 1 pq:0 rg:0 | total time: 6.40m | eta: 1633.3m
step 000049/010000 (0.50%) | loss: 7.077922 | gnorm: 2.83 | lrm: 0.25 | dt: 9976.26ms | tok/sec: 3,284 | bf16_mfu: 24.44 | epoch: 1 pq:0 rg:0 | total time: 6.57m | eta: 1633.7m
step 000050/010000 (0.51%) | loss: 7.056219 | gnorm: 3.48 | lrm: 0.26 | dt: 10006.57ms | tok/sec: 3,274 | bf16_mfu: 24.37 | epoch: 1 pq:0 rg:0 | total time: 6.73m | eta: 1634.1m
step 000051/010000 (0.52%) | loss: 7.050574 | gnorm: 2.05 | lrm: 0.26 | dt: 9995.77ms | tok/sec: 3,278 | bf16_mfu: 24.39 | epoch: 1 pq:0 rg:0 | total time: 6.90m | eta: 1634.5m
step 000052/010000 (0.53%) | loss: 7.036734 | gnorm: 2.57 | lrm: 0.27 | dt: 9997.95ms | tok/sec: 3,277 | bf16_mfu: 24.39 | epoch: 1 pq:0 rg:0 | total time: 7.07m | eta: 1634.9m
step 000053/010000 (0.54%) | loss: 7.022187 | gnorm: 3.23 | lrm: 0.27 | dt: 9998.69ms | tok/sec: 3,277 | bf16_mfu: 24.39 | epoch: 1 pq:0 rg:0 | total time: 7.23m | eta: 1635.3m
step 000054/010000 (0.55%) | loss: 7.000917 | gnorm: 2.84 | lrm: 0.28 | dt: 10019.72ms | tok/sec: 3,270 | bf16_mfu: 24.33 | epoch: 1 pq:0 rg:0 | total time: 7.40m | eta: 1635.7m
step 000055/010000 (0.56%) | loss: 6.983043 | gnorm: 2.88 | lrm: 0.28 | dt: 10034.46ms | tok/sec: 3,265 | bf16_mfu: 24.30 | epoch: 1 pq:0 rg:0 | total time: 7.57m | eta: 1636.1m
step 000056/010000 (0.57%) | loss: 6.970413 | gnorm: 2.17 | lrm: 0.28 | dt: 10013.51ms | tok/sec: 3,272 | bf16_mfu: 24.35 | epoch: 1 pq:0 rg:0 | total time: 7.73m | eta: 1636.5m
step 000057/010000 (0.58%) | loss: 6.943825 | gnorm: 1.83 | lrm: 0.29 | dt: 10005.94ms | tok/sec: 3,274 | bf16_mfu: 24.37 | epoch: 1 pq:0 rg:0 | total time: 7.90m | eta: 1636.8m
step 000058/010000 (0.59%) | loss: 6.930971 | gnorm: 2.66 | lrm: 0.29 | dt: 9977.03ms | tok/sec: 3,284 | bf16_mfu: 24.44 | epoch: 1 pq:0 rg:0 | total time: 8.07m | eta: 1636.9m
step 000059/010000 (0.60%) | loss: 6.901660 | gnorm: 2.89 | lrm: 0.30 | dt: 9972.59ms | tok/sec: 3,285 | bf16_mfu: 24.45 | epoch: 1 pq:0 rg:0 | total time: 8.23m | eta: 1637.1m
step 000060/010000 (0.61%) | loss: 6.880845 | gnorm: 1.87 | lrm: 0.30 | dt: 9996.67ms | tok/sec: 3,277 | bf16_mfu: 24.39 | epoch: 1 pq:0 rg:0 | total time: 8.40m | eta: 1637.3m
step 000061/010000 (0.62%) | loss: 6.856875 | gnorm: 4.25 | lrm: 0.31 | dt: 10023.93ms | tok/sec: 3,268 | bf16_mfu: 24.32 | epoch: 1 pq:0 rg:0 | total time: 8.57m | eta: 1637.6m
step 000062/010000 (0.63%) | loss: 6.849539 | gnorm: 3.42 | lrm: 0.32 | dt: 10021.10ms | tok/sec: 3,269 | bf16_mfu: 24.33 | epoch: 1 pq:0 rg:0 | total time: 8.73m | eta: 1637.8m
step 000063/010000 (0.64%) | loss: 6.830782 | gnorm: 5.15 | lrm: 0.32 | dt: 10059.64ms | tok/sec: 3,257 | bf16_mfu: 24.24 | epoch: 1 pq:0 rg:0 | total time: 8.90m | eta: 1638.2m
step 000064/010000 (0.65%) | loss: 6.804507 | gnorm: 3.36 | lrm: 0.33 | dt: 10048.58ms | tok/sec: 3,260 | bf16_mfu: 24.26 | epoch: 1 pq:0 rg:0 | total time: 9.07m | eta: 1638.5m
step 000065/010000 (0.66%) | loss: 6.804696 | gnorm: 5.02 | lrm: 0.33 | dt: 10053.92ms | tok/sec: 3,259 | bf16_mfu: 24.25 | epoch: 1 pq:0 rg:0 | total time: 9.24m | eta: 1638.8m
step 000066/010000 (0.67%) | loss: 6.789240 | gnorm: 3.04 | lrm: 0.34 | dt: 10016.67ms | tok/sec: 3,271 | bf16_mfu: 24.34 | epoch: 1 pq:0 rg:0 | total time: 9.40m | eta: 1639.0m
step 000067/010000 (0.68%) | loss: 6.768732 | gnorm: 4.22 | lrm: 0.34 | dt: 10026.90ms | tok/sec: 3,268 | bf16_mfu: 24.32 | epoch: 1 pq:0 rg:0 | total time: 9.57m | eta: 1639.2m
step 000068/010000 (0.69%) | loss: 6.750490 | gnorm: 2.05 | lrm: 0.34 | dt: 10028.55ms | tok/sec: 3,267 | bf16_mfu: 24.31 | epoch: 1 pq:0 rg:0 | total time: 9.74m | eta: 1639.4m
step 000069/010000 (0.70%) | loss: 6.728045 | gnorm: 5.12 | lrm: 0.35 | dt: 10028.26ms | tok/sec: 3,267 | bf16_mfu: 24.31 | epoch: 1 pq:0 rg:0 | total time: 9.91m | eta: 1639.6m
step 000070/010000 (0.71%) | loss: 6.702079 | gnorm: 3.25 | lrm: 0.35 | dt: 10053.23ms | tok/sec: 3,259 | bf16_mfu: 24.25 | epoch: 1 pq:0 rg:0 | total time: 10.07m | eta: 1639.8m
step 000071/010000 (0.72%) | loss: 6.680676 | gnorm: 2.90 | lrm: 0.36 | dt: 10044.52ms | tok/sec: 3,262 | bf16_mfu: 24.27 | epoch: 1 pq:0 rg:0 | total time: 10.24m | eta: 1640.0m
step 000072/010000 (0.73%) | loss: 6.650156 | gnorm: 2.62 | lrm: 0.36 | dt: 10026.41ms | tok/sec: 3,268 | bf16_mfu: 24.32 | epoch: 1 pq:0 rg:0 | total time: 10.41m | eta: 1640.1m
step 000073/010000 (0.74%) | loss: 6.625279 | gnorm: 2.85 | lrm: 0.37 | dt: 10049.27ms | tok/sec: 3,260 | bf16_mfu: 24.26 | epoch: 1 pq:0 rg:0 | total time: 10.58m | eta: 1640.3m
step 000074/010000 (0.75%) | loss: 6.611975 | gnorm: 3.35 | lrm: 0.38 | dt: 10038.41ms | tok/sec: 3,264 | bf16_mfu: 24.29 | epoch: 1 pq:0 rg:0 | total time: 10.74m | eta: 1640.5m
step 000075/010000 (0.76%) | loss: 6.575525 | gnorm: 2.22 | lrm: 0.38 | dt: 10049.91ms | tok/sec: 3,260 | bf16_mfu: 24.26 | epoch: 1 pq:0 rg:0 | total time: 10.91m | eta: 1640.6m
step 000076/010000 (0.77%) | loss: 6.543352 | gnorm: 2.74 | lrm: 0.39 | dt: 10062.44ms | tok/sec: 3,256 | bf16_mfu: 24.23 | epoch: 1 pq:0 rg:0 | total time: 11.08m | eta: 1640.8m
step 000077/010000 (0.78%) | loss: 6.516914 | gnorm: 2.48 | lrm: 0.39 | dt: 10063.32ms | tok/sec: 3,256 | bf16_mfu: 24.23 | epoch: 1 pq:0 rg:0 | total time: 11.25m | eta: 1641.0m
step 000078/010000 (0.79%) | loss: 6.493107 | gnorm: 2.40 | lrm: 0.40 | dt: 10073.39ms | tok/sec: 3,252 | bf16_mfu: 24.20 | epoch: 1 pq:0 rg:0 | total time: 11.41m | eta: 1641.2m
step 000079/010000 (0.80%) | loss: 6.469983 | gnorm: 2.18 | lrm: 0.40 | dt: 10050.83ms | tok/sec: 3,260 | bf16_mfu: 24.26 | epoch: 1 pq:0 rg:0 | total time: 11.58m | eta: 1641.3m
step 000080/010000 (0.81%) | loss: 6.435022 | gnorm: 3.00 | lrm: 0.41 | dt: 10070.31ms | tok/sec: 3,253 | bf16_mfu: 24.21 | epoch: 1 pq:0 rg:0 | total time: 11.75m | eta: 1641.5m
step 000081/010000 (0.82%) | loss: 6.433889 | gnorm: 2.55 | lrm: 0.41 | dt: 10039.05ms | tok/sec: 3,264 | bf16_mfu: 24.29 | epoch: 1 pq:0 rg:0 | total time: 11.92m | eta: 1641.6m
step 000082/010000 (0.83%) | loss: 6.406215 | gnorm: 2.64 | lrm: 0.41 | dt: 10023.08ms | tok/sec: 3,269 | bf16_mfu: 24.33 | epoch: 1 pq:0 rg:0 | total time: 12.08m | eta: 1641.6m
step 000083/010000 (0.84%) | loss: 6.378140 | gnorm: 3.05 | lrm: 0.42 | dt: 10041.37ms | tok/sec: 3,263 | bf16_mfu: 24.28 | epoch: 1 pq:0 rg:0 | total time: 12.25m | eta: 1641.7m
step 000084/010000 (0.85%) | loss: 6.340802 | gnorm: 2.70 | lrm: 0.42 | dt: 10023.01ms | tok/sec: 3,269 | bf16_mfu: 24.33 | epoch: 1 pq:0 rg:0 | total time: 12.42m | eta: 1641.8m
step 000085/010000 (0.86%) | loss: 6.318459 | gnorm: 2.91 | lrm: 0.43 | dt: 10024.31ms | tok/sec: 3,268 | bf16_mfu: 24.32 | epoch: 1 pq:0 rg:0 | total time: 12.58m | eta: 1641.8m
step 000086/010000 (0.87%) | loss: 6.297043 | gnorm: 2.13 | lrm: 0.43 | dt: 10063.29ms | tok/sec: 3,256 | bf16_mfu: 24.23 | epoch: 1 pq:0 rg:0 | total time: 12.75m | eta: 1641.9m
step 000087/010000 (0.88%) | loss: 6.263374 | gnorm: 2.61 | lrm: 0.44 | dt: 10035.87ms | tok/sec: 3,265 | bf16_mfu: 24.30 | epoch: 1 pq:0 rg:0 | total time: 12.92m | eta: 1641.9m
step 000088/010000 (0.89%) | loss: 6.242161 | gnorm: 2.04 | lrm: 0.45 | dt: 10059.04ms | tok/sec: 3,257 | bf16_mfu: 24.24 | epoch: 1 pq:0 rg:0 | total time: 13.09m | eta: 1642.0m
step 000089/010000 (0.90%) | loss: 6.227284 | gnorm: 4.77 | lrm: 0.45 | dt: 10067.52ms | tok/sec: 3,254 | bf16_mfu: 24.22 | epoch: 1 pq:0 rg:0 | total time: 13.25m | eta: 1642.1m
step 000090/010000 (0.91%) | loss: 6.201598 | gnorm: 3.22 | lrm: 0.46 | dt: 10039.10ms | tok/sec: 3,264 | bf16_mfu: 24.29 | epoch: 1 pq:0 rg:0 | total time: 13.42m | eta: 1642.2m
step 000091/010000 (0.92%) | loss: 6.168839 | gnorm: 3.42 | lrm: 0.46 | dt: 10038.83ms | tok/sec: 3,264 | bf16_mfu: 24.29 | epoch: 1 pq:0 rg:0 | total time: 13.59m | eta: 1642.2m
step 000092/010000 (0.93%) | loss: 6.165336 | gnorm: 3.48 | lrm: 0.47 | dt: 10058.83ms | tok/sec: 3,257 | bf16_mfu: 24.24 | epoch: 1 pq:0 rg:0 | total time: 13.76m | eta: 1642.3m
step 000093/010000 (0.94%) | loss: 6.144816 | gnorm: 2.19 | lrm: 0.47 | dt: 10068.13ms | tok/sec: 3,254 | bf16_mfu: 24.22 | epoch: 1 pq:0 rg:0 | total time: 13.93m | eta: 1642.3m
step 000094/010000 (0.95%) | loss: 6.127169 | gnorm: 2.52 | lrm: 0.47 | dt: 10053.11ms | tok/sec: 3,259 | bf16_mfu: 24.25 | epoch: 1 pq:0 rg:0 | total time: 14.09m | eta: 1642.4m
step 000095/010000 (0.96%) | loss: 6.091259 | gnorm: 2.76 | lrm: 0.48 | dt: 10058.96ms | tok/sec: 3,257 | bf16_mfu: 24.24 | epoch: 1 pq:0 rg:0 | total time: 14.26m | eta: 1642.4m
step 000096/010000 (0.97%) | loss: 6.064556 | gnorm: 2.77 | lrm: 0.48 | dt: 10060.98ms | tok/sec: 3,256 | bf16_mfu: 24.23 | epoch: 1 pq:0 rg:0 | total time: 14.43m | eta: 1642.5m
step 000097/010000 (0.98%) | loss: 6.040815 | gnorm: 2.93 | lrm: 0.49 | dt: 10070.53ms | tok/sec: 3,253 | bf16_mfu: 24.21 | epoch: 1 pq:0 rg:0 | total time: 14.60m | eta: 1642.5m
step 000098/010000 (0.99%) | loss: 5.999258 | gnorm: 3.19 | lrm: 0.49 | dt: 10053.79ms | tok/sec: 3,259 | bf16_mfu: 24.25 | epoch: 1 pq:0 rg:0 | total time: 14.76m | eta: 1642.5m
step 000099/010000 (1.00%) | loss: 6.016325 | gnorm: 2.96 | lrm: 0.50 | dt: 10057.64ms | tok/sec: 3,258 | bf16_mfu: 24.24 | epoch: 1 pq:0 rg:0 | total time: 14.93m | eta: 1642.6m
step 000100/010000 (1.01%) | loss: 6.016294 | gnorm: 3.68 | lrm: 0.51 | dt: 10077.36ms | tok/sec: 3,251 | bf16_mfu: 24.20 | epoch: 1 pq:0 rg:0 | total time: 15.10m | eta: 1642.6m
```
