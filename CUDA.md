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

训练日志：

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
[ARENA-TRAIN-ALLOC] bytes=578814208 buffer_id=139259516289024
[OPTIMIZER-STATE-TOTAL] state_mode=mini total_bytes=140324800 m_bytes=135413760 v_bytes=681664 meta_bytes=4229376 param_bytes=541212672 bytes_per_param=0.259278
Step 00000 | Validation bpb: 3.627409
step 000000/010000 (0.01%) | loss: 10.409557 | gnorm: 2.14 | lrm: 0.01 | dt: 10754.10ms | tok/sec: 3,047 | bf16_mfu: 22.67 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000001/010000 (0.02%) | loss: 10.400826 | gnorm: 2.25 | lrm: 0.01 | dt: 10976.04ms | tok/sec: 2,985 | bf16_mfu: 22.21 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000002/010000 (0.03%) | loss: 10.385291 | gnorm: 2.38 | lrm: 0.01 | dt: 11138.98ms | tok/sec: 2,941 | bf16_mfu: 21.89 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000003/010000 (0.04%) | loss: 10.363379 | gnorm: 2.40 | lrm: 0.02 | dt: 11363.48ms | tok/sec: 2,883 | bf16_mfu: 21.46 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000004/010000 (0.05%) | loss: 10.335743 | gnorm: 2.57 | lrm: 0.03 | dt: 11654.35ms | tok/sec: 2,811 | bf16_mfu: 20.92 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000005/010000 (0.06%) | loss: 10.300509 | gnorm: 2.79 | lrm: 0.03 | dt: 11901.98ms | tok/sec: 2,753 | bf16_mfu: 20.49 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000006/010000 (0.07%) | loss: 10.253898 | gnorm: 3.26 | lrm: 0.04 | dt: 12037.69ms | tok/sec: 2,722 | bf16_mfu: 20.25 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000007/010000 (0.08%) | loss: 10.200097 | gnorm: 3.40 | lrm: 0.04 | dt: 11974.20ms | tok/sec: 2,736 | bf16_mfu: 20.36 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000008/010000 (0.09%) | loss: 10.134734 | gnorm: 3.76 | lrm: 0.04 | dt: 11812.34ms | tok/sec: 2,774 | bf16_mfu: 20.64 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000009/010000 (0.10%) | loss: 10.054008 | gnorm: 4.35 | lrm: 0.05 | dt: 11633.48ms | tok/sec: 2,816 | bf16_mfu: 20.96 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000010/010000 (0.11%) | loss: 9.960072 | gnorm: 4.87 | lrm: 0.06 | dt: 11595.52ms | tok/sec: 2,825 | bf16_mfu: 21.03 | epoch: 1 pq:0 rg:0 | total time: 0.19m | eta: 1930.7m
step 000011/010000 (0.12%) | loss: 9.839649 | gnorm: 5.48 | lrm: 0.06 | dt: 11650.87ms | tok/sec: 2,812 | bf16_mfu: 20.93 | epoch: 1 pq:0 rg:0 | total time: 0.39m | eta: 1935.1m
step 000012/010000 (0.13%) | loss: 9.709449 | gnorm: 5.56 | lrm: 0.07 | dt: 11719.37ms | tok/sec: 2,796 | bf16_mfu: 20.81 | epoch: 1 pq:0 rg:0 | total time: 0.58m | eta: 1940.2m
step 000013/010000 (0.14%) | loss: 9.583363 | gnorm: 10.89 | lrm: 0.07 | dt: 11755.06ms | tok/sec: 2,787 | bf16_mfu: 20.74 | epoch: 1 pq:0 rg:0 | total time: 0.78m | eta: 1944.2m
step 000014/010000 (0.15%) | loss: 9.461370 | gnorm: 21.11 | lrm: 0.07 | dt: 11832.90ms | tok/sec: 2,769 | bf16_mfu: 20.61 | epoch: 1 pq:0 rg:0 | total time: 0.98m | eta: 1949.1m
step 000015/010000 (0.16%) | loss: 9.350561 | gnorm: 27.21 | lrm: 0.08 | dt: 11804.61ms | tok/sec: 2,775 | bf16_mfu: 20.65 | epoch: 1 pq:0 rg:0 | total time: 1.17m | eta: 1951.5m
step 000016/010000 (0.17%) | loss: 9.244802 | gnorm: 32.98 | lrm: 0.09 | dt: 11817.02ms | tok/sec: 2,772 | bf16_mfu: 20.63 | epoch: 1 pq:0 rg:0 | total time: 1.37m | eta: 1953.4m
step 000017/010000 (0.18%) | loss: 9.167046 | gnorm: 41.56 | lrm: 0.09 | dt: 11818.32ms | tok/sec: 2,772 | bf16_mfu: 20.63 | epoch: 1 pq:0 rg:0 | total time: 1.57m | eta: 1954.9m
step 000018/010000 (0.19%) | loss: 9.075729 | gnorm: 41.94 | lrm: 0.10 | dt: 11819.88ms | tok/sec: 2,772 | bf16_mfu: 20.63 | epoch: 1 pq:0 rg:0 | total time: 1.76m | eta: 1956.0m
step 000019/010000 (0.20%) | loss: 8.965272 | gnorm: 33.05 | lrm: 0.10 | dt: 11797.44ms | tok/sec: 2,777 | bf16_mfu: 20.67 | epoch: 1 pq:0 rg:0 | total time: 1.96m | eta: 1956.5m
step 000020/010000 (0.21%) | loss: 8.860402 | gnorm: 26.94 | lrm: 0.10 | dt: 11757.88ms | tok/sec: 2,786 | bf16_mfu: 20.74 | epoch: 1 pq:0 rg:0 | total time: 2.16m | eta: 1956.2m
step 000021/010000 (0.22%) | loss: 8.743844 | gnorm: 26.35 | lrm: 0.11 | dt: 11675.34ms | tok/sec: 2,806 | bf16_mfu: 20.88 | epoch: 1 pq:0 rg:0 | total time: 2.35m | eta: 1954.8m
step 000022/010000 (0.23%) | loss: 8.640014 | gnorm: 23.88 | lrm: 0.12 | dt: 11668.43ms | tok/sec: 2,808 | bf16_mfu: 20.90 | epoch: 1 pq:0 rg:0 | total time: 2.55m | eta: 1953.5m
step 000023/010000 (0.24%) | loss: 8.520199 | gnorm: 18.59 | lrm: 0.12 | dt: 11630.87ms | tok/sec: 2,817 | bf16_mfu: 20.96 | epoch: 1 pq:0 rg:0 | total time: 2.74m | eta: 1952.0m
step 000024/010000 (0.25%) | loss: 8.416860 | gnorm: 14.49 | lrm: 0.12 | dt: 11635.73ms | tok/sec: 2,816 | bf16_mfu: 20.95 | epoch: 1 pq:0 rg:0 | total time: 2.93m | eta: 1950.6m
step 000025/010000 (0.26%) | loss: 8.306338 | gnorm: 11.13 | lrm: 0.13 | dt: 11699.17ms | tok/sec: 2,800 | bf16_mfu: 20.84 | epoch: 1 pq:0 rg:0 | total time: 3.13m | eta: 1950.1m
step 000026/010000 (0.27%) | loss: 8.192292 | gnorm: 10.25 | lrm: 0.14 | dt: 11750.36ms | tok/sec: 2,788 | bf16_mfu: 20.75 | epoch: 1 pq:0 rg:0 | total time: 3.32m | eta: 1950.1m
step 000027/010000 (0.28%) | loss: 8.095825 | gnorm: 8.20 | lrm: 0.14 | dt: 11736.91ms | tok/sec: 2,791 | bf16_mfu: 20.77 | epoch: 1 pq:0 rg:0 | total time: 3.52m | eta: 1950.0m
step 000028/010000 (0.29%) | loss: 7.995793 | gnorm: 7.83 | lrm: 0.14 | dt: 11790.38ms | tok/sec: 2,779 | bf16_mfu: 20.68 | epoch: 1 pq:0 rg:0 | total time: 3.72m | eta: 1950.3m
step 000029/010000 (0.30%) | loss: 7.909000 | gnorm: 8.85 | lrm: 0.15 | dt: 11781.30ms | tok/sec: 2,781 | bf16_mfu: 20.70 | epoch: 1 pq:0 rg:0 | total time: 3.91m | eta: 1950.5m
step 000030/010000 (0.31%) | loss: 7.819846 | gnorm: 7.29 | lrm: 0.15 | dt: 11763.43ms | tok/sec: 2,785 | bf16_mfu: 20.73 | epoch: 1 pq:0 rg:0 | total time: 4.11m | eta: 1950.5m
step 000031/010000 (0.32%) | loss: 7.754737 | gnorm: 9.34 | lrm: 0.16 | dt: 11801.38ms | tok/sec: 2,776 | bf16_mfu: 20.66 | epoch: 1 pq:0 rg:0 | total time: 4.31m | eta: 1950.8m
step 000032/010000 (0.33%) | loss: 7.685803 | gnorm: 10.19 | lrm: 0.17 | dt: 11769.56ms | tok/sec: 2,784 | bf16_mfu: 20.72 | epoch: 1 pq:0 rg:0 | total time: 4.50m | eta: 1950.8m
step 000033/010000 (0.34%) | loss: 7.639428 | gnorm: 7.96 | lrm: 0.17 | dt: 11711.41ms | tok/sec: 2,797 | bf16_mfu: 20.82 | epoch: 1 pq:0 rg:0 | total time: 4.70m | eta: 1950.4m
step 000034/010000 (0.35%) | loss: 7.570186 | gnorm: 5.80 | lrm: 0.17 | dt: 11705.34ms | tok/sec: 2,799 | bf16_mfu: 20.83 | epoch: 1 pq:0 rg:0 | total time: 4.89m | eta: 1949.9m
step 000035/010000 (0.36%) | loss: 7.534192 | gnorm: 4.62 | lrm: 0.18 | dt: 11680.33ms | tok/sec: 2,805 | bf16_mfu: 20.87 | epoch: 1 pq:0 rg:0 | total time: 5.09m | eta: 1949.4m
step 000036/010000 (0.37%) | loss: 7.484641 | gnorm: 5.35 | lrm: 0.18 | dt: 11653.71ms | tok/sec: 2,811 | bf16_mfu: 20.92 | epoch: 1 pq:0 rg:0 | total time: 5.28m | eta: 1948.7m
step 000037/010000 (0.38%) | loss: 7.444440 | gnorm: 5.97 | lrm: 0.19 | dt: 11694.35ms | tok/sec: 2,802 | bf16_mfu: 20.85 | epoch: 1 pq:0 rg:0 | total time: 5.48m | eta: 1948.2m
step 000038/010000 (0.39%) | loss: 7.396406 | gnorm: 3.57 | lrm: 0.20 | dt: 11722.92ms | tok/sec: 2,795 | bf16_mfu: 20.80 | epoch: 1 pq:0 rg:0 | total time: 5.67m | eta: 1948.0m
step 000039/010000 (0.40%) | loss: 7.352922 | gnorm: 3.45 | lrm: 0.20 | dt: 11715.23ms | tok/sec: 2,797 | bf16_mfu: 20.81 | epoch: 1 pq:0 rg:0 | total time: 5.87m | eta: 1947.7m
step 000040/010000 (0.41%) | loss: 7.317659 | gnorm: 4.46 | lrm: 0.20 | dt: 11732.32ms | tok/sec: 2,792 | bf16_mfu: 20.78 | epoch: 1 pq:0 rg:0 | total time: 6.06m | eta: 1947.5m
step 000041/010000 (0.42%) | loss: 7.275709 | gnorm: 3.35 | lrm: 0.21 | dt: 11749.68ms | tok/sec: 2,788 | bf16_mfu: 20.75 | epoch: 1 pq:0 rg:0 | total time: 6.26m | eta: 1947.4m
step 000042/010000 (0.43%) | loss: 7.245728 | gnorm: 2.77 | lrm: 0.21 | dt: 11696.05ms | tok/sec: 2,801 | bf16_mfu: 20.85 | epoch: 1 pq:0 rg:0 | total time: 6.45m | eta: 1947.0m
step 000043/010000 (0.44%) | loss: 7.213219 | gnorm: 2.74 | lrm: 0.22 | dt: 11696.64ms | tok/sec: 2,801 | bf16_mfu: 20.85 | epoch: 1 pq:0 rg:0 | total time: 6.65m | eta: 1946.6m
step 000044/010000 (0.45%) | loss: 7.191518 | gnorm: 2.31 | lrm: 0.23 | dt: 11747.40ms | tok/sec: 2,789 | bf16_mfu: 20.76 | epoch: 1 pq:0 rg:0 | total time: 6.84m | eta: 1946.5m
step 000045/010000 (0.46%) | loss: 7.155738 | gnorm: 1.83 | lrm: 0.23 | dt: 11764.92ms | tok/sec: 2,785 | bf16_mfu: 20.72 | epoch: 1 pq:0 rg:0 | total time: 7.04m | eta: 1946.5m
step 000046/010000 (0.47%) | loss: 7.129457 | gnorm: 3.67 | lrm: 0.23 | dt: 11761.54ms | tok/sec: 2,786 | bf16_mfu: 20.73 | epoch: 1 pq:0 rg:0 | total time: 7.24m | eta: 1946.4m
```
