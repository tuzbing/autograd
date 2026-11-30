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
[ARENA-TRAIN-ALLOC] bytes=578814208 buffer_id=133210356842496
[OPTIMIZER-STATE-TOTAL] state_mode=mini total_bytes=140324800 m_bytes=135413760 v_bytes=681664 meta_bytes=4229376 param_bytes=541212672 bytes_per_param=0.259278
Step 00000 | Validation bpb: 3.627409
step 000000/010000 (0.01%) | loss: 10.409557 | gnorm: 2.14 | lrm: 0.01 | dt: 10702.93ms | tok/sec: 3,061 | bf16_mfu: 22.78 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000001/010000 (0.02%) | loss: 10.400826 | gnorm: 2.25 | lrm: 0.01 | dt: 10789.74ms | tok/sec: 3,036 | bf16_mfu: 22.60 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000002/010000 (0.03%) | loss: 10.385291 | gnorm: 2.38 | lrm: 0.01 | dt: 10806.61ms | tok/sec: 3,032 | bf16_mfu: 22.56 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000003/010000 (0.04%) | loss: 10.363379 | gnorm: 2.40 | lrm: 0.02 | dt: 10854.50ms | tok/sec: 3,018 | bf16_mfu: 22.46 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000004/010000 (0.05%) | loss: 10.335743 | gnorm: 2.57 | lrm: 0.03 | dt: 10904.75ms | tok/sec: 3,004 | bf16_mfu: 22.36 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000005/010000 (0.06%) | loss: 10.300508 | gnorm: 2.79 | lrm: 0.03 | dt: 10969.60ms | tok/sec: 2,987 | bf16_mfu: 22.23 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000006/010000 (0.07%) | loss: 10.253898 | gnorm: 3.26 | lrm: 0.04 | dt: 11013.30ms | tok/sec: 2,975 | bf16_mfu: 22.14 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000007/010000 (0.08%) | loss: 10.200096 | gnorm: 3.40 | lrm: 0.04 | dt: 11065.81ms | tok/sec: 2,961 | bf16_mfu: 22.03 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000008/010000 (0.09%) | loss: 10.134733 | gnorm: 3.76 | lrm: 0.04 | dt: 11100.35ms | tok/sec: 2,951 | bf16_mfu: 21.97 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000009/010000 (0.10%) | loss: 10.054007 | gnorm: 4.35 | lrm: 0.05 | dt: 11124.59ms | tok/sec: 2,945 | bf16_mfu: 21.92 | epoch: 1 pq:0 rg:0 | total time: 0.00m
step 000010/010000 (0.11%) | loss: 9.960071 | gnorm: 4.87 | lrm: 0.06 | dt: 11169.80ms | tok/sec: 2,933 | bf16_mfu: 21.83 | epoch: 1 pq:0 rg:0 | total time: 0.19m | eta: 1859.8m
step 000011/010000 (0.12%) | loss: 9.839648 | gnorm: 5.48 | lrm: 0.06 | dt: 11195.54ms | tok/sec: 2,926 | bf16_mfu: 21.78 | epoch: 1 pq:0 rg:0 | total time: 0.37m | eta: 1861.7m
step 000012/010000 (0.13%) | loss: 9.709447 | gnorm: 5.56 | lrm: 0.07 | dt: 11230.63ms | tok/sec: 2,917 | bf16_mfu: 21.71 | epoch: 1 pq:0 rg:0 | total time: 0.56m | eta: 1864.2m
step 000013/010000 (0.14%) | loss: 9.583362 | gnorm: 10.89 | lrm: 0.07 | dt: 11268.51ms | tok/sec: 2,907 | bf16_mfu: 21.64 | epoch: 1 pq:0 rg:0 | total time: 0.75m | eta: 1866.9m
step 000014/010000 (0.15%) | loss: 9.461369 | gnorm: 21.11 | lrm: 0.07 | dt: 11289.33ms | tok/sec: 2,902 | bf16_mfu: 21.60 | epoch: 1 pq:0 rg:0 | total time: 0.94m | eta: 1869.2m
step 000015/010000 (0.16%) | loss: 9.350560 | gnorm: 27.21 | lrm: 0.08 | dt: 11296.81ms | tok/sec: 2,900 | bf16_mfu: 21.58 | epoch: 1 pq:0 rg:0 | total time: 1.12m | eta: 1870.8m
step 000016/010000 (0.17%) | loss: 9.244801 | gnorm: 32.98 | lrm: 0.09 | dt: 11314.39ms | tok/sec: 2,896 | bf16_mfu: 21.55 | epoch: 1 pq:0 rg:0 | total time: 1.31m | eta: 1872.4m
step 000017/010000 (0.18%) | loss: 9.167046 | gnorm: 41.56 | lrm: 0.09 | dt: 11344.38ms | tok/sec: 2,888 | bf16_mfu: 21.49 | epoch: 1 pq:0 rg:0 | total time: 1.50m | eta: 1874.1m
step 000018/010000 (0.19%) | loss: 9.075730 | gnorm: 41.94 | lrm: 0.10 | dt: 11380.24ms | tok/sec: 2,879 | bf16_mfu: 21.43 | epoch: 1 pq:0 rg:0 | total time: 1.69m | eta: 1876.1m
step 000019/010000 (0.20%) | loss: 8.965273 | gnorm: 33.05 | lrm: 0.10 | dt: 11405.04ms | tok/sec: 2,873 | bf16_mfu: 21.38 | epoch: 1 pq:0 rg:0 | total time: 1.88m | eta: 1878.0m
step 000020/010000 (0.21%) | loss: 8.860403 | gnorm: 26.94 | lrm: 0.10 | dt: 11398.80ms | tok/sec: 2,874 | bf16_mfu: 21.39 | epoch: 1 pq:0 rg:0 | total time: 2.07m | eta: 1879.5m
step 000021/010000 (0.22%) | loss: 8.743845 | gnorm: 26.35 | lrm: 0.11 | dt: 11430.32ms | tok/sec: 2,866 | bf16_mfu: 21.33 | epoch: 1 pq:0 rg:0 | total time: 2.26m | eta: 1881.1m
step 000022/010000 (0.23%) | loss: 8.640015 | gnorm: 23.88 | lrm: 0.12 | dt: 11414.86ms | tok/sec: 2,870 | bf16_mfu: 21.36 | epoch: 1 pq:0 rg:0 | total time: 2.45m | eta: 1882.2m
step 000023/010000 (0.24%) | loss: 8.520200 | gnorm: 18.59 | lrm: 0.12 | dt: 11441.51ms | tok/sec: 2,863 | bf16_mfu: 21.31 | epoch: 1 pq:0 rg:0 | total time: 2.64m | eta: 1883.5m
step 000024/010000 (0.25%) | loss: 8.416860 | gnorm: 14.49 | lrm: 0.12 | dt: 11425.74ms | tok/sec: 2,867 | bf16_mfu: 21.34 | epoch: 1 pq:0 rg:0 | total time: 2.83m | eta: 1884.4m
step 000025/010000 (0.26%) | loss: 8.306338 | gnorm: 11.13 | lrm: 0.13 | dt: 11441.68ms | tok/sec: 2,863 | bf16_mfu: 21.31 | epoch: 1 pq:0 rg:0 | total time: 3.02m | eta: 1885.4m
step 000026/010000 (0.27%) | loss: 8.192292 | gnorm: 10.25 | lrm: 0.14 | dt: 11451.52ms | tok/sec: 2,861 | bf16_mfu: 21.29 | epoch: 1 pq:0 rg:0 | total time: 3.21m | eta: 1886.3m
step 000027/010000 (0.28%) | loss: 8.095826 | gnorm: 8.21 | lrm: 0.14 | dt: 11434.99ms | tok/sec: 2,865 | bf16_mfu: 21.32 | epoch: 1 pq:0 rg:0 | total time: 3.41m | eta: 1886.9m
step 000028/010000 (0.29%) | loss: 7.995794 | gnorm: 7.83 | lrm: 0.14 | dt: 11428.18ms | tok/sec: 2,867 | bf16_mfu: 21.34 | epoch: 1 pq:0 rg:0 | total time: 3.60m | eta: 1887.4m
step 000029/010000 (0.30%) | loss: 7.909000 | gnorm: 8.85 | lrm: 0.15 | dt: 11447.08ms | tok/sec: 2,862 | bf16_mfu: 21.30 | epoch: 1 pq:0 rg:0 | total time: 3.79m | eta: 1887.9m
step 000030/010000 (0.31%) | loss: 7.819847 | gnorm: 7.29 | lrm: 0.15 | dt: 11492.80ms | tok/sec: 2,851 | bf16_mfu: 21.22 | epoch: 1 pq:0 rg:0 | total time: 3.98m | eta: 1888.8m
step 000031/010000 (0.32%) | loss: 7.754737 | gnorm: 9.34 | lrm: 0.16 | dt: 11461.74ms | tok/sec: 2,858 | bf16_mfu: 21.27 | epoch: 1 pq:0 rg:0 | total time: 4.17m | eta: 1889.3m
step 000032/010000 (0.33%) | loss: 7.685804 | gnorm: 10.19 | lrm: 0.17 | dt: 11488.42ms | tok/sec: 2,852 | bf16_mfu: 21.22 | epoch: 1 pq:0 rg:0 | total time: 4.36m | eta: 1890.0m
step 000033/010000 (0.34%) | loss: 7.639428 | gnorm: 7.95 | lrm: 0.17 | dt: 11449.15ms | tok/sec: 2,862 | bf16_mfu: 21.30 | epoch: 1 pq:0 rg:0 | total time: 4.55m | eta: 1890.3m
step 000034/010000 (0.35%) | loss: 7.570186 | gnorm: 5.80 | lrm: 0.17 | dt: 11435.80ms | tok/sec: 2,865 | bf16_mfu: 21.32 | epoch: 1 pq:0 rg:0 | total time: 4.74m | eta: 1890.5m
step 000035/010000 (0.36%) | loss: 7.534192 | gnorm: 4.62 | lrm: 0.18 | dt: 11430.02ms | tok/sec: 2,866 | bf16_mfu: 21.33 | epoch: 1 pq:0 rg:0 | total time: 4.93m | eta: 1890.6m
step 000036/010000 (0.37%) | loss: 7.484641 | gnorm: 5.35 | lrm: 0.18 | dt: 11455.06ms | tok/sec: 2,860 | bf16_mfu: 21.29 | epoch: 1 pq:0 rg:0 | total time: 5.12m | eta: 1890.8m
step 000037/010000 (0.38%) | loss: 7.444440 | gnorm: 5.97 | lrm: 0.19 | dt: 11440.81ms | tok/sec: 2,864 | bf16_mfu: 21.31 | epoch: 1 pq:0 rg:0 | total time: 5.31m | eta: 1891.0m
step 000038/010000 (0.39%) | loss: 7.396406 | gnorm: 3.57 | lrm: 0.20 | dt: 11451.64ms | tok/sec: 2,861 | bf16_mfu: 21.29 | epoch: 1 pq:0 rg:0 | total time: 5.51m | eta: 1891.1m
step 000039/010000 (0.40%) | loss: 7.352922 | gnorm: 3.45 | lrm: 0.20 | dt: 11435.49ms | tok/sec: 2,865 | bf16_mfu: 21.32 | epoch: 1 pq:0 rg:0 | total time: 5.70m | eta: 1891.2m
step 000040/010000 (0.41%) | loss: 7.317658 | gnorm: 4.46 | lrm: 0.20 | dt: 11453.82ms | tok/sec: 2,860 | bf16_mfu: 21.29 | epoch: 1 pq:0 rg:0 | total time: 5.89m | eta: 1891.4m
step 000041/010000 (0.42%) | loss: 7.275709 | gnorm: 3.35 | lrm: 0.21 | dt: 11437.27ms | tok/sec: 2,865 | bf16_mfu: 21.32 | epoch: 1 pq:0 rg:0 | total time: 6.08m | eta: 1891.4m
step 000042/010000 (0.43%) | loss: 7.245728 | gnorm: 2.77 | lrm: 0.21 | dt: 11445.08ms | tok/sec: 2,863 | bf16_mfu: 21.30 | epoch: 1 pq:0 rg:0 | total time: 6.27m | eta: 1891.4m
step 000043/010000 (0.44%) | loss: 7.213220 | gnorm: 2.74 | lrm: 0.22 | dt: 11454.12ms | tok/sec: 2,860 | bf16_mfu: 21.29 | epoch: 1 pq:0 rg:0 | total time: 6.46m | eta: 1891.5m
step 000044/010000 (0.45%) | loss: 7.191519 | gnorm: 2.31 | lrm: 0.23 | dt: 11451.58ms | tok/sec: 2,861 | bf16_mfu: 21.29 | epoch: 1 pq:0 rg:0 | total time: 6.65m | eta: 1891.6m
step 000045/010000 (0.46%) | loss: 7.155738 | gnorm: 1.83 | lrm: 0.23 | dt: 11479.90ms | tok/sec: 2,854 | bf16_mfu: 21.24 | epoch: 1 pq:0 rg:0 | total time: 6.84m | eta: 1891.8m
step 000046/010000 (0.47%) | loss: 7.129457 | gnorm: 3.67 | lrm: 0.23 | dt: 11450.58ms | tok/sec: 2,861 | bf16_mfu: 21.29 | epoch: 1 pq:0 rg:0 | total time: 7.03m | eta: 1891.8m
step 000047/010000 (0.48%) | loss: 7.114980 | gnorm: 2.39 | lrm: 0.24 | dt: 11442.05ms | tok/sec: 2,863 | bf16_mfu: 21.31 | epoch: 1 pq:0 rg:0 | total time: 7.22m | eta: 1891.8m
step 000048/010000 (0.49%) | loss: 7.086145 | gnorm: 3.76 | lrm: 0.24 | dt: 11460.47ms | tok/sec: 2,859 | bf16_mfu: 21.28 | epoch: 1 pq:0 rg:0 | total time: 7.41m | eta: 1891.8m
step 000049/010000 (0.50%) | loss: 7.077922 | gnorm: 2.83 | lrm: 0.25 | dt: 11451.72ms | tok/sec: 2,861 | bf16_mfu: 21.29 | epoch: 1 pq:0 rg:0 | total time: 7.60m | eta: 1891.8m
step 000050/010000 (0.51%) | loss: 7.056220 | gnorm: 3.48 | lrm: 0.26 | dt: 11440.45ms | tok/sec: 2,864 | bf16_mfu: 21.31 | epoch: 1 pq:0 rg:0 | total time: 7.80m | eta: 1891.8m
step 000051/010000 (0.52%) | loss: 7.050574 | gnorm: 2.05 | lrm: 0.26 | dt: 11451.01ms | tok/sec: 2,861 | bf16_mfu: 21.29 | epoch: 1 pq:0 rg:0 | total time: 7.99m | eta: 1891.8m
step 000052/010000 (0.53%) | loss: 7.036735 | gnorm: 2.57 | lrm: 0.27 | dt: 11432.31ms | tok/sec: 2,866 | bf16_mfu: 21.33 | epoch: 1 pq:0 rg:0 | total time: 8.18m | eta: 1891.7m
step 000053/010000 (0.54%) | loss: 7.022186 | gnorm: 3.23 | lrm: 0.27 | dt: 11465.56ms | tok/sec: 2,857 | bf16_mfu: 21.27 | epoch: 1 pq:0 rg:0 | total time: 8.37m | eta: 1891.7m
step 000054/010000 (0.55%) | loss: 7.000915 | gnorm: 2.84 | lrm: 0.28 | dt: 11486.82ms | tok/sec: 2,852 | bf16_mfu: 21.23 | epoch: 1 pq:0 rg:0 | total time: 8.56m | eta: 1891.8m
step 000055/010000 (0.56%) | loss: 6.983035 | gnorm: 2.88 | lrm: 0.28 | dt: 11460.66ms | tok/sec: 2,859 | bf16_mfu: 21.27 | epoch: 1 pq:0 rg:0 | total time: 8.75m | eta: 1891.8m
step 000056/010000 (0.57%) | loss: 6.970402 | gnorm: 2.17 | lrm: 0.28 | dt: 11467.46ms | tok/sec: 2,857 | bf16_mfu: 21.26 | epoch: 1 pq:0 rg:0 | total time: 8.94m | eta: 1891.8m
step 000057/010000 (0.58%) | loss: 6.943810 | gnorm: 1.83 | lrm: 0.29 | dt: 11512.11ms | tok/sec: 2,846 | bf16_mfu: 21.18 | epoch: 1 pq:0 rg:0 | total time: 9.13m | eta: 1891.9m
step 000058/010000 (0.59%) | loss: 6.930954 | gnorm: 2.66 | lrm: 0.29 | dt: 11531.88ms | tok/sec: 2,841 | bf16_mfu: 21.14 | epoch: 1 pq:0 rg:0 | total time: 9.33m | eta: 1892.1m
step 000059/010000 (0.60%) | loss: 6.901641 | gnorm: 2.89 | lrm: 0.30 | dt: 11481.90ms | tok/sec: 2,853 | bf16_mfu: 21.24 | epoch: 1 pq:0 rg:0 | total time: 9.52m | eta: 1892.1m
step 000060/010000 (0.61%) | loss: 6.880824 | gnorm: 1.87 | lrm: 0.30 | dt: 11524.76ms | tok/sec: 2,843 | bf16_mfu: 21.16 | epoch: 1 pq:0 rg:0 | total time: 9.71m | eta: 1892.3m
step 000061/010000 (0.62%) | loss: 6.856868 | gnorm: 4.26 | lrm: 0.31 | dt: 11501.63ms | tok/sec: 2,848 | bf16_mfu: 21.20 | epoch: 1 pq:0 rg:0 | total time: 9.90m | eta: 1892.3m
step 000062/010000 (0.63%) | loss: 6.849557 | gnorm: 3.43 | lrm: 0.32 | dt: 11511.15ms | tok/sec: 2,846 | bf16_mfu: 21.18 | epoch: 1 pq:0 rg:0 | total time: 10.09m | eta: 1892.4m
step 000063/010000 (0.64%) | loss: 6.830775 | gnorm: 5.15 | lrm: 0.32 | dt: 11536.47ms | tok/sec: 2,840 | bf16_mfu: 21.13 | epoch: 1 pq:0 rg:0 | total time: 10.28m | eta: 1892.6m
step 000064/010000 (0.65%) | loss: 6.804502 | gnorm: 3.36 | lrm: 0.33 | dt: 11531.31ms | tok/sec: 2,841 | bf16_mfu: 21.14 | epoch: 1 pq:0 rg:0 | total time: 10.48m | eta: 1892.7m
step 000065/010000 (0.66%) | loss: 6.804696 | gnorm: 5.02 | lrm: 0.33 | dt: 11537.45ms | tok/sec: 2,840 | bf16_mfu: 21.13 | epoch: 1 pq:0 rg:0 | total time: 10.67m | eta: 1892.8m
step 000066/010000 (0.67%) | loss: 6.789250 | gnorm: 3.05 | lrm: 0.34 | dt: 11535.38ms | tok/sec: 2,840 | bf16_mfu: 21.14 | epoch: 1 pq:0 rg:0 | total time: 10.86m | eta: 1892.9m
step 000067/010000 (0.68%) | loss: 6.768759 | gnorm: 4.22 | lrm: 0.34 | dt: 11535.18ms | tok/sec: 2,840 | bf16_mfu: 21.14 | epoch: 1 pq:0 rg:0 | total time: 11.05m | eta: 1893.0m
step 000068/010000 (0.69%) | loss: 6.750522 | gnorm: 2.06 | lrm: 0.34 | dt: 11547.49ms | tok/sec: 2,837 | bf16_mfu: 21.11 | epoch: 1 pq:0 rg:0 | total time: 11.25m | eta: 1893.2m
step 000069/010000 (0.70%) | loss: 6.728110 | gnorm: 5.13 | lrm: 0.35 | dt: 11540.19ms | tok/sec: 2,839 | bf16_mfu: 21.13 | epoch: 1 pq:0 rg:0 | total time: 11.44m | eta: 1893.3m
step 000070/010000 (0.71%) | loss: 6.702197 | gnorm: 3.28 | lrm: 0.35 | dt: 11552.65ms | tok/sec: 2,836 | bf16_mfu: 21.11 | epoch: 1 pq:0 rg:0 | total time: 11.63m | eta: 1893.4m
step 000071/010000 (0.72%) | loss: 6.680800 | gnorm: 2.90 | lrm: 0.36 | dt: 11565.82ms | tok/sec: 2,833 | bf16_mfu: 21.08 | epoch: 1 pq:0 rg:0 | total time: 11.82m | eta: 1893.5m
step 000072/010000 (0.73%) | loss: 6.650282 | gnorm: 2.63 | lrm: 0.36 | dt: 11566.37ms | tok/sec: 2,833 | bf16_mfu: 21.08 | epoch: 1 pq:0 rg:0 | total time: 12.02m | eta: 1893.7m
step 000073/010000 (0.74%) | loss: 6.625402 | gnorm: 2.81 | lrm: 0.37 | dt: 11578.01ms | tok/sec: 2,830 | bf16_mfu: 21.06 | epoch: 1 pq:0 rg:0 | total time: 12.21m | eta: 1893.8m
step 000074/010000 (0.75%) | loss: 6.612056 | gnorm: 3.34 | lrm: 0.38 | dt: 11558.43ms | tok/sec: 2,834 | bf16_mfu: 21.09 | epoch: 1 pq:0 rg:0 | total time: 12.40m | eta: 1893.9m
step 000075/010000 (0.76%) | loss: 6.575572 | gnorm: 2.22 | lrm: 0.38 | dt: 11561.64ms | tok/sec: 2,834 | bf16_mfu: 21.09 | epoch: 1 pq:0 rg:0 | total time: 12.59m | eta: 1894.0m
step 000076/010000 (0.77%) | loss: 6.543385 | gnorm: 2.75 | lrm: 0.39 | dt: 11592.93ms | tok/sec: 2,826 | bf16_mfu: 21.03 | epoch: 1 pq:0 rg:0 | total time: 12.79m | eta: 1894.2m
step 000077/010000 (0.78%) | loss: 6.516924 | gnorm: 2.48 | lrm: 0.39 | dt: 11596.69ms | tok/sec: 2,825 | bf16_mfu: 21.03 | epoch: 1 pq:0 rg:0 | total time: 12.98m | eta: 1894.3m
step 000078/010000 (0.79%) | loss: 6.493118 | gnorm: 2.39 | lrm: 0.40 | dt: 11610.96ms | tok/sec: 2,822 | bf16_mfu: 21.00 | epoch: 1 pq:0 rg:0 | total time: 13.17m | eta: 1894.5m
step 000079/010000 (0.80%) | loss: 6.469985 | gnorm: 2.19 | lrm: 0.40 | dt: 11598.55ms | tok/sec: 2,825 | bf16_mfu: 21.02 | epoch: 1 pq:0 rg:0 | total time: 13.37m | eta: 1894.7m
step 000080/010000 (0.81%) | loss: 6.435029 | gnorm: 2.99 | lrm: 0.41 | dt: 11585.96ms | tok/sec: 2,828 | bf16_mfu: 21.04 | epoch: 1 pq:0 rg:0 | total time: 13.56m | eta: 1894.8m
step 000081/010000 (0.82%) | loss: 6.433899 | gnorm: 2.55 | lrm: 0.41 | dt: 11564.04ms | tok/sec: 2,833 | bf16_mfu: 21.08 | epoch: 1 pq:0 rg:0 | total time: 13.75m | eta: 1894.8m
step 000082/010000 (0.83%) | loss: 6.406188 | gnorm: 2.65 | lrm: 0.41 | dt: 11589.51ms | tok/sec: 2,827 | bf16_mfu: 21.04 | epoch: 1 pq:0 rg:0 | total time: 13.95m | eta: 1894.9m
step 000083/010000 (0.84%) | loss: 6.378082 | gnorm: 3.02 | lrm: 0.42 | dt: 11594.17ms | tok/sec: 2,826 | bf16_mfu: 21.03 | epoch: 1 pq:0 rg:0 | total time: 14.14m | eta: 1895.0m
step 000084/010000 (0.85%) | loss: 6.340737 | gnorm: 2.70 | lrm: 0.42 | dt: 11584.39ms | tok/sec: 2,828 | bf16_mfu: 21.05 | epoch: 1 pq:0 rg:0 | total time: 14.33m | eta: 1895.1m
step 000085/010000 (0.86%) | loss: 6.318388 | gnorm: 2.92 | lrm: 0.43 | dt: 11604.09ms | tok/sec: 2,823 | bf16_mfu: 21.01 | epoch: 1 pq:0 rg:0 | total time: 14.53m | eta: 1895.2m
step 000086/010000 (0.87%) | loss: 6.297000 | gnorm: 2.15 | lrm: 0.43 | dt: 11591.35ms | tok/sec: 2,826 | bf16_mfu: 21.03 | epoch: 1 pq:0 rg:0 | total time: 14.72m | eta: 1895.3m
step 000087/010000 (0.88%) | loss: 6.263345 | gnorm: 2.59 | lrm: 0.44 | dt: 11592.78ms | tok/sec: 2,826 | bf16_mfu: 21.03 | epoch: 1 pq:0 rg:0 | total time: 14.91m | eta: 1895.3m
step 000088/010000 (0.89%) | loss: 6.242129 | gnorm: 2.02 | lrm: 0.45 | dt: 11588.72ms | tok/sec: 2,827 | bf16_mfu: 21.04 | epoch: 1 pq:0 rg:0 | total time: 15.11m | eta: 1895.4m
step 000089/010000 (0.90%) | loss: 6.227177 | gnorm: 4.73 | lrm: 0.45 | dt: 11590.25ms | tok/sec: 2,827 | bf16_mfu: 21.04 | epoch: 1 pq:0 rg:0 | total time: 15.30m | eta: 1895.4m
step 000090/010000 (0.91%) | loss: 6.201356 | gnorm: 3.16 | lrm: 0.46 | dt: 11572.08ms | tok/sec: 2,831 | bf16_mfu: 21.07 | epoch: 1 pq:0 rg:0 | total time: 15.49m | eta: 1895.4m
step 000091/010000 (0.92%) | loss: 6.168615 | gnorm: 3.44 | lrm: 0.46 | dt: 11582.93ms | tok/sec: 2,828 | bf16_mfu: 21.05 | epoch: 1 pq:0 rg:0 | total time: 15.69m | eta: 1895.5m
step 000092/010000 (0.93%) | loss: 6.165131 | gnorm: 3.49 | lrm: 0.47 | dt: 11593.97ms | tok/sec: 2,826 | bf16_mfu: 21.03 | epoch: 1 pq:0 rg:0 | total time: 15.88m | eta: 1895.5m
step 000093/010000 (0.94%) | loss: 6.144639 | gnorm: 2.23 | lrm: 0.47 | dt: 11550.84ms | tok/sec: 2,836 | bf16_mfu: 21.11 | epoch: 1 pq:0 rg:0 | total time: 16.07m | eta: 1895.5m
step 000094/010000 (0.95%) | loss: 6.127012 | gnorm: 2.48 | lrm: 0.47 | dt: 11599.14ms | tok/sec: 2,825 | bf16_mfu: 21.02 | epoch: 1 pq:0 rg:0 | total time: 16.26m | eta: 1895.5m
step 000095/010000 (0.96%) | loss: 6.091294 | gnorm: 2.83 | lrm: 0.48 | dt: 11586.42ms | tok/sec: 2,828 | bf16_mfu: 21.04 | epoch: 1 pq:0 rg:0 | total time: 16.46m | eta: 1895.5m
step 000096/010000 (0.97%) | loss: 6.064595 | gnorm: 2.76 | lrm: 0.48 | dt: 11615.59ms | tok/sec: 2,821 | bf16_mfu: 20.99 | epoch: 1 pq:0 rg:0 | total time: 16.65m | eta: 1895.6m
step 000097/010000 (0.98%) | loss: 6.040850 | gnorm: 2.90 | lrm: 0.49 | dt: 11623.94ms | tok/sec: 2,819 | bf16_mfu: 20.98 | epoch: 1 pq:0 rg:0 | total time: 16.85m | eta: 1895.6m
step 000098/010000 (0.99%) | loss: 5.999212 | gnorm: 3.19 | lrm: 0.49 | dt: 11579.03ms | tok/sec: 2,829 | bf16_mfu: 21.06 | epoch: 1 pq:0 rg:0 | total time: 17.04m | eta: 1895.6m
step 000099/010000 (1.00%) | loss: 6.016259 | gnorm: 2.92 | lrm: 0.50 | dt: 11591.54ms | tok/sec: 2,826 | bf16_mfu: 21.03 | epoch: 1 pq:0 rg:0 | total time: 17.23m | eta: 1895.6m
step 000100/010000 (1.01%) | loss: 6.016173 | gnorm: 3.66 | lrm: 0.51 | dt: 11614.95ms | tok/sec: 2,821 | bf16_mfu: 20.99 | epoch: 1 pq:0 rg:0 | total time: 17.42m | eta: 1895.7m
```
