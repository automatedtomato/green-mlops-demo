# green-mlops-demo

Reproducible benchmark code for the article series:
**"I was speeding up AI, but started worrying about the planet: Green AI and Green MLOps"**

Measures FP32 vs INT8 energy consumption and CO2 emissions using
[CodeCarbon](https://github.com/mlco2/codecarbon) and PyTorch FX quantization.

---

## Article Series (Qiita)

| # | Title | Link |
|---|---|---|
| 1 | MLモデルの環境負荷を計測する：CodeCarbon完全入門 | [Qiita](https://qiita.com/) *(coming soon)* |
| 2 | 2027年、あなたのMLシステムはCO2を開示できますか？ | [Qiita](https://qiita.com/) *(coming soon)* |
| 3 | 量子化は省エネ技術でもあった：PyTorch FX + CodeCarbonでFP32/INT8のCO2を実測する | [Qiita](https://qiita.com/) *(coming soon)* |
| 4 | FP32/INT8の差が年間XXX kgになる：SCI指標とMLflowで作るGreen MLOpsレポート | [Qiita](https://qiita.com/) *(coming soon)* |

---

## What This Does

- Loads ResNet18 (ImageNet pretrained) from torchvision
- Applies PyTorch FX static INT8 quantization (fbgemm, CPU)
- Alternatively exports to ONNX and applies ORT static INT8 quantization
- Measures per-inference energy (Wh) and CO2 (gCO2) with CodeCarbon
- Scales results to production volumes and computes SCI (Software Carbon Intensity)
- Optionally logs all metrics to MLflow

---

## Requirements

- Python 3.11+
- CPU: any x86-64 (fbgemm backend)
- GPU: optional (pynvml power measurement; `--gpus all` in Docker)

```
pip install -r requirements.txt
```

---

## Usage

### PyTorch FX benchmark

```bash
python run_benchmark.py
python run_benchmark.py --n-samples 512 --batch-size 64
python run_benchmark.py --mlflow --experiment-name my-experiment
python run_benchmark.py --output-json results/results.json
```

### ONNX Runtime benchmark

```bash
python run_onnx_benchmark.py
python run_onnx_benchmark.py --output-json results/results_ort.json
```

### Scale report

```bash
# First run a benchmark, then:
python run_report.py --input-json results/results.json
```

---

## Docker

Build:

```bash
docker build -t green-mlops .
```

Run (select script via argument):

```bash
# PyTorch FX benchmark
docker run --rm -v $(pwd)/results:/app/results green-mlops \
    run_benchmark.py --output-json results/results.json

# PyTorch FX benchmark with MLflow logging
# Mount mlruns to persist tracking data on the host
docker run --rm \
    -v $(pwd)/results:/app/results \
    -v $(pwd)/mlruns:/app/mlruns \
    green-mlops run_benchmark.py --output-json results/results.json --mlflow

# ONNX Runtime benchmark
docker run --rm -v $(pwd)/results:/app/results green-mlops \
    run_onnx_benchmark.py --output-json results/results_ort.json

# Scale report
docker run --rm -v $(pwd)/results:/app/results green-mlops \
    run_report.py --input-json results/results.json
```

GPU variant (pynvml power measurement):

```bash
docker run --rm --gpus all -v $(pwd)/results:/app/results green-mlops \
    run_benchmark.py --output-json results/results.json
```
**MLflow UI in Docker**

The Dockerfile uses `ENTRYPOINT ["python"]`, so `mlflow ui` must be passed via `--entrypoint` to avoid being interpreted as `python mlflow ui`:
```bash
docker run --rm \
    --entrypoint mlflow \
    -v $(pwd)/mlruns:/app/mlruns \
    -p 5000:5000 \
    green-mlops ui --host 0.0.0.0
    # Open http://localhost:5000
```

## Sample Output

```
======================================================
Per-inference comparison
======================================================
  Energy  FP32 : 0.000113 Wh
  Energy  INT8 : 0.000056 Wh  (50.7% reduction)
  Carbon  FP32 : 0.000049 gCO2
  Carbon  INT8 : 0.000024 gCO2  (50.7% reduction)
  Latency reduction : 55.7%

======================================================
SCI (per 1000 inferences, JPN grid, M=0)
======================================================
  FP32 : 0.04850000 kgCO2e ... [wait, see run_report for gCO2 values]

======================================================
Green MLOps Scale Report
======================================================
FP32 annual CO2 by scale and region:

Scenario                    JPN grid    eu-north-1
------------------------------------------------------
Small      (1k/day)         0.018 kg     0.000 kg
Medium    (10k/day)         0.178 kg     0.003 kg
Large    (100k/day)         1.780 kg     0.033 kg
XLarge     (1M/day)        17.796 kg     0.331 kg

SCI per 1000 inferences (gCO2e, M=0)
  Region                          FP32        INT8
--------------------------------------------------------
  JPN (~0.430 kgCO2/kWh)       0.0485 g    0.0239 g
  eu-north-1 (~0.008)           0.0009 g    0.0004 g
```

---

## Grid Intensity Constants

| Region | kgCO2/kWh | Source |
|---|---|---|
| Japan (JPN) | 0.430 | IEA / RITE 2023 annual average |
| eu-north-1 (Stockholm) | 0.008 | AWS region estimate (hydro + wind) |

Grid intensity varies by time of day and season.
M (embodied hardware carbon) is excluded from SCI — this underestimates true SCI.

---

## License
MIT
