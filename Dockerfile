# CPU-only image for reproducibility.
# For GPU power measurement via pynvml, use:
#   FROM pytorch/pytorch:2.1.0-cuda11.8-cudnn8-runtime
FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN mkdir -p emissions mlruns results

# Usage:
#   docker build -t green-mlops .
#
#   docker run --rm -v $(pwd)/results:/app/results green-mlops \
#       run_benchmark.py --output-json results/results.json
#
#   docker run --rm -v $(pwd)/results:/app/results green-mlops \
#       run_onnx_benchmark.py --output-json results/results_ort.json
#
#   docker run --rm -v $(pwd)/results:/app/results green-mlops \
#       run_report.py --input-json results/results.json
#
# For GPU (pynvml power measurement):
#   docker run --rm --gpus all -v $(pwd)/results:/app/results green-mlops \
#       run_benchmark.py --output-json results/results.json

ENTRYPOINT ["python"]
