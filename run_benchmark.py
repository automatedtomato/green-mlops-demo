"""
Benchmark script for articles 03 & 04.

Runs FP32 and INT8 ResNet18 inference with CodeCarbon measurement
and prints a comparison report. Optionally logs to MLflow.

Usage:
    python run_benchmark.py
    python run_benchmark.py --n-samples 512 --batch-size 64
    python run_benchmark.py --mlflow --experiment-name my-experiment
    python run_benchmark.py --output-json results.json
"""

import argparse
import json
import os

from evaluate import (
    load_fp32_model,
    make_dataloader,
    quantize_to_int8,
    evaluate_with_emissions,
)
from report import InferenceMetrics, build_report, print_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-samples", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--daily-inferences", type=int, default=10_000)
    parser.add_argument("--output-json", type=str, default=None)
    parser.add_argument("--mlflow", action="store_true",
                        help="Log metrics to MLflow")
    parser.add_argument("--experiment-name", type=str, default="green-mlops-demo",
                        help="MLflow experiment name (used with --mlflow)")
    return parser.parse_args()


def log_to_mlflow(experiment_name: str, report: dict) -> None:
    import mlflow

    mlflow.set_experiment(experiment_name)
    with mlflow.start_run():
        pi = report["per_inference"]
        sci = report["sci_per_1000_inferences"]
        ann = report["annual_scale"]

        mlflow.log_metrics({
            # Per-inference energy & carbon
            "fp32_energy_wh_per_inf":   pi["fp32_energy_wh"],
            "int8_energy_wh_per_inf":   pi["int8_energy_wh"],
            "fp32_carbon_g_per_inf":    pi["fp32_carbon_g"],
            "int8_carbon_g_per_inf":    pi["int8_carbon_g"],
            # Reduction rates
            "energy_reduction_pct":     pi["energy_reduction_pct"],
            "carbon_reduction_pct":     pi["carbon_reduction_pct"],
            "latency_reduction_pct":    pi["latency_reduction_pct"],
            # SCI
            "fp32_sci_kgco2e":          sci["fp32_sci_kgco2e"],
            "int8_sci_kgco2e":          sci["int8_sci_kgco2e"],
            # Annual scale
            "fp32_annual_co2_kg":       ann["fp32_co2_kg"],
            "int8_annual_co2_kg":       ann["int8_co2_kg"],
            "annual_savings_co2_kg":    ann["savings_co2_kg"],
        })
        print(f"Logged to MLflow experiment: {experiment_name}")


def main() -> None:
    args = parse_args()
    os.makedirs("./emissions", exist_ok=True)

    print(f"Preparing data: {args.n_samples} samples, batch_size={args.batch_size}")
    dataloader = make_dataloader(n_samples=args.n_samples, batch_size=args.batch_size)

    print("Loading FP32 ResNet18...")
    fp32_model = load_fp32_model()

    print("Quantizing to INT8 (PyTorch FX, fbgemm)...")
    calibration_loader = make_dataloader(n_samples=64, batch_size=32)
    int8_model = quantize_to_int8(fp32_model, calibration_loader)

    print("\nRunning FP32 evaluation...")
    fp32_raw = evaluate_with_emissions(fp32_model, dataloader, task_name="fp32")

    print("Running INT8 evaluation...")
    int8_raw = evaluate_with_emissions(int8_model, dataloader, task_name="int8")

    fp32_metrics = InferenceMetrics(**fp32_raw)
    int8_metrics = InferenceMetrics(**int8_raw)

    report = build_report(fp32_metrics, int8_metrics, daily_inferences=args.daily_inferences)
    print_report(report)

    if args.mlflow:
        log_to_mlflow(args.experiment_name, report)

    if args.output_json:
        with open(args.output_json, "w") as f:
            json.dump(report, f, indent=2)
        print(f"\nResults saved to {args.output_json}")


if __name__ == "__main__":
    main()
