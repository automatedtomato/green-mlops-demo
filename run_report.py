"""
Scale report script for article 05.

Reads a JSON result file from run_benchmark.py (or run_onnx_benchmark.py)
and generates a sustainability report at multiple production scales,
including SCI values and grid region comparison.

Usage:
    python run_benchmark.py --output-json results.json
    python run_report.py --input-json results.json
"""

import argparse
import json

from report import annual_co2_kg, JPN_GRID_INTENSITY, EU_NORTH_1_GRID_INTENSITY, calc_sci


SCALE_SCENARIOS = [
    ("Small      (1k/day)",    1_000),
    ("Medium    (10k/day)",   10_000),
    ("Large    (100k/day)",  100_000),
    ("XLarge     (1M/day)", 1_000_000),
]

GRID_REGIONS = [
    ("JPN (~0.430 kgCO2/kWh)", JPN_GRID_INTENSITY),
    ("eu-north-1 (~0.008)",    EU_NORTH_1_GRID_INTENSITY),
]


def print_scale_table(energy_wh_per_inference: float, label: str) -> None:
    print(f"\n{label}")
    header = f"{'Scenario':<24}  {'JPN grid':>12}  {'eu-north-1':>12}"
    print(header)
    print("-" * 54)

    for scenario_name, daily in SCALE_SCENARIOS:
        row = f"{scenario_name:<24}"
        for _, intensity in GRID_REGIONS:
            co2 = annual_co2_kg(energy_wh_per_inference, daily, intensity)
            row += f"  {co2:>10.3f} kg"
        print(row)


def print_sci_comparison(fp32_e_wh: float, int8_e_wh: float) -> None:
    """
    SCI per 1000 inferences expressed in gCO2e.

    Correct formula:
        energy for 1000 inferences (kWh) = fp32_e_wh * 1000 / 1000
                                          = fp32_e_wh  (Wh * count / Wh-per-kWh)
        SCI (kgCO2) = energy_kwh * intensity
        SCI (gCO2)  = energy_kwh * intensity * 1000
    """
    print("\nSCI per 1000 inferences (gCO2e, M=0)")
    print(f"  {'Region':<28}  {'FP32':>10}  {'INT8':>10}")
    print("-" * 56)
    for region_name, intensity in GRID_REGIONS:
        # energy for 1000 inferences in kWh
        e_kwh_1000 = fp32_e_wh * 1000 / 1000  # == fp32_e_wh numerically (Wh * 1000 / 1000)
        fp32_sci_g = e_kwh_1000 * intensity * 1000
        e_kwh_1000_int8 = int8_e_wh * 1000 / 1000
        int8_sci_g = e_kwh_1000_int8 * intensity * 1000
        print(f"  {region_name:<28}  {fp32_sci_g:>8.4f} g  {int8_sci_g:>8.4f} g")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-json", type=str, required=True)
    args = parser.parse_args()

    with open(args.input_json) as f:
        report = json.load(f)

    pi = report["per_inference"]
    fp32_e = pi["fp32_energy_wh"]
    int8_e = pi["int8_energy_wh"]

    print("=" * 54)
    print("Green MLOps Scale Report")
    print("=" * 54)
    print(f"FP32 energy per inference : {fp32_e:.6f} Wh")
    print(f"INT8 energy per inference : {int8_e:.6f} Wh")
    print(f"Energy reduction          : {pi['energy_reduction_pct']:.1f}%")
    print(f"Carbon reduction          : {pi['carbon_reduction_pct']:.1f}%")

    print_scale_table(fp32_e, "FP32 — annual CO2 by scale and region")
    print_scale_table(int8_e, "INT8 — annual CO2 by scale and region")
    print_sci_comparison(fp32_e, int8_e)

    print("\nNote: M (embodied hardware carbon) excluded from SCI.")
    print("      Grid intensity varies by time of day and season.")
    print("      eu-north-1 figure is approximate annual average.")


if __name__ == "__main__":
    main()
