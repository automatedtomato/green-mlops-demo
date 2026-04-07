"""
Scale calculations, SCI metric, and Green MLOps report generation.

Converts per-inference energy measurements into production-scale estimates
suitable for CSRD / EU AI Act reporting.

SCI (Software Carbon Intensity) specification:
    https://greensoftware.foundation/articles/software-carbon-intensity
"""

from dataclasses import dataclass


# Japan grid carbon intensity (kgCO2/kWh), 2023 average
# Source: IEA / RITE. Varies by season and time of day.
JPN_GRID_INTENSITY = 0.43

# eu-north-1 (Stockholm): predominantly hydro + wind
EU_NORTH_1_GRID_INTENSITY = 0.008


@dataclass
class InferenceMetrics:
    task_name: str
    carbon_g: float
    energy_wh: float
    avg_power_w: float
    duration_s: float
    n_samples: int

    @property
    def energy_wh_per_inference(self) -> float:
        return self.energy_wh / self.n_samples

    @property
    def carbon_g_per_inference(self) -> float:
        return self.carbon_g / self.n_samples


def annual_co2_kg(
    energy_wh_per_inference: float,
    daily_inferences: int,
    grid_intensity_kg_per_kwh: float = JPN_GRID_INTENSITY,
    days: int = 365,
) -> float:
    """Estimate annual CO2 emissions in kg for a given inference workload."""
    total_energy_kwh = energy_wh_per_inference * daily_inferences * days / 1000
    return total_energy_kwh * grid_intensity_kg_per_kwh


def calc_sci(
    energy_kwh_per_r: float,
    grid_intensity_kg_per_kwh: float = JPN_GRID_INTENSITY,
    embodied_carbon_kg: float = 0.0,
    functional_unit: int = 1000,
) -> float:
    """
    Software Carbon Intensity (SCI) per functional unit.

    SCI = (E * I + M) / R

        E : Energy consumed per functional unit (kWh)
        I : Grid carbon intensity (kgCO2/kWh)
        M : Embodied carbon of hardware allocated to this workload (kgCO2)
            Set to 0 if unknown — note this underestimates true SCI.
        R : Functional unit (number of inferences)

    Returns kgCO2e per R inferences.
    """
    return (energy_kwh_per_r * grid_intensity_kg_per_kwh + embodied_carbon_kg) / functional_unit


def build_report(
    fp32: InferenceMetrics,
    int8: InferenceMetrics,
    daily_inferences: int = 10_000,
) -> dict:
    """
    Compare FP32 and INT8 models across energy, carbon, latency, and SCI.
    Produces output suitable for sustainability reports.
    """
    energy_reduction_pct = (1 - int8.energy_wh_per_inference / fp32.energy_wh_per_inference) * 100
    carbon_reduction_pct = (1 - int8.carbon_g_per_inference / fp32.carbon_g_per_inference) * 100
    latency_reduction_pct = (1 - (int8.duration_s / int8.n_samples) / (fp32.duration_s / fp32.n_samples)) * 100

    fp32_annual = annual_co2_kg(fp32.energy_wh_per_inference, daily_inferences)
    int8_annual = annual_co2_kg(int8.energy_wh_per_inference, daily_inferences)

    # SCI per 1000 inferences (M=0, embodied carbon excluded)
    fp32_sci = calc_sci(fp32.energy_wh_per_inference / 1000 * 1000, functional_unit=1000)
    int8_sci = calc_sci(int8.energy_wh_per_inference / 1000 * 1000, functional_unit=1000)

    return {
        "per_inference": {
            "fp32_energy_wh":        fp32.energy_wh_per_inference,
            "int8_energy_wh":        int8.energy_wh_per_inference,
            "fp32_carbon_g":         fp32.carbon_g_per_inference,
            "int8_carbon_g":         int8.carbon_g_per_inference,
            "energy_reduction_pct":  energy_reduction_pct,
            "carbon_reduction_pct":  carbon_reduction_pct,
            "latency_reduction_pct": latency_reduction_pct,
        },
        "sci_per_1000_inferences": {
            "fp32_sci_kgco2e": fp32_sci,
            "int8_sci_kgco2e": int8_sci,
            "note": "M (embodied carbon) excluded. SCI is underestimated.",
        },
        "annual_scale": {
            "daily_inferences": daily_inferences,
            "fp32_co2_kg":      fp32_annual,
            "int8_co2_kg":      int8_annual,
            "savings_co2_kg":   fp32_annual - int8_annual,
        },
    }


def print_report(report: dict) -> None:
    pi = report["per_inference"]
    sci = report["sci_per_1000_inferences"]
    ann = report["annual_scale"]

    print("=" * 54)
    print("Per-inference comparison")
    print("=" * 54)
    print(f"  Energy  FP32 : {pi['fp32_energy_wh']:.6f} Wh")
    print(f"  Energy  INT8 : {pi['int8_energy_wh']:.6f} Wh  ({pi['energy_reduction_pct']:.1f}% reduction)")
    print(f"  Carbon  FP32 : {pi['fp32_carbon_g']:.6f} gCO2")
    print(f"  Carbon  INT8 : {pi['int8_carbon_g']:.6f} gCO2  ({pi['carbon_reduction_pct']:.1f}% reduction)")
    print(f"  Latency reduction : {pi['latency_reduction_pct']:.1f}%")
    print()
    print("=" * 54)
    print("SCI (per 1000 inferences, JPN grid, M=0)")
    print("=" * 54)
    print(f"  FP32 : {sci['fp32_sci_kgco2e']:.8f} kgCO2e")
    print(f"  INT8 : {sci['int8_sci_kgco2e']:.8f} kgCO2e")
    print(f"  Note : {sci['note']}")
    print()
    print("=" * 54)
    print(f"Annual scale ({ann['daily_inferences']:,} inferences/day, JPN grid)")
    print("=" * 54)
    print(f"  FP32    : {ann['fp32_co2_kg']:.3f} kgCO2e / year")
    print(f"  INT8    : {ann['int8_co2_kg']:.3f} kgCO2e / year")
    print(f"  Savings : {ann['savings_co2_kg']:.3f} kgCO2e / year")
