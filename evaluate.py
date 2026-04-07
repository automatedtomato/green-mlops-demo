"""
Core evaluation module: FX quantization pipeline + CodeCarbon integration.

Note on hardware:
    PyTorch's built-in static quantization (fbgemm/qnnpack) runs on CPU.
    GPU-based INT8 requires TensorRT or torch-tensorrt.
    Energy measurement here covers CPU + any GPU idle draw via pynvml.
    For GPU-centric INT8 benchmarks, use TensorRT instead.

Note on data:
    Uses synthetic random tensors (ImageNet-sized: 3x224x224).
    Accuracy numbers are meaningless, but energy measurements are valid.
"""

import torch
import torchvision.models as models
from torch.ao.quantization import quantize_fx, QConfigMapping
from torch.ao.quantization import get_default_qconfig
from codecarbon import OfflineEmissionsTracker


def load_fp32_model() -> torch.nn.Module:
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.eval()
    return model


def make_dataloader(n_samples: int = 256, batch_size: int = 32) -> torch.utils.data.DataLoader:
    """Synthetic ImageNet-sized dataloader. No real data required."""
    data = torch.randn(n_samples, 3, 224, 224)
    labels = torch.randint(0, 1000, (n_samples,))
    dataset = torch.utils.data.TensorDataset(data, labels)
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False)


def _calibrate(model: torch.nn.Module, dataloader: torch.utils.data.DataLoader) -> None:
    model.eval()
    with torch.no_grad():
        for images, _ in dataloader:
            model(images)


def quantize_to_int8(fp32_model: torch.nn.Module, calibration_loader: torch.utils.data.DataLoader) -> torch.nn.Module:
    """
    Post-training static quantization via PyTorch FX.

    Steps:
        1. prepare_fx  - inserts activation observers into the graph
        2. calibrate   - runs forward passes to collect min/max stats
        3. convert_fx  - replaces float ops with quantized equivalents
    """
    qconfig_mapping = QConfigMapping().set_global(
        get_default_qconfig("fbgemm")  # x86 CPU; use "qnnpack" for ARM
    )
    example_inputs = (torch.randn(1, 3, 224, 224),)

    prepared = quantize_fx.prepare_fx(fp32_model, qconfig_mapping, example_inputs)
    _calibrate(prepared, calibration_loader)
    int8_model = quantize_fx.convert_fx(prepared)
    int8_model.eval()
    return int8_model


def evaluate_with_emissions(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    task_name: str,
    n_warmup_batches: int = 4,
    country_iso_code: str = "JPN",
    output_dir: str = "./emissions",
) -> dict:
    """
    Run inference and measure energy/carbon with CodeCarbon.

    Returns:
        carbon_g     : CO2 emissions in grams
        energy_wh    : Energy consumed in Wh
        avg_power_w  : Average power draw in W
        duration_s   : Total measurement duration in seconds
        n_samples    : Number of samples processed
    """
    tracker = OfflineEmissionsTracker(
        country_iso_code=country_iso_code,
        output_dir=output_dir,
        project_name="green-mlops-demo",
        log_level="error",  # suppress noisy logs during benchmark
    )

    model.eval()
    all_batches = list(dataloader)
    n_samples = sum(b[0].shape[0] for b in all_batches)

    # Warmup: not measured
    with torch.no_grad():
        for images, _ in all_batches[:n_warmup_batches]:
            _ = model(images)

    # Measurement
    tracker.start_task(task_name)
    with torch.no_grad():
        for images, _ in all_batches:
            _ = model(images)
    result = tracker.stop_task()

    return {
        "task_name":   task_name,
        "carbon_g":    result.emissions * 1000,
        "energy_wh":   result.energy_consumed * 1000,
        "avg_power_w": result.energy_consumed * 3_600_000 / result.duration,
        "duration_s":  result.duration,
        "n_samples":   n_samples,
    }
