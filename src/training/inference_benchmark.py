"""Optional inference timing (``--benchmark`` of scripts/training/evaluate.py).

The first volume is predicted once without timing (warm-up); every volume is
then timed with CUDA synchronisation. Data loading, metrics and writing the
masks are not included.
"""

import json
from time import perf_counter

import torch

from src.training.inference import predict_segmentation


def timed_prediction(
    timings, case_id, model, image, patch, classes, overlap, device, amp
):
    """Predict one volume; if ``timings`` is a dict, record its duration there."""
    device = torch.device(device)
    args = (model, image, patch, classes, overlap, device, amp)
    if timings is None:
        return predict_segmentation(*args)
    if not timings:
        predict_segmentation(*args)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = perf_counter()
    prediction = predict_segmentation(*args)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    timings[case_id] = perf_counter() - start
    return prediction


def save_timings(path, timings, patch, overlap, device, amp):
    """Write the timings with the hardware and inference settings (no-op without timings)."""
    if timings is None:
        return
    device = torch.device(device)
    metadata = dict(
        device_type=device.type,
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        cuda=torch.version.cuda,
        torch_version=str(torch.__version__),
        patch=patch,
        overlap=overlap,
        amp=amp and device.type == "cuda",
        seconds_by_case=timings,
    )
    with path.open("x", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2)
