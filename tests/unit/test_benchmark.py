"""stages/benchmark/common.py: one benchmark for every model."""

import json

import pytest
import torch

from visin_fusion.engine.stages.benchmark import common
from visin_fusion.sample import SAMPLE_DIR

SAMPLE = SAMPLE_DIR


def write_config(tmp_path, preset="deeplabv3plus", **extra):
    config = {
        "extends": preset,
        "CLI": {"mode": "rgb"},
        "Dataset": {"dataset_root": str(SAMPLE)},
        "Log": {"logdir": str(tmp_path / "logs")},
        **extra,
    }
    path = tmp_path / f"{preset}.json"
    path.write_text(json.dumps(config))
    return path


def test_benchmark_config_measures_the_model(tmp_path):
    result = common.benchmark_config(str(write_config(tmp_path)), torch.device("cpu"), num_runs=2, warmup_runs=1)
    assert result["backbone"] == "deeplabv3plus" and result["modality"] == "rgb"
    assert result["total_parameters_m"] > 1
    assert result["num_runs"] == 2 and result["mean_time_ms"] > 0 and result["fps"] > 0
    assert "ram_memory_mean_mb" in result and "gpu_memory_peak_mb" not in result  # CPU run


def test_profiling_leaves_the_model_in_eval_mode():
    # timing a model in training mode would be wrong (and fails for BatchNorm with batch size 1)
    model = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3), torch.nn.BatchNorm2d(4))
    segmenter = torch.nn.Module()
    segmenter.forward = lambda rgb, lidar: model(rgb)
    segmenter.add_module("model", model)
    segmenter.eval()
    common.count_flops(segmenter, torch.randn(1, 3, 8, 8), torch.randn(1, 3, 8, 8))
    assert not model.training


class Queries(torch.nn.Module):
    """A linear layer on an expanded parameter, as Mask2Former's decoder starts."""

    def __init__(self):
        super().__init__()
        self.queries = torch.nn.Embedding(5, 8)
        self.head = torch.nn.Linear(8, 3, bias=False)

    def forward(self, rgb, lidar):
        return self.head(self.queries.weight.unsqueeze(0).expand(rgb.shape[0], -1, -1))


def test_flops_are_multiply_adds():
    info = common.count_flops(Queries(), torch.randn(2, 3, 4, 4), torch.randn(2, 3, 4, 4))
    assert info["flops_available"] and info["flops_method"].startswith("torch")
    assert info["total_flops"] == 2 * 5 * 8 * 3  # batch x queries x in x out, one per multiply-add


def test_counting_leaves_the_parameters_as_they_were():
    model = Queries()
    model.head.requires_grad_(False)
    common.count_flops(model, torch.randn(1, 3, 4, 4), torch.randn(1, 3, 4, 4))
    assert model.queries.weight.requires_grad and not model.head.weight.requires_grad


def test_a_model_the_counter_cannot_follow_is_still_measured():
    def forward(rgb, lidar):
        raise RuntimeError("unsupported")

    model = torch.nn.Module()
    model.forward = forward
    assert common.count_flops(model, torch.randn(1), torch.randn(1))["flops_available"] is False


def test_system_info_describes_each_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i: "Test GPU")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: type("P", (), {"total_memory": 2**30})())
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda i: (2**29, 2**30))

    def no_nvml(i):
        raise ModuleNotFoundError("pynvml")

    monkeypatch.setattr(torch.cuda, "temperature", no_nvml)
    (gpu,) = common.system_info()["gpu_info"]
    assert gpu == {"name": "Test GPU", "memory_total_mb": 1024, "memory_free_mb": 512, "temperature": None}


def test_results_are_saved_and_linked_to_the_newest_epoch(tmp_path, monkeypatch):
    monkeypatch.setenv("VISIN_MODE", "disabled")
    config = write_config(tmp_path)
    epochs = tmp_path / "logs" / "epochs"
    epochs.mkdir(parents=True)
    (epochs / "epoch_3_abc.json").write_text(json.dumps({"epoch": 3, "epoch_uuid": "abc", "training_uuid": "run-1"}))
    common.main(["-c", str(config), "--single", "--device", "cpu", "--num-runs", "2", "--warmup-runs", "1"])
    saved = json.loads(next((tmp_path / "logs" / "benchmark").glob("*.json")).read_text())
    assert (saved["epoch"], saved["epoch_uuid"], saved["training_uuid"]) == (3, "abc", "run-1")
    assert len(saved["results"]) == 1


def test_a_failing_config_fails_the_run(tmp_path, monkeypatch):
    monkeypatch.setenv("VISIN_MODE", "disabled")
    good = write_config(tmp_path)
    bad = tmp_path / "bad.json"
    bad.write_text(
        json.dumps(
            {
                "extends": "deeplabv3plus",
                "Dataset": {"dataset_root": str(SAMPLE)},
                "Log": {"logdir": str(tmp_path / "logs")},
                "General": {"epcohs": 1},
            }
        )
    )
    with pytest.raises(SystemExit, match="failed for 1 of 2"):
        common.main(["-c", str(good), str(bad), "--single", "--device", "cpu", "--num-runs", "1", "--warmup-runs", "0"])
    assert list((tmp_path / "logs" / "benchmark").glob("*.json"))  # the good one was still saved
