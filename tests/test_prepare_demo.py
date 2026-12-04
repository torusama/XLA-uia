from pathlib import Path

from scripts import prepare_demo


def test_linear_checkpoint_download_uses_trained_notebook_version(tmp_path, monkeypatch):
    destination = tmp_path / "best_vit_linear.pt"
    calls = []
    monkeypatch.setattr(prepare_demo.shutil, "which", lambda name: "kaggle")

    def download(args, **kwargs):
        calls.append(args)
        (Path(args[args.index("-p") + 1]) / destination.name).write_bytes(b"checkpoint")

    monkeypatch.setattr(prepare_demo.subprocess, "run", download)
    monkeypatch.setattr(prepare_demo, "LINEAR_SHA256", "expected")
    prepare_demo.prepare_linear_checkpoint(destination, lambda path: "expected")

    assert calls[0][3] == "vtan2405/xla-btxrd-vit-linear-vs-baselines/1"
    assert destination.read_bytes() == b"checkpoint"
