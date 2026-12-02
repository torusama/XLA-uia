"""Offline checks for LinearViT architecture, checkpointing, and Kaggle notebook bundle."""
import importlib.util
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
from torch import nn

from xla.engine.vit_segmentation import run_epoch
from xla.models.vit_linear import LinearViT

ROOT = Path(__file__).resolve().parents[1]


def test_linear_vit_architecture_head_params_and_forward_shape():
    model = LinearViT(pretrained=False).eval()
    assert model.ARCHITECTURE == "LinearViT"
    assert isinstance(model.head, nn.Linear)
    assert model.head.in_features == 768 and model.head.out_features == 1

    head_params = [p for name, p in model.named_parameters() if not name.startswith("backbone.")]
    assert sum(p.numel() for p in head_params if p.requires_grad) == 769

    # Verify absence of CNN decoder, skip connections, or transposed convolutions.
    non_backbone_modules = [
        module
        for name, module in model.named_modules()
        if name and not name.startswith("backbone")
    ]
    assert non_backbone_modules == [model.head]
    assert not any(
        isinstance(m, (nn.ConvTranspose2d, nn.GroupNorm, nn.BatchNorm2d))
        for m in model.modules()
    )
    conv_modules = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
    assert conv_modules == [model.backbone.conv_proj]

    images = torch.randn(2, 3, 224, 224)
    logits = model(images)
    assert logits.shape == (2, 1, 224, 224)
    assert torch.isfinite(logits).all()


def test_linear_vit_training_step_and_strict_checkpoint_roundtrip(tmp_path):
    model = LinearViT(pretrained=False)
    images = torch.randn(1, 3, 224, 224)
    masks = torch.zeros(1, 1, 224, 224)
    masks[:, :, 64:128, 64:128] = 1.0

    head_params = [p for name, p in model.named_parameters() if not name.startswith("backbone.")]
    optimizer = torch.optim.AdamW(
        [{"params": model.backbone.parameters(), "lr": 2e-5},
         {"params": head_params, "lr": 2e-4}],
        weight_decay=0.01,
    )
    before_head = model.head.weight.detach().clone()
    metrics = run_epoch(model, [(images, masks)], torch.device("cpu"), optimizer, positive_weight=10)
    assert 0 <= metrics["dice"] <= 1 and 0 <= metrics["iou"] <= 1
    assert not torch.equal(before_head, model.head.weight)

    checkpoint_path = tmp_path / "best_vit_linear.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "epoch": 1,
            "validation": metrics,
            "archive_sha256": "dummy",
            "split_manifest": {"train": {"count": 1302}, "val": {"count": 562}, "test": {"count": 561}},
            "architecture": "LinearViT",
            "pretraining": "ViT_B_16_Weights.IMAGENET1K_V1",
        },
        checkpoint_path,
    )
    loaded = LinearViT(pretrained=False)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    loaded.load_state_dict(checkpoint["model"], strict=True)
    loaded.eval()
    model.eval()
    with torch.no_grad():
        torch.testing.assert_close(loaded(images), model(images))


def test_vit_linear_notebook_matches_builder_and_compiles():
    builder_path = ROOT / "scripts/build_vit_linear_notebook.py"
    spec = importlib.util.spec_from_file_location("build_vit_linear_notebook", builder_path)
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)

    notebook_path = ROOT / "notebooks/kaggle_btxrd_vit_linear/vit_linear.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    assert notebook == builder.build(), "Rebuild vit_linear.ipynb after editing sources"
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), f"vit-linear-cell-{index}", "exec")
    source_text = "\n".join("".join(c["source"]) for c in notebook["cells"])
    assert "class LinearViT" in source_text
    assert (ROOT / "src/xla/models/vit_linear.py").read_text(encoding="utf-8").strip() in source_text
    assert "best_vit_linear.pt" in source_text
    assert "vit_linear_test_metrics.json" in source_text
    assert "d0c6d06e7bec9f37e2dcbdd18231e028b16759231e8cb6c654016d51f58f5db6" in source_text
