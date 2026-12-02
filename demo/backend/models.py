"""Optional model inference and per-image comparison measurements."""
import base64
import hashlib
import importlib
import importlib.util
import platform
import sys
import threading
import time
import types
from datetime import datetime, timezone
from pathlib import Path

from .dataset import EXPECTED_ARCHIVE_SHA256, ROOT, png_bytes
from .resources import ResourceMonitor

DEFAULT_VIT_CHECKPOINT = ROOT / "outputs/kaggle_checks/vit-detail/best_vit_detail.pt"
DEFAULT_VIT_DETAIL_CHECKPOINT = DEFAULT_VIT_CHECKPOINT
DEFAULT_VIT_LINEAR_CHECKPOINT = ROOT / "outputs/kaggle_checks/vit-linear/best_vit_linear.pt"
DEFAULT_EFFICIENTVIT_CHECKPOINT = ROOT / "outputs/kaggle_checks/efficientvit/best_evit_seg_btxrd.pth"
DETAIL_VIT_ARCHITECTURE = "DetailViT"
LINEAR_VIT_ARCHITECTURE = "LinearViT"
COMPARISON_MODELS = ("vit_detail", "vit_linear", "efficientvit")


class _StatusDict(dict):
    """Canonical model status mapping with legacy 'vit' lookup compatibility."""

    def __init__(self, canonical, legacy_vit=None):
        super().__init__(canonical)
        self._legacy_vit = legacy_vit

    def __getitem__(self, key):
        if key == "vit" and "vit" not in self:
            if self._legacy_vit is not None:
                return self._legacy_vit
            return super().__getitem__("vit_detail")
        return super().__getitem__(key)

    def get(self, key, default=None):
        if key == "vit" and "vit" not in self:
            return self._legacy_vit if self._legacy_vit is not None else super().get("vit_detail", default)
        return super().get(key, default)


def checkpoint_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_efficientvit_factory():
    """Import only segmentation components without modifying installed files."""
    if "efficientvit.seg_model_zoo" in sys.modules:
        return sys.modules["efficientvit.seg_model_zoo"].create_efficientvit_seg_model
    spec = importlib.util.find_spec("efficientvit")
    if spec is None or not spec.submodule_search_locations:
        raise ImportError("Install the EfficientViT segmentation dependency")
    root = Path(spec.submodule_search_locations[0])
    importlib.import_module("efficientvit.models")

    def namespace(name, directory):
        module = types.ModuleType(name)
        module.__path__ = [str(directory)]
        module.__package__ = name
        module.__spec__ = importlib.machinery.ModuleSpec(name, loader=None, is_package=True)
        sys.modules[name] = module
        return module

    nn_package = namespace("efficientvit.models.nn", root / "models" / "nn")
    if importlib.util.find_spec("triton") is None:
        triton_module = types.ModuleType("efficientvit.models.nn.triton_rms_norm")

        class UnsupportedTritonRMSNorm:
            @staticmethod
            def apply(*args, **kwargs):
                raise RuntimeError("Triton RMSNorm is unavailable; this adapter only supports B1")

        triton_module.TritonRMSNorm2dFunc = UnsupportedTritonRMSNorm
        sys.modules[triton_module.__name__] = triton_module
    for name in ("act", "norm", "ops"):
        module = importlib.import_module(f"efficientvit.models.nn.{name}")
        for exported in module.__all__:
            setattr(nn_package, exported, getattr(module, exported))
    model_package = namespace("efficientvit.models.efficientvit", root / "models" / "efficientvit")
    for name in ("backbone", "seg"):
        module = importlib.import_module(f"efficientvit.models.efficientvit.{name}")
        for exported in module.__all__:
            setattr(model_package, exported, getattr(module, exported))
    return importlib.import_module("efficientvit.seg_model_zoo").create_efficientvit_seg_model


def _build_vit_model(architecture, settings):
    if architecture == DETAIL_VIT_ARCHITECTURE:
        from xla.models.vit_detail import DetailViT

        return DetailViT(pretrained=False), DETAIL_VIT_ARCHITECTURE
    if architecture == LINEAR_VIT_ARCHITECTURE:
        from xla.models.vit_linear import LinearViT

        return LinearViT(pretrained=False), LINEAR_VIT_ARCHITECTURE
    if architecture == "segmenter_vit_mask_transformer":
        from xla.models.segmenter_vit import SegmenterViT

        mask_norm_eps = settings.get("mask_norm_eps", 1e-5)
        return SegmenterViT(pretrained=False, mask_norm_eps=mask_norm_eps), architecture
    if architecture == "segmenter_official_mask_transformer":
        from xla.models.segmenter_official import OfficialSegmenter

        return OfficialSegmenter(pretrained=False), architecture
    if architecture is None:
        from xla.models.vit_segmentation import ViTSegmentation

        return ViTSegmentation(pretrained=False), "vit_conv_head"
    raise ValueError(f"Unsupported ViT architecture: {architecture}")


class ModelRegistry:
    """Load DetailViT, LinearViT, EfficientViT, and legacy ViT checkpoints."""

    def __init__(
        self,
        vit_checkpoint=None,
        efficientvit_checkpoint=None,
        vit_threshold=0.5,
        *,
        vit_detail_checkpoint=None,
        vit_linear_checkpoint=None,
        vit_linear_threshold=0.5,
    ):
        if not 0 < vit_threshold < 1:
            raise ValueError("vit_threshold must be between 0 and 1")
        if not 0 < vit_linear_threshold < 1:
            raise ValueError("vit_linear_threshold must be between 0 and 1")
        self.vit_threshold = vit_threshold
        self.vit_linear_threshold = vit_linear_threshold
        self.models = {}
        self.errors = {
            "vit_detail": "Chưa có checkpoint DetailViT.",
            "vit_linear": "Chưa có checkpoint LinearViT.",
            "efficientvit": "EfficientViT chưa được tích hợp.",
        }
        self._legacy_vit_target = None
        self._legacy_vit_status = None
        self.lock = threading.Lock()
        self.complexity_cache = {}
        self.model_metadata = {}
        self.device = None

        if vit_detail_checkpoint:
            self._load_vit(Path(vit_detail_checkpoint), expected_slot="vit_detail")
        elif vit_checkpoint:
            self._load_vit(Path(vit_checkpoint), expected_slot=None)

        if vit_linear_checkpoint:
            self._load_vit(Path(vit_linear_checkpoint), expected_slot="vit_linear")
        if efficientvit_checkpoint:
            self._load_efficientvit(Path(efficientvit_checkpoint))

    def _load_vit(self, checkpoint_path, expected_slot=None):
        slot_for_error = expected_slot or "vit_detail"
        try:
            import torch

            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            if checkpoint.get("archive_sha256") != EXPECTED_ARCHIVE_SHA256:
                raise ValueError("Checkpoint không thuộc phiên bản BTXRD này")
            settings = checkpoint.get("settings", {})
            architecture = checkpoint.get("architecture") or settings.get("architecture")
            if expected_slot == "vit_linear" and architecture != LINEAR_VIT_ARCHITECTURE:
                raise ValueError(
                    f"Checkpoint không phải kiến trúc {LINEAR_VIT_ARCHITECTURE}: {architecture}"
                )
            if expected_slot == "vit_detail" and architecture != DETAIL_VIT_ARCHITECTURE:
                raise ValueError(
                    f"Checkpoint không phải kiến trúc {DETAIL_VIT_ARCHITECTURE}: {architecture}"
                )
            model, resolved_arch = _build_vit_model(architecture, settings)
            model.load_state_dict(checkpoint["model"], strict=True)
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model = model.to(self.device).eval()

            if expected_slot is not None:
                target_key = expected_slot
            elif resolved_arch == DETAIL_VIT_ARCHITECTURE:
                target_key = "vit_detail"
            elif resolved_arch == LINEAR_VIT_ARCHITECTURE:
                target_key = "vit_linear"
            else:
                target_key = "vit"

            if expected_slot is None:
                self._legacy_vit_target = target_key
                self._legacy_vit_status = {"ready": True, "message": "Sẵn sàng"}

            head_params = sum(
                p.numel() for name, p in model.named_parameters() if not name.startswith("backbone.")
            )
            validation = checkpoint.get("validation")
            self.models[target_key] = model
            self.model_metadata[target_key] = {
                "checkpoint_sha256": checkpoint_digest(checkpoint_path),
                "checkpoint_name": checkpoint_path.name,
                "architecture": resolved_arch,
                "pretraining": checkpoint.get("pretraining"),
                "selected_epoch": checkpoint.get("epoch"),
                "validation_dice": validation.get("dice") if isinstance(validation, dict) else None,
                "params_m": sum(p.numel() for p in model.parameters()) / 1_000_000,
                "head_params": head_params,
                "threshold": self._threshold_for(target_key),
                "normalization": (
                    "ImageNet (0.485/0.456/0.406)"
                    if resolved_arch in (DETAIL_VIT_ARCHITECTURE, LINEAR_VIT_ARCHITECTURE)
                    else "[-1, 1] (0.5/0.5/0.5)"
                ),
            }
            self.errors.pop(target_key, None)
        except (OSError, ValueError, RuntimeError, KeyError, ImportError) as exc:
            message = f"Không thể nạp checkpoint ViT: {exc}"
            self.errors[slot_for_error] = message
            if expected_slot is None:
                self._legacy_vit_status = {"ready": False, "message": message}

    def _load_efficientvit(self, checkpoint_path):
        try:
            create_efficientvit_seg_model = _load_efficientvit_factory()
            import torch
            from torch import nn

            state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            if isinstance(state_dict, dict) and "model" in state_dict:
                state_dict = state_dict["model"]

            core = create_efficientvit_seg_model(name="efficientvit-seg-b1-ade20k", pretrained=False)
            for output_op in core.head.output_ops:
                last_layer = output_op.op_list[-1]
                in_channels = last_layer.conv.in_channels
                last_layer.conv = nn.Conv2d(in_channels, 1, kernel_size=1, bias=True)

            core.load_state_dict(state_dict, strict=True)

            class EVITSeg(torch.nn.Module):
                def __init__(self, core):
                    super().__init__()
                    self.core = core

                def forward(self, images):
                    logits = self.core(images)
                    return torch.nn.functional.interpolate(
                        logits, size=images.shape[-2:], mode="bilinear", align_corners=False
                    )

            model = EVITSeg(core)
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model = model.to(self.device).eval()
            self.models["efficientvit"] = model
            self.model_metadata["efficientvit"] = {
                "checkpoint_sha256": checkpoint_digest(checkpoint_path),
                "checkpoint_name": checkpoint_path.name,
                "architecture": "efficientvit_seg_b1",
                "pretraining": "timm efficientvit_b1.r224_in1k",
                "params_m": sum(p.numel() for p in model.parameters()) / 1_000_000,
                "threshold": 0.5,
                "normalization": "ImageNet (0.485/0.456/0.406)",
            }
            self.errors.pop("efficientvit", None)
        except (OSError, ValueError, RuntimeError, KeyError, ImportError) as exc:
            self.errors["efficientvit"] = f"Không thể nạp checkpoint EfficientViT: {exc}"

    def canonical_name(self, name):
        if name == "vit":
            if "vit" in self.models:
                return "vit"
            if self._legacy_vit_target and self._legacy_vit_target in self.models:
                return self._legacy_vit_target
            if "vit_detail" in self.models:
                return "vit_detail"
        return name

    def _threshold_for(self, name):
        if name in ("vit", "vit_detail"):
            return self.vit_threshold
        if name == "vit_linear":
            return self.vit_linear_threshold
        return 0.5

    def statuses(self):
        canonical = {
            name: {
                "ready": name in self.models,
                "message": self.errors.get(name, "Sẵn sàng"),
                "metadata": dict(self.model_metadata.get(name, {})),
            }
            for name in COMPARISON_MODELS
        }
        legacy = self._legacy_vit_status
        if legacy is None and "vit" in self.models:
            legacy = {
                "ready": True,
                "message": "Sẵn sàng",
                "metadata": dict(self.model_metadata.get("vit", {})),
            }
        elif legacy is not None and self._legacy_vit_target in canonical:
            legacy = canonical[self._legacy_vit_target]
        return _StatusDict(canonical, legacy_vit=legacy)

    def _profile_gflops(self, name, model, tensor):
        """Count supported forward operations once per model identity and input shape."""
        from torch.utils.flop_counter import FlopCounterMode

        key = (name, id(model), tuple(tensor.shape), str(tensor.dtype), str(tensor.device))
        if key not in self.complexity_cache:
            with FlopCounterMode(display=False) as counter:
                model(tensor)
            total = counter.get_total_flops()
            if total <= 0:
                raise RuntimeError("No supported floating-point operations were counted")
            self.complexity_cache[key] = total / 1_000_000_000
        return self.complexity_cache[key]

    def infer(self, name, image, ground_truth):
        resolved = self.canonical_name(name)
        if resolved not in self.models:
            error = self.errors.get(resolved) or self.errors.get(name) or "Model chưa sẵn sàng"
            return {"ready": False, "error": error}
        import numpy as np
        import torch
        from PIL import Image
        from torchvision.transforms import functional as TF

        model = self.models[resolved]
        metadata = self.model_metadata.get(resolved, {})
        architecture = metadata.get("architecture")
        if resolved == "efficientvit" or architecture in (
            DETAIL_VIT_ARCHITECTURE,
            LINEAR_VIT_ARCHITECTURE,
        ):
            tensor = TF.normalize(TF.to_tensor(image), (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        else:
            tensor = TF.normalize(TF.to_tensor(image), (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        tensor = tensor.unsqueeze(0).to(self.device)
        with self.lock, torch.inference_mode():
            try:
                gflops = self._profile_gflops(resolved, model, tensor)
                gflops_error = None
            except (ImportError, RuntimeError, NotImplementedError) as exc:
                gflops = None
                gflops_error = str(exc)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            gpu_baseline = None
            if self.device.type == "cuda":
                gpu_baseline = torch.cuda.memory_allocated(self.device)
                torch.cuda.reset_peak_memory_stats(self.device)
            started_at = datetime.now(timezone.utc).isoformat()
            with ResourceMonitor() as monitor:
                start = time.perf_counter()
                logits = model(tensor)
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                latency_ms = (time.perf_counter() - start) * 1000
            resources = monitor.metrics(latency_ms)
            gpu_peak = torch.cuda.max_memory_allocated(self.device) if gpu_baseline is not None else None
            resources.update(
                gpu_peak_mb=gpu_peak / 1024**2 if gpu_peak is not None else None,
                gpu_delta_mb=(gpu_peak - gpu_baseline) / 1024**2 if gpu_peak is not None else None,
            )
        probabilities = (
            logits[0].softmax(dim=0)[1] if logits.shape[1] == 2 else logits[0, 0].sigmoid()
        )
        threshold = self._threshold_for(resolved)
        prediction = probabilities.ge(threshold).cpu().numpy()
        truth = np.asarray(ground_truth) > 0
        tp = int((prediction & truth).sum())
        fp = int((prediction & ~truth).sum())
        fn = int((~prediction & truth).sum())
        tn = int((~prediction & ~truth).sum())
        total_pixels = tp + fp + fn + tn
        dice = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0
        iou = tp / (tp + fp + fn) if tp + fp + fn else 1.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else None
        recall = tp / (tp + fn) if (tp + fn) > 0 else None
        pixel_accuracy = (tp + tn) / total_pixels if total_pixels > 0 else None
        overlay = np.zeros((*prediction.shape, 4), dtype=np.uint8)
        overlay[prediction] = [255, 103, 78, 180]
        encoded = base64.b64encode(png_bytes(Image.fromarray(overlay, "RGBA"))).decode("ascii")
        measurement_config = {
            "checkpoint_sha256": metadata.get("checkpoint_sha256"),
            "architecture": architecture,
            "dataset_sha256": EXPECTED_ARCHIVE_SHA256,
            "threshold": threshold,
            "input_shape": list(tensor.shape),
            "device": str(self.device),
            "dtype": str(tensor.dtype),
            "hardware": (
                torch.cuda.get_device_name(self.device)
                if self.device.type == "cuda"
                else platform.processor()
            ),
            "torch_version": str(torch.__version__),
            "torch_threads": torch.get_num_threads(),
            "measurement_version": 2,
        }
        return {
            "ready": True,
            "model": resolved,
            "mask_url": f"data:image/png;base64,{encoded}",
            "inference_started_at": started_at,
            **resources,
            "dice": dice,
            "iou": iou,
            "precision": precision,
            "recall": recall,
            "pixel_accuracy": pixel_accuracy,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "latency_ms": latency_ms,
            "params_m": sum(p.numel() for p in model.parameters()) / 1_000_000,
            "gflops": gflops,
            "gflops_error": gflops_error,
            "gflops_method": "PyTorch forward FLOPs; multiply-add=2; supported operators only",
            "model_info": dict(metadata),
            "measurement_config": measurement_config,
            "device": str(self.device),
        }
