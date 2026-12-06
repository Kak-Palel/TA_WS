"""
YOLO EigenGradCAM Utility built on `pytorch-grad-cam`.

Provides a reusable wrapper (`YOLOEigenGradCAM`) for generating class-discriminative
EigenGradCAM heatmaps and image overlays on Ultralytics YOLO detection models
(such as `weights/yolo26l.pt`) using `pytorch_grad_cam.EigenGradCAM`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn as nn
from pytorch_grad_cam import EigenGradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.utils.ops import non_max_suppression, scale_boxes

# Friendly aliases -> COCO / YOLO class names
CLASS_ALIASES: Dict[str, str] = {
    "motorbike": "motorcycle",
    "bike": "motorcycle",
}


class SignedEigenGradCAM(EigenGradCAM):
    """
    Subclass of `pytorch_grad_cam.EigenGradCAM` that:
      1. Computes the same 1st principal component of `grads * activations` via
         economy SVD (`full_matrices=False`) for faster execution on high-res
         YOLO pyramid feature maps.
      2. Resolves SVD's inherent +/- sign ambiguity so the dominant activation
         tail is oriented positively before `BaseCAM`'s `np.maximum(cam, 0)`
         clipping (preventing inverted background/donut artifacts).
    """

    def get_cam_image(
        self,
        input_tensor: torch.Tensor,
        target_layer: nn.Module,
        target_category,
        activations: np.ndarray,
        grads: np.ndarray,
        eigen_smooth: bool,
    ) -> np.ndarray:
        weighted = (grads * activations).copy()
        weighted[np.isnan(weighted)] = 0.0
        projections = []
        for sample in weighted:
            reshaped = sample.reshape(sample.shape[0], -1).transpose()
            reshaped = reshaped - reshaped.mean(axis=0)
            _, _, vt = np.linalg.svd(reshaped, full_matrices=False)
            proj = reshaped @ vt[0, :]
            # Canonicalize arbitrary SVD sign so the dominant sparse peak is positive
            if abs(float(proj.min())) > abs(float(proj.max())):
                proj = -proj
            projections.append(proj.reshape(sample.shape[1:]))
        return np.float32(projections)


class YOLODetectionWrapper(nn.Module):
    """
    Wraps an Ultralytics `DetectionModel` so `forward(x)` returns a single tensor
    of shape `(B, 4 + nc, N)` containing decoded boxes and class probabilities
    with gradients intact for `pytorch-grad-cam`.
    """

    def __init__(self, detection_model: nn.Module) -> None:
        super().__init__()
        self.model = detection_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.model(x)
        # Standard Ultralytics Detect in eval mode returns (preds, raw_feats)
        # where preds has shape (B, 4 + nc, N) with sigmoid already applied to class scores.
        if isinstance(out, (tuple, list)):
            preds = out[0]
            # Handle end2end Detect head (if enabled in newer Ultralytics) where out[0]
            # may come from detached one2one branch; fall back to one2many raw features.
            if not preds.requires_grad and len(out) > 1 and isinstance(out[1], dict) and "one2many" in out[1]:
                raw_feats = out[1]["one2many"]
                cls_logits = [f[:, 4:, :, :].flatten(2) for f in raw_feats]
                box_preds = [f[:, :4, :, :].flatten(2) for f in raw_feats]
                cls_probs = torch.sigmoid(torch.cat(cls_logits, dim=2))
                return torch.cat([torch.cat(box_preds, dim=2), cls_probs], dim=1)
            return preds
        return out


class YOLOClassTarget:
    """
    `pytorch-grad-cam` target callable for one or more YOLO class IDs.

    Given a single batch item output of shape `(4 + nc, N)`, computes a scalar
    differentiable score for the requested class IDs so gradients flow back to
    the target feature pyramid layers.
    """

    def __init__(
        self,
        class_ids: Sequence[int],
        conf_threshold: float = 0.0,
        top_k: Optional[int] = None,
        balance_classes: bool = False,
    ) -> None:
        if not class_ids:
            raise ValueError("class_ids must contain at least one class index.")
        self.class_ids: Tuple[int, ...] = tuple(int(c) for c in class_ids)
        self.conf_threshold: float = float(conf_threshold)
        self.top_k: Optional[int] = top_k
        self.balance_classes: bool = balance_classes

    def __call__(self, model_output: torch.Tensor) -> torch.Tensor:
        # model_output shape: (4 + nc, N)
        cls_scores = model_output[4:, :]  # (nc, N), probabilities in [0, 1]

        per_class_losses: List[torch.Tensor] = []
        for cid in self.class_ids:
            scores = cls_scores[cid]  # (N,)
            if self.conf_threshold > 0.0:
                mask = scores >= self.conf_threshold
                if mask.any():
                    selected = scores[mask]
                else:
                    # Fallback so gradients remain non-zero even when no box passes threshold
                    k = min(self.top_k or 20, scores.numel())
                    selected = torch.topk(scores, k=k).values
            elif self.top_k is not None:
                k = min(self.top_k, scores.numel())
                selected = torch.topk(scores, k=k).values
            else:
                selected = scores

            loss_c = selected.sum()
            if self.balance_classes:
                loss_c = loss_c / (loss_c.detach().clamp(min=1e-6))
            per_class_losses.append(loss_c)

        return torch.stack(per_class_losses).sum()


def resolve_class_ids(
    class_spec: Union[str, int, Sequence[Union[str, int]]],
    names: Dict[int, str],
) -> Tuple[List[int], List[str]]:
    """
    Resolve class specifier(s) into `(class_ids, class_names)`.

    Supports:
      - `"motorbike"` / `"motorcycle"` -> `[3]`
      - `"person"` -> `[0]`
      - `"both"` -> `[0, 3]` (person + motorcycle)
      - Comma-separated strings like `"person,motorbike"`
      - Sequences of names or integer class IDs
    """
    name_to_id: Dict[str, int] = {v.lower(): int(k) for k, v in names.items()}

    if isinstance(class_spec, int):
        tokens: List[Union[str, int]] = [class_spec]
    elif isinstance(class_spec, str):
        raw = class_spec.strip().lower()
        if raw == "both":
            tokens = ["person", "motorcycle"]
        else:
            tokens = [t.strip() for t in raw.split(",") if t.strip()]
    else:
        tokens = list(class_spec)

    class_ids: List[int] = []
    class_names: List[str] = []
    seen = set()

    for tok in tokens:
        if isinstance(tok, int) or (isinstance(tok, str) and tok.isdigit()):
            cid = int(tok)
            if cid not in names:
                raise ValueError(f"Class ID {cid} not found in model names (0..{len(names) - 1}).")
            cname = names[cid]
        else:
            key = str(tok).strip().lower()
            if key == "both":
                for sub_id, sub_name in zip(*resolve_class_ids("both", names)):
                    if sub_id not in seen:
                        seen.add(sub_id)
                        class_ids.append(sub_id)
                        class_names.append(sub_name)
                continue
            key = CLASS_ALIASES.get(key, key)
            if key not in name_to_id:
                raise ValueError(f"Unknown class name '{tok}'. Available aliases: {list(CLASS_ALIASES.keys())}.")
            cid = name_to_id[key]
            cname = names[cid]

        if cid not in seen:
            seen.add(cid)
            class_ids.append(cid)
            class_names.append(cname)

    if not class_ids:
        raise ValueError(f"Could not resolve any class IDs from '{class_spec}'.")
    return class_ids, class_names


def get_default_target_layer_indices(detection_model: nn.Module) -> List[int]:
    """
    Return the indices of the feature pyramid layers feeding the final `Detect` head
    (e.g. `[16, 19, 22]` for YOLO26l P3/P4/P5).
    """
    layers = detection_model.model
    detect_layer = layers[-1]
    from_indices = getattr(detect_layer, "f", None)
    if isinstance(from_indices, (list, tuple)) and all(isinstance(i, int) for i in from_indices):
        return [i if i >= 0 else len(layers) + i for i in from_indices]
    return [len(layers) - 2]


class YOLOEigenGradCAM:
    """
    EigenGradCAM runner for Ultralytics YOLO detection models using `pytorch-grad-cam`.
    """

    def __init__(
        self,
        weights_path: Union[str, Path],
        target_layer_indices: Optional[Sequence[int]] = None,
        device: Optional[str] = None,
        imgsz: int = 640,
    ) -> None:
        self.weights_path = Path(weights_path)
        if not self.weights_path.exists():
            raise FileNotFoundError(f"YOLO weights not found: {self.weights_path}")

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.imgsz = int(imgsz)

        self.yolo = YOLO(str(self.weights_path))
        self.names: Dict[int, str] = dict(self.yolo.names)

        # Move inner DetectionModel to target device and enable gradients on parameters
        self.detection_model = self.yolo.model.to(self.device)
        self.detection_model.eval()
        for param in self.detection_model.parameters():
            param.requires_grad_(True)

        self.stride = int(max(self.detection_model.stride.max().item(), 32))
        self.wrapped_model = YOLODetectionWrapper(self.detection_model).to(self.device)
        self.wrapped_model.eval()

        if target_layer_indices is None:
            self.target_layer_indices = get_default_target_layer_indices(self.detection_model)
        else:
            self.target_layer_indices = [int(i) for i in target_layer_indices]

        self.target_layers = [self.detection_model.model[i] for i in self.target_layer_indices]
        self.cam = SignedEigenGradCAM(model=self.wrapped_model, target_layers=self.target_layers)

    def _preprocess(self, image_bgr: np.ndarray) -> Tuple[torch.Tensor, Tuple[int, int, int, int]]:
        """
        Letterbox-resize a BGR uint8 image exactly like Ultralytics YOLO and return
        `(input_tensor, (top, bottom, left, right))` padding margins.
        """
        orig_h, orig_w = image_bgr.shape[:2]
        letterbox = LetterBox(new_shape=(self.imgsz, self.imgsz), auto=True, stride=self.stride)
        padded_bgr = letterbox(image=image_bgr)
        pad_h, pad_w = padded_bgr.shape[:2]

        # Compute exact scale and padding applied by LetterBox
        r = min(self.imgsz / orig_h, self.imgsz / orig_w)
        unpad_w = int(round(orig_w * r))
        unpad_h = int(round(orig_h * r))
        dw = (pad_w - unpad_w) / 2.0
        dh = (pad_h - unpad_h) / 2.0
        top = int(round(dh - 0.1))
        bottom = int(round(dh + 0.1))
        left = int(round(dw - 0.1))
        right = int(round(dw + 0.1))

        rgb = cv2.cvtColor(padded_bgr, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().unsqueeze(0) / 255.0
        tensor = tensor.to(self.device).requires_grad_(True)
        return tensor, (top, bottom, left, right)

    @staticmethod
    def _unpad_cam(
        cam_map: np.ndarray,
        pad_tblr: Tuple[int, int, int, int],
        orig_hw: Tuple[int, int],
    ) -> np.ndarray:
        """Remove letterbox padding from CAM and resize cleanly to `(orig_h, orig_w)`."""
        top, bottom, left, right = pad_tblr
        h, w = cam_map.shape[:2]
        y1 = top
        y2 = h - bottom if bottom > 0 else h
        x1 = left
        x2 = w - right if right > 0 else w
        cropped = cam_map[y1:y2, x1:x2]

        orig_h, orig_w = orig_hw
        resized = cv2.resize(cropped, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        # Re-normalize to [0, 1] after cropping away padded border
        r_min, r_max = float(resized.min()), float(resized.max())
        if r_max > r_min:
            resized = (resized - r_min) / (r_max - r_min)
        else:
            resized = np.zeros_like(resized, dtype=np.float32)
        return resized.astype(np.float32)

    def _compute_single_cam(
        self,
        input_tensor: torch.Tensor,
        pad_tblr: Tuple[int, int, int, int],
        orig_hw: Tuple[int, int],
        class_ids: Sequence[int],
        conf_threshold: float = 0.0,
        top_k: Optional[int] = None,
        balance_classes: bool = False,
    ) -> np.ndarray:
        """Compute unpadded `[0, 1]` grayscale EigenGradCAM for `class_ids`."""
        target = YOLOClassTarget(
            class_ids=class_ids,
            conf_threshold=conf_threshold,
            top_k=top_k,
            balance_classes=balance_classes and len(class_ids) > 1,
        )
        self.detection_model.zero_grad(set_to_none=True)
        raw_cam = self.cam(input_tensor=input_tensor, targets=[target])[0]
        return self._unpad_cam(raw_cam, pad_tblr, orig_hw)

    def generate(
        self,
        image_bgr: np.ndarray,
        class_spec: Union[str, int, Sequence[Union[str, int]]],
        conf_threshold: float = 0.0,
        top_k: Optional[int] = None,
        combine_mode: str = "max",
        image_weight: float = 0.5,
        colormap: int = cv2.COLORMAP_JET,
        draw_boxes: bool = False,
        box_conf: float = 0.25,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute EigenGradCAM heatmap and overlay on the original BGR image.

        Parameters:
            image_bgr: Original image in OpenCV BGR uint8 format `(H, W, 3)`.
            class_spec: `"motorbike"`, `"motorcycle"`, `"person"`, `"both"`, or class ID(s).
            conf_threshold: Optional minimum confidence filter for target anchors (`0.0` uses all).
            top_k: Optional top-K anchors per class to backpropagate from.
            combine_mode: How to combine multiple classes (e.g. `"both"`):
                - `"max"` (default): compute each class heatmap separately and take
                  elementwise `np.maximum` across classes.
                - `"joint"`: single backward pass summing balanced class targets.
            image_weight: Blending weight for original image in `show_cam_on_image` (`0.5` = 50/50).
            colormap: OpenCV colormap for `show_cam_on_image` (default `cv2.COLORMAP_JET`).
            draw_boxes: If True, also draws YOLO detections for the selected class(es) on the overlay.
            box_conf: Confidence threshold used when `draw_boxes=True`.

        Returns:
            overlay_bgr: Original image overlayed with the EigenGradCAM heatmap (BGR uint8).
            grayscale_cam: Normalized `(H, W)` float32 heatmap in `[0, 1]`.
        """
        class_ids, _ = resolve_class_ids(class_spec, self.names)
        orig_h, orig_w = image_bgr.shape[:2]

        input_tensor, pad_tblr = self._preprocess(image_bgr)

        if len(class_ids) > 1 and combine_mode == "max":
            per_class_cams = [
                self._compute_single_cam(
                    input_tensor=input_tensor,
                    pad_tblr=pad_tblr,
                    orig_hw=(orig_h, orig_w),
                    class_ids=[cid],
                    conf_threshold=conf_threshold,
                    top_k=top_k,
                )
                for cid in class_ids
            ]
            grayscale_cam = np.maximum.reduce(per_class_cams).astype(np.float32)
        elif combine_mode in ("max", "joint"):
            grayscale_cam = self._compute_single_cam(
                input_tensor=input_tensor,
                pad_tblr=pad_tblr,
                orig_hw=(orig_h, orig_w),
                class_ids=class_ids,
                conf_threshold=conf_threshold,
                top_k=top_k,
                balance_classes=True,
            )
        else:
            raise ValueError(f"Unsupported combine_mode '{combine_mode}'. Use 'max' or 'joint'.")

        rgb_float = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        overlay_rgb = show_cam_on_image(
            rgb_float,
            grayscale_cam,
            use_rgb=True,
            colormap=colormap,
            image_weight=image_weight,
        )
        overlay_bgr = cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR)

        if draw_boxes:
            with torch.no_grad():
                preds = self.wrapped_model(input_tensor.detach())
            nms_out = non_max_suppression(
                preds,
                conf_thres=box_conf,
                classes=class_ids,
            )[0]
            if nms_out is not None and len(nms_out) > 0:
                boxes = nms_out.clone()
                boxes[:, :4] = scale_boxes(
                    input_tensor.shape[2:], boxes[:, :4], (orig_h, orig_w)
                ).round()
                for row in boxes:
                    x1, y1, x2, y2, conf, cid = row.tolist()
                    x1, y1, x2, y2, cid = int(x1), int(y1), int(x2), int(y2), int(cid)
                    label = f"{self.names[cid]} {conf:.2f}"
                    color = (0, 255, 0) if cid == 3 else (255, 200, 0)
                    cv2.rectangle(overlay_bgr, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(
                        overlay_bgr,
                        label,
                        (x1, max(15, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        color,
                        1,
                        cv2.LINE_AA,
                    )

        return overlay_bgr, grayscale_cam

    def close(self) -> None:
        """Release forward/backward hooks registered by `pytorch-grad-cam`."""
        if hasattr(self, "cam") and self.cam is not None:
            self.cam.activations_and_grads.release()

    def __enter__(self) -> "YOLOEigenGradCAM":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
