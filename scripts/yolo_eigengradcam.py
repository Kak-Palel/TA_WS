"""
Generate EigenGradCAM heatmap overlays for YOLO26l on images in `tes_snapshot/`.

Usage (following docs/WORKSPACE_CONVENTION.md):
    PYTHONPATH=/home/olel/Projects/TA python3 scripts/yolo_eigengradcam.py
    PYTHONPATH=/home/olel/Projects/TA python3 scripts/yolo_eigengradcam.py --classes motorbike
    PYTHONPATH=/home/olel/Projects/TA python3 scripts/yolo_eigengradcam.py --classes person
    PYTHONPATH=/home/olel/Projects/TA python3 scripts/yolo_eigengradcam.py --classes both
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import cv2

from utils.yolo_gradcam import YOLOEigenGradCAM, resolve_class_ids

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run EigenGradCAM (pytorch-grad-cam) on YOLO26l over an image folder."
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=PROJECT_ROOT / "weights" / "yolo26l.pt",
        help="Path to YOLO model weights (default: weights/yolo26l.pt).",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=PROJECT_ROOT / "tes_snapshot",
        help="Directory containing input images (default: tes_snapshot).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "snapshot_res" / "eigengradcam",
        help="Directory to save overlay images (default: snapshot_res/eigengradcam).",
    )
    parser.add_argument(
        "--classes",
        type=str,
        default="all",
        help=(
            "Target class mode: 'motorbike' (or 'motorcycle'), 'person', 'both', "
            "'all' (runs motorbike, person, and both into subfolders), "
            "or a comma-separated list of COCO class names/IDs."
        ),
    )
    parser.add_argument(
        "--layers",
        type=int,
        nargs="+",
        default=None,
        help="Optional target layer indices in model.model (default: Detect neck inputs [16, 19, 22]).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="YOLO inference image size (default: 640).",
    )
    parser.add_argument(
        "--image-weight",
        type=float,
        default=0.5,
        help="Original image blend weight in [0, 1] (default: 0.5).",
    )
    parser.add_argument(
        "--conf-threshold",
        type=float,
        default=0.0,
        help="Optional confidence threshold for target anchors (default: 0.0 = all anchors).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Optional top-K anchors per class to backpropagate from.",
    )
    parser.add_argument(
        "--draw-boxes",
        action="store_true",
        help="Also draw detected bounding boxes for the target class(es) on top of the overlay.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Torch device ('cuda', 'cpu', etc.). Auto-detects by default.",
    )
    return parser.parse_args()


def collect_images(input_dir: Path) -> List[Path]:
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    return sorted(
        p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def main() -> None:
    args = parse_args()
    image_paths = collect_images(args.input_dir)
    if not image_paths:
        raise FileNotFoundError(f"No images found in {args.input_dir}")

    if args.classes.strip().lower() == "all":
        modes = ["motorbike", "person", "both"]
    else:
        modes = [args.classes.strip()]

    with YOLOEigenGradCAM(
        weights_path=args.weights,
        target_layer_indices=args.layers,
        device=args.device,
        imgsz=args.imgsz,
    ) as cam_runner:
        print(f"Loaded {args.weights} on {cam_runner.device}")
        print(f"Target layers: {cam_runner.target_layer_indices}")
        print(f"Found {len(image_paths)} images in {args.input_dir}")

        for mode in modes:
            class_ids, class_names = resolve_class_ids(mode, cam_runner.names)
            mode_dir = args.output_dir / mode.replace(",", "_") if len(modes) > 1 else args.output_dir
            mode_dir.mkdir(parents=True, exist_ok=True)
            print(f"\nRunning EigenGradCAM for '{mode}' -> classes {list(zip(class_ids, class_names))}")

            for img_path in image_paths:
                img_bgr = cv2.imread(str(img_path))
                if img_bgr is None:
                    print(f"  [skip] Failed to read {img_path}")
                    continue

                overlay_bgr, _ = cam_runner.generate(
                    image_bgr=img_bgr,
                    class_spec=mode,
                    conf_threshold=args.conf_threshold,
                    top_k=args.top_k,
                    image_weight=args.image_weight,
                    draw_boxes=args.draw_boxes,
                )

                out_path = mode_dir / f"{img_path.stem}_{mode.replace(',', '_')}.png"
                cv2.imwrite(str(out_path), overlay_bgr)
                print(f"  Saved {out_path}")


if __name__ == "__main__":
    main()
