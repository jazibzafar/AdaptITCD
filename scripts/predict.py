"""Predict on one image with a trained run.

python scripts/predict.py --run /path/to/run_dir --image tile.tif [--out pred.png]
"""

import argparse
import os

import torch

from adapt_itc.inference.predict import (
    load_model_from_run,
    predict_image,
    read_image,
    save_inference_image,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--run", required=True, help="run directory or .ckpt inside one"
    )
    parser.add_argument("--image", required=True, help="image to predict on")
    parser.add_argument(
        "--out", default=None, help="output PNG (default: <run>/prediction_<image>.png)"
    )
    parser.add_argument(
        "--threshold", type=float, default=0.5, help="score threshold for drawing"
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    model, cfg = load_model_from_run(args.run, device=args.device)

    run_dir = args.run if not args.run.endswith(".ckpt") else os.path.dirname(args.run)
    out = args.out or os.path.join(
        run_dir, f"prediction_{os.path.splitext(os.path.basename(args.image))[0]}.png"
    )

    image = read_image(args.image)
    output = predict_image(model, image, device=args.device)
    save_inference_image(
        image,
        output,
        out,
        score_threshold=args.threshold,
        mask_threshold=cfg.model.roi_heads.mask_threshold,
    )


if __name__ == "__main__":
    main()
