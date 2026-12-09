"""Predict on one image with a trained run (new config.yaml runs and old args.yaml runs).

python scripts/predict.py --run /path/to/run_dir --image tile.tif --out pred.png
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
    parser.add_argument(
        "--image",
        default=None,
        help="image to predict on (default: predict.candidate_image)",
    )
    parser.add_argument(
        "--out", default=None, help="output PNG (default: <run>/prediction_<image>.png)"
    )
    parser.add_argument(
        "--threshold", type=float, default=0.5, help="score threshold for drawing"
    )
    parser.add_argument(
        "--box-score-thresh",
        type=float,
        default=None,
        help="override the model's box_score_thresh (legacy runs default to 0.01)",
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    overrides = (
        {"box_score_thresh": args.box_score_thresh}
        if args.box_score_thresh is not None
        else None
    )
    model, cfg = load_model_from_run(
        args.run, model_overrides=overrides, device=args.device
    )

    image_path = args.image or (cfg.get("predict") or {}).get("candidate_image")
    if not image_path:
        raise SystemExit(
            "No --image given and the run config has no predict.candidate_image"
        )
    run_dir = args.run if not args.run.endswith(".ckpt") else os.path.dirname(args.run)
    out = args.out or os.path.join(
        run_dir, f"prediction_{os.path.splitext(os.path.basename(image_path))[0]}.png"
    )

    image = read_image(image_path)
    output = predict_image(model, image, device=args.device)
    save_inference_image(image, output, out, threshold=args.threshold)


if __name__ == "__main__":
    main()
