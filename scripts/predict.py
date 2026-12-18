"""Predict on one image with a trained model and save a drawing of the result.

python scripts/predict.py --model <run_dir | model.pt> --image tile.tif [--out pred.png]

Masks are binarized with the model's saved ``roi_heads.mask_threshold``; ``--threshold`` only
chooses which detections are drawn.
"""

import argparse
import os

import torch
from torchvision.io import write_png

from adapt_itc.inference.predict import draw_prediction, predict_image, read_image
from adapt_itc.io import RunDir, load_model


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--model", required=True, help="run directory, or a model.pt file"
    )
    parser.add_argument("--image", required=True, help="image to predict on")
    parser.add_argument(
        "--out",
        default=None,
        help="output PNG (default: prediction_<image>.png next to the model)",
    )
    parser.add_argument(
        "--threshold", type=float, default=0.5, help="score threshold for drawing"
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    model, cfg = load_model(args.model, device=args.device)
    print(f"Loaded {cfg.name} from {args.model}")

    stem = os.path.splitext(os.path.basename(args.image))[0]
    out = args.out or os.path.join(
        RunDir.open(args.model).path, f"prediction_{stem}.png"
    )

    image = read_image(args.image)
    pred = predict_image(model, image, device=args.device)
    drawing = draw_prediction(
        image,
        pred,
        score_threshold=args.threshold,
        mask_threshold=cfg.model.roi_heads.mask_threshold,
    )
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    write_png(drawing, out)
    print(f"Saved prediction to {out}")


if __name__ == "__main__":
    main()
