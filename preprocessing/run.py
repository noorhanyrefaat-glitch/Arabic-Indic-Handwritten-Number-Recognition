"""التشغيل: python preprocessing/run.py image.jpg [--out results]"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from digit_segmentation import prepare_digits_for_model, segment_multi_digit_number
from image_processing import preprocess


def save(path, img):
    cv2.imencode(".png", img)[1].tofile(str(path))  # يدعم المسارات العربي


def panel(title, img, width=900):
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h = max(1, round(img.shape[0] * width / img.shape[1]))
    img = cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA)
    bar = np.full((34, width, 3), 40, np.uint8)
    cv2.putText(bar, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return np.vstack([bar, img])


def report(source):
    """صورة واحدة فيها كل المراحل قبل وبعد."""
    stages = preprocess(source)
    _, vis, digits = segment_multi_digit_number(source)
    tiles = [cv2.copyMakeBorder(cv2.resize(d, (84, 84), interpolation=cv2.INTER_NEAREST),
                                3, 3, 3, 3, cv2.BORDER_CONSTANT, value=150) for d in digits] or [np.zeros((90, 90), np.uint8)]
    tiles += [np.full((90, 90), 255, np.uint8)] * (-len(tiles) % 10)
    grid = np.vstack([np.hstack(tiles[i:i + 10]) for i in range(0, len(tiles), 10)])
    image = np.vstack([
        panel("1) Input (grayscale)", stages["gray"]),
        panel("2) Threshold", stages["binary"]),
        panel("3) Noise removed", stages["clean"]),
        panel(f"4) Bounding boxes: {len(digits)}", vis),
        panel("5) 28x28 digits, left to right", grid),
    ])
    return image, digits


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    image, digits = report(args.image)
    stem = Path(args.image).stem
    save(out / f"{stem}_steps.png", image)
    for i, d in enumerate(digits, 1):
        save(out / f"{stem}_digit_{i:02d}.png", d)
    np.save(out / f"{stem}_model_input.npy", prepare_digits_for_model(digits))
    print(f"عدد الأرقام: {len(digits)} | النتائج في: {out}")
