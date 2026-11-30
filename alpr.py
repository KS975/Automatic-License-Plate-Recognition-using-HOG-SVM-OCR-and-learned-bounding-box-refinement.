"""Small CPU-only license plate detection and OCR baseline.

This is an independently trained HOG + linear SVM detector followed by a
pretrained RapidOCR recognizer. It is NOT NVIDIA's TAO/DeepStream pipeline.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
from sklearn.svm import LinearSVC


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "openalpr_us"
MODEL_PATH = ROOT / "models" / "plate_hog_svm.npz"
RESULTS_DIR = ROOT / "results"
BASE_URL = "https://raw.githubusercontent.com/openalpr/benchmarks/master/endtoend/us/"
HOG_WINDOW = (64, 32)


def manifest() -> dict[str, list[str]]:
    return json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))


def all_stems() -> list[str]:
    sections = manifest()
    return sections["train"] + sections["validation"] + sections["test"]


def download_data(workers: int = 8) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    targets = [(stem, ext) for stem in all_stems() for ext in (".jpg", ".txt")]

    def fetch(item: tuple[str, str]) -> None:
        stem, ext = item
        target = DATA_DIR / f"{stem}{ext}"
        if target.exists() and target.stat().st_size:
            return
        request = urllib.request.Request(BASE_URL + target.name, headers={"User-Agent": "alpr-student-baseline"})
        with urllib.request.urlopen(request, timeout=30) as response:
            contents = response.read()
        if not contents:
            raise RuntimeError(f"Empty download: {target.name}")
        target.write_bytes(contents)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fetch, item) for item in targets]
        for future in as_completed(futures):
            future.result()
    print(f"Ready: {len(all_stems())} labeled OpenALPR images in {DATA_DIR}")


def annotation(stem: str) -> tuple[tuple[int, int, int, int], str]:
    fields = (DATA_DIR / f"{stem}.txt").read_text(encoding="utf-8").strip().split("\t")
    if len(fields) != 6:
        raise ValueError(f"Unexpected OpenALPR annotation format: {stem}")
    x, y, w, h = map(int, fields[1:5])
    return (x, y, w, h), clean_text(fields[5])


def image_for(stem: str) -> np.ndarray:
    image = cv2.imread(str(DATA_DIR / f"{stem}.jpg"))
    if image is None:
        raise FileNotFoundError(f"Missing image for {stem}; run `python alpr.py download` first")
    return image


def clean_text(text: str) -> str:
    return "".join(c for c in text.upper() if c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")


def make_hog() -> cv2.HOGDescriptor:
    return cv2.HOGDescriptor(HOG_WINDOW, (16, 16), (8, 8), (8, 8), 9)


def features(hog: cv2.HOGDescriptor, patch: np.ndarray) -> np.ndarray:
    interpolation = cv2.INTER_AREA if patch.shape[1] > HOG_WINDOW[0] else cv2.INTER_CUBIC
    resized = cv2.resize(patch, HOG_WINDOW, interpolation=interpolation)
    return hog.compute(resized).reshape(-1)


def overlap_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    x, y, w, h = a
    bx, by, bw, bh = b
    iw = max(0, min(x + w, bx + bw) - max(x, bx))
    ih = max(0, min(y + h, by + bh) - max(y, by))
    intersection = iw * ih
    return intersection / (w * h + bw * bh - intersection + 1e-9)


def train_model(out_path: Path = MODEL_PATH) -> None:
    rng = random.Random(43)
    hog = make_hog()
    inputs: list[np.ndarray] = []
    labels: list[int] = []
    for stem in manifest()["train"]:
        image = image_for(stem)
        (x, y, w, h), _ = annotation(stem)
        for margin in (0.0, 0.08, 0.16):
            dx, dy = round(w * margin), round(h * margin)
            patch = image[max(0, y - dy):min(image.shape[0], y + h + dy),
                          max(0, x - dx):min(image.shape[1], x + w + dx)]
            inputs.append(features(hog, patch))
            labels.append(1)
        for _ in range(12):
            for _retry in range(100):
                neg_w = min(round(w * rng.uniform(0.6, 2.4)), image.shape[1] - 1)
                neg_h = min(round(neg_w / 2), image.shape[0] - 1)
                nx = rng.randrange(image.shape[1] - neg_w)
                ny = rng.randrange(image.shape[0] - neg_h)
                if overlap_iou((x, y, w, h), (nx, ny, neg_w, neg_h)) < 0.01:
                    break
            inputs.append(features(hog, image[ny:ny + neg_h, nx:nx + neg_w]))
            labels.append(0)
    X = np.asarray(inputs, dtype=np.float32)
    y = np.asarray(labels)
    classifier = LinearSVC(C=0.1, class_weight="balanced", random_state=42, max_iter=5000)
    classifier.fit(X, y)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, weights=classifier.coef_.ravel().astype(np.float32),
             bias=np.float32(classifier.intercept_[0]),
             training_images=np.int32(len(manifest()["train"])))
    print(f"Saved {out_path}; {int(y.sum())} positive and {int((y == 0).sum())} negative training patches")


def load_detector(model_path: Path = MODEL_PATH) -> cv2.HOGDescriptor:
    if not model_path.exists():
        raise FileNotFoundError(f"Missing model {model_path}; run `python alpr.py train` first")
    with np.load(model_path, allow_pickle=False) as model:
        coefficients = np.r_[model["weights"], model["bias"]].astype(np.float32)
    hog = make_hog()
    hog.setSVMDetector(coefficients)
    return hog


def candidates(image: np.ndarray, hog: cv2.HOGDescriptor, limit: int = 8) -> list[tuple[tuple[int, int, int, int], float]]:
    boxes, scores = hog.detectMultiScale(
        image, hitThreshold=0.30, winStride=(8, 8), padding=(0, 0),
        scale=1.06, groupThreshold=0,
    )
    ranked = sorted(((tuple(map(int, box)), float(score)) for box, score in zip(boxes, scores)),
                    key=lambda item: item[1], reverse=True)
    kept: list[tuple[tuple[int, int, int, int], float]] = []
    for box, score in ranked:
        if all(overlap_iou(box, old_box) < 0.45 for old_box, _ in kept):
            kept.append((box, score))
            if len(kept) >= limit:
                break
    return kept


def read_plate(image: np.ndarray, box: tuple[int, int, int, int], ocr_engine) -> tuple[str, float]:
    x, y, w, h = box
    pad_x, pad_y = max(2, round(w * 0.04)), max(1, round(h * 0.04))
    crop = image[max(0, y - pad_y):min(image.shape[0], y + h + pad_y),
                 max(0, x - pad_x):min(image.shape[1], x + w + pad_x)]
    if crop.size == 0:
        return "", 0.0
    scale = max(1.0, 110 / crop.shape[0])
    crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    output = ocr_engine(crop, use_det=False, use_cls=False)
    texts = getattr(output, "txts", ()) or ()
    scores = getattr(output, "scores", ()) or ()
    if not texts:
        return "", 0.0
    return clean_text(texts[0]), float(scores[0])


def predict(image: np.ndarray, hog: cv2.HOGDescriptor, ocr_engine) -> dict:
    ranked = []
    for box, detector_score in candidates(image, hog):
        text, ocr_score = read_plate(image, box, ocr_engine)
        valid_length = 5 <= len(text) <= 8
        combined = detector_score + 0.7 * ocr_score + (0.25 if valid_length else -0.75)
        ranked.append((combined, box, text, detector_score, ocr_score))
    if not ranked:
        return {"box": None, "text": "", "detector_score": None, "ocr_score": None}
    _, box, text, detector_score, ocr_score = max(ranked, key=lambda item: item[0])
    return {"box": box, "text": text, "detector_score": round(detector_score, 4),
            "ocr_score": round(ocr_score, 4)}


def annotate_image(image: np.ndarray, result: dict, out_path: Path) -> None:
    canvas = image.copy()
    if result["box"]:
        x, y, w, h = result["box"]
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (0, 220, 0), 3)
        cv2.putText(canvas, result["text"] or "unreadable", (x, max(25, y - 9)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 0), 2)
    else:
        cv2.putText(canvas, "No plate detected", (20, 35), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (0, 0, 255), 2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(current[-1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)))
        prev = current
    return prev[-1]


def evaluate(split: str, model_path: Path = MODEL_PATH, max_examples: int = 4) -> dict:
    from rapidocr import RapidOCR

    if split not in ("validation", "test"):
        raise ValueError("split must be validation or test")
    hog = load_detector(model_path)
    ocr_engine = RapidOCR()
    rows = []
    for index, stem in enumerate(manifest()[split]):
        image = image_for(stem)
        actual_box, actual_text = annotation(stem)
        start = time.perf_counter()
        result = predict(image, hog, ocr_engine)
        elapsed = time.perf_counter() - start
        iou = overlap_iou(actual_box, result["box"]) if result["box"] else 0.0
        rows.append({"file": f"{stem}.jpg", "actual": actual_text,
                     "predicted": result["text"], "iou": round(iou, 4),
                     "detected_iou_0_5": int(iou >= 0.5),
                     "exact_match": int(iou >= 0.5 and result["text"] == actual_text),
                     "normalized_char_similarity": round(1 - edit_distance(result["text"], actual_text) / max(len(actual_text), len(result["text"]), 1), 4),
                     "seconds": round(elapsed, 4), "detector_score": result["detector_score"],
                     "ocr_score": result["ocr_score"]})
        if index < max_examples:
            annotate_image(image, result, RESULTS_DIR / f"{split}_example_{index + 1}.jpg")
        print(f"{split} {index + 1}/{len(manifest()[split])}: {actual_text} -> {result['text'] or '(none)'}; IoU={iou:.2f}")
    summary = {"split": split, "images": len(rows),
               "plate_detection_recall_at_iou_0_5": round(sum(r["detected_iou_0_5"] for r in rows) / len(rows), 4),
               "end_to_end_exact_match_accuracy": round(sum(r["exact_match"] for r in rows) / len(rows), 4),
               "mean_normalized_char_similarity": round(sum(r["normalized_char_similarity"] for r in rows) / len(rows), 4),
               "mean_seconds_per_image": round(sum(r["seconds"] for r in rows) / len(rows), 4),
               "ocr_model": "RapidOCR PP-OCRv6 small pretrained recognizer",
               "detector_model": "HOG + LinearSVC trained on 40 OpenALPR US images",
               "notes": "Exploratory small-sample baseline; no NVIDIA TAO, DeepStream or real-time video deployment."}
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with (RESULTS_DIR / f"{split}_predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (RESULTS_DIR / f"{split}_metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("download", help="Download the deterministic 60-image public OpenALPR subset")
    sub.add_parser("train", help="Train a small HOG + linear SVM plate detector")
    prediction = sub.add_parser("predict", help="Predict a plate from one image")
    prediction.add_argument("image", type=Path)
    prediction.add_argument("--output", type=Path, default=RESULTS_DIR / "single_prediction.jpg")
    evaluation = sub.add_parser("evaluate", help="Evaluate only labeled validation/test images")
    evaluation.add_argument("--split", choices=("validation", "test"), default="validation")
    args = parser.parse_args()
    if args.command == "download":
        download_data()
    elif args.command == "train":
        train_model()
    elif args.command == "evaluate":
        evaluate(args.split)
    else:
        from rapidocr import RapidOCR
        image = cv2.imread(str(args.image))
        if image is None:
            parser.error(f"Cannot read {args.image}")
        result = predict(image, load_detector(), RapidOCR())
        annotate_image(image, result, args.output)
        print(json.dumps(result, indent=2))
        print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
