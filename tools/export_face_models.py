"""Build the two face model files from Google's MediaPipe releases.

    pip install "tensorflow-cpu==2.15.1" "tf2onnx==1.16.1" "onnx==1.15.0" "numpy<2"
    python tools/export_face_models.py OUTPUT_FOLDER

Python 3.11 (TensorFlow 2.15 has no wheels for 3.12).  It downloads the official files, checks them against
the SHA-256 published on their Hugging Face mirrors, and converts them to ONNX opset 17:

- selfie_multiclass_256x256.tflite        -> selfie_multiclass_256x256.onnx
- face_landmarker.task / face_landmarks_detector.tflite -> face_landmarks_478.onnx
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://storage.googleapis.com/mediapipe-models/"
SOURCES = {
    "selfie_multiclass_256x256.tflite": (
        BASE + "image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite",
        "c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0",
    ),
    "face_landmarker.task": (
        BASE + "face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
        "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
    ),
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fetch(name: str, folder: Path) -> Path:
    url, digest = SOURCES[name]
    target = folder / name
    urllib.request.urlretrieve(url, target)
    if _sha256(target) != digest:
        raise SystemExit(f"{name}: checksum mismatch, the upstream file changed")
    return target


def _convert(tflite: Path, onnx: Path) -> None:
    subprocess.run([sys.executable, "-m", "tf2onnx.convert", "--tflite", str(tflite),
                    "--output", str(onnx), "--opset", "17"], check=True)


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        _convert(_fetch("selfie_multiclass_256x256.tflite", work), out / "selfie_multiclass_256x256.onnx")
        with zipfile.ZipFile(_fetch("face_landmarker.task", work)) as bundle:
            bundle.extract("face_landmarks_detector.tflite", work)
        _convert(work / "face_landmarks_detector.tflite", out / "face_landmarks_478.onnx")
    for name in ("selfie_multiclass_256x256.onnx", "face_landmarks_478.onnx"):
        path = out / name
        print(f"{name}  {path.stat().st_size} bytes  SHA-256 {_sha256(path)}")


if __name__ == "__main__":
    main()
