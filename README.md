# film-sim-models

Model files used by a desktop photo-editing app, published here so the app can download them on first use.
The files are **release attachments**, not part of the git history.

Licences and notices for every file: [LICENSE](LICENSE), [NOTICE](NOTICE) and [LICENSES/](LICENSES).

## person_maskrcnn_v2_fp16.onnx

Finds every person in a photo and returns one mask per person (used to build a "subject" mask).

| | |
|---|---|
| Release | [`v1`](https://github.com/CodingColaTW/film-sim-models/releases/tag/v1) |
| Size | 93,031,673 bytes (about 93 MB) |
| SHA-256 | `1142ce5dbfb005fe57281736a29de58e23c4f47a4c05dae491a281d8932dd22b` |
| Runtime | `onnxruntime` (CPU is enough; about 2 s for a 1024 px photo on a 10-core desktop CPU, measured with a warmed-up session) |

Always check the SHA-256 after downloading.

### Input and output

- Input `image`: `float32`, shape `(3, H, W)`, RGB, values in `[0, 1]`, no other normalisation. `H` and `W` may differ per call. It was tested with the long side at 1024 px, in landscape and portrait.
- Outputs, for the `n` detections found:
  - `boxes` `(n, 4)` as `x0, y0, x1, y1` in input pixels
  - `labels` `(n,)` COCO category ids; **person is `1`**
  - `scores` `(n,)`
  - `masks` `(n, 1, H, W)` probabilities in `[0, 1]`, already pasted to the input size

Keep detections with `labels == 1` and, for example, `scores >= 0.5`. The model keeps at most 30 detections above a score of 0.3.

### Where it comes from

- Architecture and weights: torchvision `maskrcnn_resnet50_fpn_v2`, weights `MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1` (trained on COCO).
- Converted with [`tools/export_person_model.py`](tools/export_person_model.py) in this repository:
  - ONNX opset 17, dynamic image size
  - proposals lowered from 1000 to 300 and detections from 100 to 30, for speed
  - large weight tensors stored as float16 and cast back to float32 at run time (computation stays float32)
- On five test photos the float16-stored model found the same number of people as the float32 model, and the masks differed by about 0.0001 on average. That is a small check, not a benchmark.

### Licences and what is not settled

- torchvision's code is BSD-3-Clause. torchvision states that its pre-trained weights "may have their own licenses or terms and conditions derived from the dataset used for training" and that users must decide whether they may use them for their purpose. It does not give the weights a separate licence.
- COCO: the annotations are licensed CC BY 4.0 (attribution required). The COCO consortium does not own the copyright of the images, which come from Flickr and fall under the Flickr terms of use. Lin et al., "Microsoft COCO: Common Objects in Context", 2014.
- The ResNet-50 backbone appears to have been trained from scratch, not initialised from ImageNet: the [recipe for these weights](https://github.com/pytorch/vision/pull/5773) passes no `--weights-backbone`, whose default in [`train.py`](https://github.com/pytorch/vision/blob/main/references/detection/train.py) is `None`. This is inferred from the current script, not stated by torchvision.
- Not settled: whether weights trained on COCO images count as derivative of those images. This is an open legal question.
- This repository gives no warranty. If you plan to use the file commercially, read the terms above yourself and ask someone qualified.

### Limits seen on stage photos

- People in the audience are detected as well; filter them if you only want the performers.
- A person shown on a projection screen can be detected.
- One small performer was missed in one of the five test photos.
- Mask edges are soft: the network predicts masks at 28 × 28 per box.

## Face models (release `v2`)

Two Google MediaPipe models converted to ONNX, used together to find skin and leave out hair, eyes, eyebrows
and lips.

| File | Size | SHA-256 |
|---|---|---|
| `selfie_multiclass_256x256.onnx` | 16,454,524 bytes | `316159422d7d16926452a080bcdd90443526ab0c3396ac587be195c1a972238b` |
| `face_landmarks_478.onnx` | 4,921,042 bytes | `373911fa5e845750d0facd5e6709d2f1663787c3b28b23583e8e89373073ab2c` |

Runtime: `onnxruntime` on the CPU.  Always check the SHA-256 after downloading.

### selfie_multiclass_256x256.onnx

- Input `input_29`: `float32`, shape `(1, 256, 256, 3)`, RGB, NHWC.  The app feeds values in `[0, 1]`; the
  Hugging Face card gives mean and std 127.5 (values in `[-1, 1]`), but on test photos `[0, 1]` gave cleaner
  masks.  Check this yourself before relying on either.
- Output `Identity`: `(1, 256, 256, 6)` **logits** (apply a softmax): 0 background, 1 hair, 2 body skin,
  3 face skin, 4 clothes, 5 others (accessories).
- Eyes, eyebrows and lips are part of face skin; the model card does not say otherwise.

### face_landmarks_478.onnx

- Input `input_12`: `float32`, shape `(n, 256, 256, 3)`, RGB in `[0, 1]`, a crop around one face.
- Outputs: `Identity` `(n, 1, 1, 1434)` = 478 points × (x, y, z) in crop pixels; `Identity_1` `(n, 1, 1, 1)`
  face presence as a logit (apply a sigmoid); `Identity_2` `(n, 1)` an extra score the app does not use.
- Point numbering is the MediaPipe face mesh's.

### Where they come from

- `selfie_multiclass_256x256.tflite` (float32) and `face_landmarker.task` (float16; the
  `face_landmarks_detector.tflite` inside it) from `storage.googleapis.com/mediapipe-models`, checked against
  the SHA-256 on the `litert-community` Hugging Face mirrors, which state the files are byte-identical.
- Converted with [`tools/export_face_models.py`](tools/export_face_models.py): `tf2onnx` 1.16.1, TensorFlow
  2.15.1, ONNX opset 17, no other change.  A rebuild is not byte-identical (the converter records file paths).

### Licences

- Both Hugging Face model cards
  ([multiclass](https://huggingface.co/litert-community/MediaPipe-ImageSegmenter-Selfie-Multiclass),
  [face landmarker](https://huggingface.co/litert-community/MediaPipe-FaceLandmarker)) give the licence as
  Apache 2.0, citing Google's model-card PDFs.  Neither states a non-commercial or redistribution limit.
- Out of scope on the cards: surveillance and identity recognition, life-critical decisions; the
  segmenter also excludes uses that need pixel-perfect masks, the landmarker faces turned more than 80° or
  less than half visible.
- Not checked: the PDFs' own wording, and what the models were trained on (the cards have no training-data
  section).

## Rebuilding the file

```
pip install torch torchvision onnx onnxscript numpy
python tools/export_person_model.py person_maskrcnn_v2_fp16.onnx
```

The result is not guaranteed to be byte-identical, so its SHA-256 can differ from the one above.
