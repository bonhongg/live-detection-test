# Live Object Detection with YOLO

A small real-time object detection demo using a pretrained YOLO11 model and a laptop webcam. It draws bounding boxes around everyday objects and keeps a live count of each object type in view: the same idea as automated inventory verification.

## What it does

- Captures frames from the built-in camera with OpenCV
- Runs **YOLO11n** (Ultralytics), a small model pretrained on the COCO dataset (80 everyday object classes)
- Draws a bounding box, class label and confidence score for each detection
- Shows a live **count per object type** and the model's inference time per frame
- Filters out detections below 40% confidence

## Run it

Requires Python 3.9+ and a webcam.

```bash
python3 -m venv yolo-env
source yolo-env/bin/activate
pip install -r requirements.txt
python webcam_detect.py
```

Press **Q** in the video window to quit. On macOS, allow camera access for Terminal when prompted (System Settings → Privacy & Security → Camera).

## How it works

1. `cv2.VideoCapture(0)` reads frames from the webcam.
2. `YOLO("yolo11n.pt")` loads the pretrained model (weights download automatically on first run).
3. Each frame is passed to the model, which returns boxes, class IDs and confidence scores in a single pass.
4. `collections.Counter` tallies detections by class name for the on-screen counts.

## Observations

<!-- Fill this in after testing: what it detects well, where it fails
     (glare, partly hidden objects, unusual angles, low light), and how
     fast it runs on your machine. -->

## Next steps

- Fine-tune on a custom dataset (e.g., the AICook fridge-ingredient dataset) to detect items the pretrained model doesn't know
- Measure accuracy (precision / recall) against a hand-counted test set
- Compare the pretrained vs. fine-tuned model on the same photos
- Feed frames from AI camera glasses instead of a laptop webcam
- Send counts to an external system (e.g., an inventory or ERP API)

## Built with

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- [OpenCV](https://opencv.org/)
