# ml_game

Real-time webcam **finger counter**, **face identity recognizer**, and **visitor entry logger** built with OpenCV (`YuNet` + `SFace`) and MediaPipe (`HandLandmarker`).

## Setup

```bash
pip install -r requirements.txt
python fingerAndFaceRecog.py
```

The required models (`hand_landmarker.task`, `face_detection_yunet_2023mar.onnx`, and `face_recognition_sface_2021dec.onnx`) are included in the repository and also download automatically if missing.

## Features & Controls

- **Finger Counting**: Detects up to 2 hands and counts raised fingers regardless of hand tilt or palm/back orientation.
- **Face Recognition**: Identifies enrolled people from `faces/` (`faces/<Name>.jpg` or `faces/<Name>/*.jpg`).
- **Automatic Entry Logging**: Whenever someone enters the camera view (recognized or `Unknown`), their timestamp, name, confidence, finger count, and a face snapshot are automatically logged to `logs/entries.csv` and `logs/faces/YYYY-MM-DD/`. Re-entries are logged again after 10 seconds of absence.
- **`E`**: Enroll a visible face by typing their name directly in the webcam window and pressing **`Enter`** (**`Esc`** cancels).
- **`Q` / `Esc`**: Quit.
