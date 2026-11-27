# ml_game

Real-time webcam **finger counter** and **face identity recognizer** built with OpenCV (`YuNet` + `SFace`) and MediaPipe (`HandLandmarker`).

## Setup

```bash
pip install -r requirements.txt
python finger_counter.py
```

The required models (`hand_landmarker.task`, `face_detection_yunet_2023mar.onnx`, and `face_recognition_sface_2021dec.onnx`) are downloaded automatically on first run.

## Controls & Face Enrollment

- **`E`**: Enroll the currently detected face by typing a name right in the video window and pressing **`Enter`** (press **`Esc`** to cancel).
- **`faces/` folder**: You can also drop reference photos directly into `faces/<Name>.jpg` (or `faces/<Name>/*.jpg`) before running.
- **`Q` / `Esc`**: Quit.
