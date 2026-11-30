# ml_game

Real-time webcam **Fruit Slicer**, **Rhythm Lane Tapper**, **finger counter**, **face identity recognizer**, and **visitor entry logger** built with OpenCV (`YuNet` + `SFace`), MediaPipe (`HandLandmarker`), and synthesized audio (`sounddevice`).

## Setup

```bash
pip install -r requirements.txt
python fingerAndFaceRecog.py
```

The required models (`hand_landmarker.task`, `face_detection_yunet_2023mar.onnx`, and `face_recognition_sface_2021dec.onnx`) are included in the repository and also download automatically if missing.

## Game Modes & Features

- **Fruit Slicer** *(Default)*: Swipe your index fingertip across the screen to slice flying fruit and build combos while avoiding bombs.
- **Rhythm Lane Tapper**: Notes fall down 5 musical lanes (`1`–`5`). Raise `1` to `5` fingers matching a lane as its note hits the target line.
- **Monitor Mode**: Classic finger counter, face recognition, and entry log view.
- **Face Recognition Login & Leaderboards**: Enrolled players (`faces/<Name>.jpg` or `faces/<Name>/*.jpg`) are logged in automatically, with high scores saved per player in `logs/highscores.csv`.
- **Automatic Entry Logging**: Whenever anyone enters the camera view, their timestamp, name, confidence, finger count, and a face snapshot are saved to `logs/entries.csv` and `logs/faces/YYYY-MM-DD/`.

## Controls

- **`M`**: Cycle mode (`Fruit Slicer` -> `Rhythm Lane Tapper` -> `Monitor Only`)
- **`Space`** *(or hold 5 fingers for ~1s)*: Start / Restart the current game
- **`E`**: Enroll a visible face by typing their name directly in the webcam window and pressing **`Enter`** (**`Esc`** cancels)
- **`A`**: Mute / Unmute sound effects
- **`Q` / `Esc`**: Quit
