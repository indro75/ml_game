import math
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)
MODEL_PATH = (
    Path(__file__).with_name("hand_landmarker.task")
    if "__file__" in globals()
    else Path("hand_landmarker.task")
)

# (MCP, PIP, DIP, TIP) landmark indices for Index, Middle, Ring, Pinky
FINGER_JOINTS = (
    (5, 6, 7, 8),
    (9, 10, 11, 12),
    (13, 14, 15, 16),
    (17, 18, 19, 20),
)


def ensure_model(model_path: Path) -> Path:
    if not model_path.exists():
        print(f"Downloading model to {model_path}...")
        urllib.request.urlretrieve(MODEL_URL, model_path)
    return model_path


def pixel_dist(a, b, width: int, height: int) -> float:
    return math.hypot((a.x - b.x) * width, (a.y - b.y) * height)


def count_fingers(landmarks, width: int, height: int) -> int:
    """Count raised fingers (0-5) for one hand regardless of tilt or palm/back orientation."""
    wrist = landmarks[0]
    count = 0

    # Thumb: extended when tip (4) is farther from both pinky MCP (17) and wrist (0) than IP (3)
    thumb_ip = landmarks[3]
    thumb_tip = landmarks[4]
    pinky_mcp = landmarks[17]
    if (
        pixel_dist(thumb_tip, pinky_mcp, width, height)
        > pixel_dist(thumb_ip, pinky_mcp, width, height)
        and pixel_dist(thumb_tip, wrist, width, height)
        > pixel_dist(thumb_ip, wrist, width, height)
    ):
        count += 1

    # Index, middle, ring, pinky: extended when tip is farther from wrist than PIP and DIP
    for _, pip_id, dip_id, tip_id in FINGER_JOINTS:
        tip_to_wrist = pixel_dist(landmarks[tip_id], wrist, width, height)
        if (
            tip_to_wrist > pixel_dist(landmarks[pip_id], wrist, width, height)
            and tip_to_wrist > pixel_dist(landmarks[dip_id], wrist, width, height)
        ):
            count += 1

    return count


def main() -> None:
    model_path = ensure_model(MODEL_PATH)

    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode
    mp_drawing = mp.tasks.vision.drawing_utils
    mp_drawing_styles = mp.tasks.vision.drawing_styles
    hand_connections = mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=RunningMode.VIDEO,
        num_hands=2,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    last_ts_ms = -1

    try:
        with HandLandmarker.create_from_options(options) as landmarker:
            while cap.isOpened():
                ok, frame = cap.read()
                if not ok:
                    break

                frame = cv2.flip(frame, 1)  # Mirror for natural webcam view
                height, width, _ = frame.shape

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

                # VIDEO mode requires strictly increasing millisecond timestamps
                ts_ms = max(last_ts_ms + 1, int(time.monotonic() * 1000))
                last_ts_ms = ts_ms

                result = landmarker.detect_for_video(mp_image, ts_ms)

                total_fingers = 0
                if result.hand_landmarks:
                    for idx, hand_landmarks in enumerate(result.hand_landmarks):
                        mp_drawing.draw_landmarks(
                            image=frame,
                            landmark_list=hand_landmarks,
                            connections=hand_connections,
                            landmark_drawing_spec=mp_drawing_styles.get_default_hand_landmarks_style(),
                            connection_drawing_spec=mp_drawing_styles.get_default_hand_connections_style(),
                        )

                        fingers = count_fingers(hand_landmarks, width, height)
                        total_fingers += fingers

                        label = (
                            result.handedness[idx][0].category_name
                            if idx < len(result.handedness) and result.handedness[idx]
                            else "Hand"
                        )
                        wx = int(hand_landmarks[0].x * width)
                        wy = int(hand_landmarks[0].y * height)
                        cv2.putText(
                            frame,
                            f"{label}: {fingers}",
                            (max(10, wx - 40), max(30, wy + 30)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            (0, 255, 0),
                            2,
                            cv2.LINE_AA,
                        )

                cv2.putText(
                    frame,
                    f"Total Fingers: {total_fingers}",
                    (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2,
                    (255, 255, 255),
                    3,
                    cv2.LINE_AA,
                )

                cv2.imshow("Finger Counter (press Q or Esc to quit)", frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()