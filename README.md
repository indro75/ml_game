# ml_game

Real-time **Fruit Slicer** and **Rhythm Lane Tapper** with finger tracking on a clean solid-color arena, plus a mobile-ready web version.

## Desktop App (Webcam Finger Tracking)

```bash
pip install -r requirements.txt
python fingerAndFaceRecog.py
```

- Renders a clean **solid color background** (`#141822`) focused purely on detecting your finger and slicing fruits (press **`B`** anytime to toggle the camera feed back on).
- **`M`**: Switch between `Fruit Slicer`, `Rhythm Lane Tapper`, and `Monitor` mode (full face recognition & entry logging).
- **`B`**: Toggle Solid Color Background vs. Camera Feed.
- **`Space`** *(or hold 5 fingers for ~1s)*: Start / Restart round.
- **`E`**: Enroll visible face (`faces/<Name>/`).
- **`A`**: Mute / Unmute sound effects.
- **`Q` / `Esc`**: Quit.

## Mobile Phone Version (`docs/index.html`)

### Option 1 — Play via Local Wi-Fi
```bash
python mobile_server.py
```
Open the printed `http://<your-PC-IP>:8000` URL on your phone browser (Touch Swipe works immediately at 60 FPS).

### Option 2 — GitHub Pages (Supports Phone Selfie-Camera Hand Tracking too!)
Enable **GitHub Pages** (`Settings -> Pages -> Deploy from branch: main / docs`) and open `https://indro75.github.io/ml_game/` on your phone. On HTTPS, tap **Touch** -> **Camera** to slice fruit by waving your finger in front of your phone's selfie camera!
