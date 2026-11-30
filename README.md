# ml_game

Real-time camera-controlled **Fruit Slicer** and **Rhythm Lane Tapper** rendered on a clean solid-color background, with desktop Python and mobile browser support.

## Desktop App (Webcam Finger Tracking)

```bash
pip install -r requirements.txt
python fingerAndFaceRecog.py
```

- Uses a **solid color background** (`#141822`) showing your detected finger silhouette, blade trail, and falling fruits/notes.
- **`M`**: Switch between `Fruit Slicer`, `Rhythm Lane Tapper`, and `Monitor` mode (face recognition & entry logging).
- **`B`**: Toggle Solid Color Background vs. Camera Feed.
- **`Space`** *(or hold 5 fingers)*: Start / Restart round.
- **`E`**: Enroll visible face (`faces/<Name>/`).
- **`A`**: Mute / Unmute sound effects.
- **`Q` / `Esc`**: Quit.

## Mobile Phone Version (`docs/index.html`)

Mobile browsers require **HTTPS** for front-camera finger detection:

1. **GitHub Pages (Recommended)**:
   Enable **GitHub Pages** in repository settings (**Settings -> Pages -> Deploy from branch: `main` / `/docs`**) and open `https://indro75.github.io/ml_game/` on your phone.
2. **Local Testing on PC**:
   ```bash
   python mobile_server.py
   ```
   Open `http://localhost:8000` on your PC browser (browsers allow camera access on `localhost`).
