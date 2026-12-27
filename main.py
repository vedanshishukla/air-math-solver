# Setup:  pip install -U streamlit google-genai cvzone mediapipe==0.10.21 opencv-python
# Key:    export GEMINI_API_KEY="your-key"     (Windows: set GEMINI_API_KEY=your-key)
# Run:    python3 -m streamlit run main.py
import os
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import streamlit as st
from cvzone.HandTrackingModule import HandDetector
from google import genai
from PIL import Image

MODEL = "gemini-3.5-flash-lite"
DRAW, CLEAR, SOLVE = (0, 1, 0, 0, 0), (1, 0, 0, 0, 0), (1, 1, 1, 1, 0)
HOLD_SECONDS = 0.8          # how long to hold Clear / Solve
CHALK = (120, 230, 255)     # BGR, yellow chalk
PROMPT = """This is math written in the air with a fingertip, so lines are shaky and may
have small stray strokes. Ignore stray marks and infer the most likely expression.
A trailing = means: evaluate it.
First line: the expression as you read it. Then solve in short steps and bold the answer.
Use $...$ for math. Only if it is impossible to guess, reply: Please write more clearly."""

st.set_page_config(page_title="Air Math", page_icon="✍️", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Kalam:wght@700&family=Nunito:wght@400;700&display=swap');
.stApp {background:#173a30; color:#f2f1e8; font-family:'Nunito',sans-serif;}
[data-testid="stSidebar"] {background:#102b23;}
h1,h2,h3 {font-family:'Kalam',cursive !important; color:#f2f1e8 !important;}
.stApp p, .stApp li, .stApp label {color:#f2f1e8;}
[data-testid="stImage"] img {border:10px solid #8a6240; border-radius:6px;}
.stButton button {background:#ffe678; border:0;}
.stButton button p {color:#173a30; font-weight:700;}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def load_resources():
    key = os.getenv("GEMINI_API_KEY")
    client = genai.Client(api_key=key, http_options={"timeout": 60000}) if key else None
    detector = HandDetector(maxHands=1, modelComplexity=1,
                            detectionCon=0.75, minTrackCon=0.7)
    return client, detector, ThreadPoolExecutor(max_workers=1)


def fingers_up(lm):
    """Works for either hand and tolerates a tilted hand."""
    p = np.array(lm, dtype=float)[:, :2]
    dist = lambda a, b: np.linalg.norm(p[a] - p[b])
    thumb = dist(4, 17) > dist(3, 17) * 1.15 and dist(4, 5) > dist(5, 17) * 0.6
    others = [dist(tip, 0) > dist(tip - 2, 0) * 1.15 for tip in (8, 12, 16, 20)]
    return tuple(int(v) for v in [thumb, *others])


def smooth(prev, new):
    """Steady when slow, responsive when fast."""
    alpha = float(np.clip(np.linalg.norm(new - prev) / 60, 0.25, 0.85))
    return alpha * new + (1 - alpha) * prev


def prepare(canvas):
    """Crop to the writing and make it dark ink on white for the model."""
    points = cv2.findNonZero(canvas)
    if points is None:
        return None
    x, y, w, h = cv2.boundingRect(points)
    crop = cv2.copyMakeBorder(canvas[y:y + h, x:x + w], 40, 40, 40, 40,
                              cv2.BORDER_CONSTANT, value=0)
    return Image.fromarray(255 - crop)


def ask_gemini(client, image):
    return client.models.generate_content(model=MODEL, contents=[PROMPT, image]).text


client, detector, pool = load_resources()
state = st.session_state
for name, value in {"canvas": None, "answer": "", "job": None}.items():
    state.setdefault(name, value)

with st.sidebar:
    st.header("Gestures")
    st.markdown("""☝️ **Index finger**: draw

👍 **Thumb, held**: clear the board

🖖 **All but little finger, held**: solve

✊ **Fist**: lift the chalk""")
    camera_id = st.number_input("Camera", 0, 5, 0)
    thickness = st.slider("Chalk thickness", 6, 24, 12)

st.title("Write in the air. Get it solved.")
board, side = st.columns([3, 2], gap="large")
with board:
    run = st.toggle("Camera on", value=True)
    frame_slot = st.empty()
    status = st.empty()
with side:
    st.subheader("Answer")
    if st.button("Clear board and answer"):
        state.canvas, state.answer, state.job = None, "", None
    answer_slot = st.empty()

answer_slot.markdown(state.answer or "Write an equation, then hold the solve gesture.")

if client is None:
    st.error("Set the GEMINI_API_KEY environment variable, then restart the app.")
    st.stop()
if not run:
    st.stop()

cap = cv2.VideoCapture(int(camera_id))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
history = deque(maxlen=5)
view = None
pen, since, current, fired = None, time.time(), None, False

try:
    while True:
        if state.job:
            if not state.job.done():
                base = view if view is not None else np.zeros((720, 1280, 3), np.uint8)
                screen = cv2.convertScaleAbs(base, alpha=0.35)   # dim the frozen picture
                h, w = screen.shape[:2]
                angle = int(time.time() * 360) % 360             # makes it spin
                cv2.ellipse(screen, (w // 2, h // 2), (60, 60), angle, 0, 270,
                            CHALK, 10, cv2.LINE_AA)
                cv2.putText(screen, "Solving...", (w // 2 - 110, h // 2 + 130),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3, cv2.LINE_AA)
                frame_slot.image(screen, channels="BGR", width="stretch")
                status.markdown("**Solving, please wait...**")
                time.sleep(0.05)
                continue

            try:
                state.answer = state.job.result()
            except Exception as error:
                state.answer = f"Could not solve it: {error}"
            state.job = None
            answer_slot.markdown(state.answer)

        ok, img = cap.read()
        if not ok:
            status.error("No camera image. Close other apps using it or pick another camera.")
            break
        img = cv2.flip(img, 1)
        if state.canvas is None or state.canvas.shape != img.shape[:2]:
            state.canvas = np.zeros(img.shape[:2], np.uint8)

        hands, _ = detector.findHands(img, draw=False, flipType=True)
        gesture, tip = None, None
        if hands:
            lm = hands[0]["lmList"]
            history.append(fingers_up(lm))
            gesture = Counter(history).most_common(1)[0][0]
            tip = np.array(lm[8][:2], dtype=float)
        else:
            history.clear()

        if gesture != current:
            current, since, fired = gesture, time.time(), False
        held = min((time.time() - since) / HOLD_SECONDS, 1.0)
        message = "Show your hand" if gesture is None else "Ready"

        if gesture == DRAW and time.time() - since > 0.15:
            new = tip if pen is None else smooth(pen, tip)
            start = new if pen is None else pen
            cv2.line(state.canvas, tuple(start.astype(int)), tuple(new.astype(int)),
                     255, thickness, cv2.LINE_AA)
            pen, message = new, "Drawing"
        else:
            pen = None

        if gesture in (CLEAR, SOLVE) and not fired:
            message = "Hold to clear" if gesture == CLEAR else "Hold to solve"
            if held >= 1.0:
                fired = True
                if gesture == CLEAR:
                    state.canvas[:] = 0
                elif state.job is None:
                    image = prepare(state.canvas)
                    if image:
                        state.job = pool.submit(ask_gemini, client, image)
                    else:
                        state.answer = "The board is empty. Draw something first."
                        answer_slot.markdown(state.answer)

        view = cv2.convertScaleAbs(img, alpha=0.75)
        view[state.canvas > 0] = CHALK
        if tip is not None:
            cv2.circle(view, tuple(tip.astype(int)), 14, (255, 255, 255), 2)
            if gesture in (CLEAR, SOLVE) and not fired:
                cv2.ellipse(view, tuple(tip.astype(int)), (28, 28), -90, 0,
                            int(360 * held), CHALK, 5)

        frame_slot.image(view, channels="BGR", width="stretch")
        status.markdown(f"**{message}**")
finally:
    cap.release()