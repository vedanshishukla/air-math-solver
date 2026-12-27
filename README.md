# ✍️ Air Math: AI Math Gesture Solver

Write a math problem in the air with your finger and get a step-by-step solution.

## Description
Air Math turns your webcam into a touch-free blackboard. It tracks your hand, draws what your index finger traces, and sends the drawing to Google Gemini, which reads the expression and solves it. No pen, touchscreen or keyboard is needed for writing.

## Use cases
- **Classrooms:** a teacher can demonstrate problems from a distance.
- **Self-study:** students can check an answer and see the steps.
- **Touch-free settings:** useful at kiosks, exhibitions and science fairs.
- **Accessibility:** an option for people who find a pen or mouse hard to use.
- **Learning computer vision:** a small project combining hand tracking with generative AI.

## Features
- Real-time hand tracking and gesture control
- Smoothed strokes and hold-to-confirm gestures
- Loading spinner while solving
- Chalkboard-style interface

## How it works
1. OpenCV captures the webcam video.
2. CVZone and MediaPipe find the hand landmarks.
3. Your finger's path is drawn on a virtual board.
4. The cropped drawing is sent to Gemini.
5. Streamlit shows the solution.

## Gestures
| Gesture | Action |
|---|---|
| Index finger | Draw |
| Thumb (hold) | Clear the board |
| All fingers except little finger (hold) | Solve |
| Fist | Stop drawing |

## Tech stack
Python, Streamlit, OpenCV, CVZone, MediaPipe, NumPy, Pillow, Google Gemini API

## Installation
You need Python 3.9 to 3.12, a webcam, internet and a [Gemini API key](https://aistudio.google.com/apikey).

```bash
pip install -r requirements.txt
export GEMINI_API_KEY="your-key"    # PowerShell: $env:GEMINI_API_KEY="your-key"
python3 -m streamlit run main.py
```

## Tips for accuracy
- Keep your hand well lit, about 40 to 80 cm from the camera.
- Write large and leave space between symbols.
- Make a fist before moving to the next symbol.

## Limitations
- Messy writing may be misread, and AI answers can be wrong, so verify them.
- Runs locally, because it uses the webcam of the computer running the app.
- Your drawing is sent to Google's API for solving.

## Future improvements
- Undo and eraser gestures
- History of solved problems
- Graph plotting for equations
