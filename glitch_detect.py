#!/usr/bin/env python3
"""
Glitchy Ultra-Sensitive Real-Time Object Detection (Ultralytics ONLY)
====================================================================
Dependencies:
    pip install ultralytics opencv-python numpy

Characteristics:
    * Uses ONLY Ultralytics YOLO (v8 style) – no fallbacks, no other models
    * Ultra-low confidence threshold (default 0.05) for maximal flicker / recall
    * 60 Hz display loop (separate capture + inference threads)
    * Layered visual FX pipeline (neon trails, particles, kaleidoscope blend, scanlines, RGB channel shifts)
    * No temporal smoothing – deliberately jittery / glitch aesthetic 
    * Press 'q' to quit
"""

import cv2
import numpy as np
import threading
import time
import sys
import math
import random
from collections import deque

try:
    from ultralytics import YOLO
except Exception as e:
    print("[error] Ultralytics not installed or failed to import:", e)
    print("Install with: pip install ultralytics")
    sys.exit(1)

# ============================= CONFIG ========================================
# Detection Sensitivity: Lower = more sensitive, more detections (0.01-0.9)
# 0.05 = ultra-sensitive, 0.25 = balanced, 0.5 = conservative
CONFIDENCE_THRESHOLD = 0.04
DETECTION_INTERVAL = 0.001    # Seconds between detections (0.001=fast, 0.1=slow)
TARGET_FPS = 60               # Display refresh target
FRAME_WIDTH, FRAME_HEIGHT = 360, 360
ULTRA_MODEL = "yolov8n.pt"    # yolov8n.pt / yolov8s.pt / yolov8m.pt / etc.
ULTRA_IMAGE_SIZE = 384        # Inference resolution (square)
DEVICE = None                 # None = auto; or e.g. 0, 'cpu', 'cuda:0'
MIRROR_CAM = True             # Mirror camera horizontally

# Custom Color Palette (Hex format - Cool Tones)
COLOR_PALETTE_HEX = [
    "#FFFFFF",  # White
    "#E6F3FF",  # Brightest Blue
    "#CCE7FF",  # Very Bright Blue 
]

def hex_to_bgr(hex_color):
    hex_color = hex_color.lstrip('#')
    r, g, b = int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)
    return (b, g, r)

COLOR_PALETTE = [hex_to_bgr(c) for c in COLOR_PALETTE_HEX]

# FX toggles / parameters (tune to taste)
BOX_THICKNESS = 1             # Bounding box line thickness (1-5)
ENABLE_NEON_GLOW = True
ENABLE_TRAILS = False
ENABLE_COLOR_SHIFT = False
ENABLE_KALEIDOSCOPE = False
ENABLE_SCANLINES = False
ENABLE_GLITCH_BARS = True
ENABLE_GLITCH_TEXT = False

TRAIL_FADE_TIME = 1         # seconds for trails to dissipate
MAX_TRAILS = 50
COLOR_SHIFT_SPEED = 1.7       # Speed of color cycling
COLOR_SHIFT_AMOUNT = 9        # Max pixel shift amount
KALEIDOSCOPE_ALPHA = 0.28     # Kaleidoscope blend strength
SCANLINE_SPEED = 60           # Scanline animation speed
SCANLINE_SPACING = 8          # Pixels between scanlines
GLITCH_BAR_MAX = 1            # Max number of glitch bars
GLITCH_TEXT_SPEED = 3.2       # Text jitter speed

class FXState:
    def __init__(self):
        self.trails = deque()
        self.last_update = time.time()
        self.time = 0.0
        self.rng = random.Random()

    def color_for_label(self, label, conf=1.0):
        idx = abs(hash(label)) % len(COLOR_PALETTE)
        base_color = COLOR_PALETTE[idx]
        return base_color

    def process(self, frame, detections):
        now = time.time()
        dt = now - self.last_update
        if dt < 1e-3:
            dt = 1e-3
        self.last_update = now
        self.time += dt

        if ENABLE_TRAILS:
            self._update_trails(detections, dt)
            frame = self._render_trails(frame)
        if ENABLE_COLOR_SHIFT:
            frame = self._apply_color_shift(frame, len(detections))
        if ENABLE_KALEIDOSCOPE:
            frame = self._apply_kaleidoscope(frame)
        if ENABLE_SCANLINES:
            frame = self._apply_scanlines(frame)
        if ENABLE_GLITCH_BARS:
            frame = self._apply_glitch_bars(frame, len(detections))
        if ENABLE_GLITCH_TEXT:
            frame = self._apply_glitch_text(frame, len(detections))
        return frame

    def _update_trails(self, detections, dt):
        decay = dt / TRAIL_FADE_TIME if TRAIL_FADE_TIME > 0 else 1.0
        updated = deque()
        for trail in self.trails:
            trail['life'] -= decay
            if trail['life'] > 0:
                updated.append(trail)
        self.trails = updated
        for det in detections:
            x1, y1, x2, y2, label, conf = det
            color = self.color_for_label(label, conf)
            self.trails.append({
                'box': (x1, y1, x2, y2),
                'color': color,
                'life': 1.0
            })
        while len(self.trails) > MAX_TRAILS:
            self.trails.popleft()

    def _render_trails(self, frame):
        for trail in self.trails:
            life = max(0.0, min(1.0, trail['life']))
            x1, y1, x2, y2 = trail['box']
            color = trail['color']
            glow_scale = 0.35 + 0.65 * life
            color_scaled = tuple(int(c * glow_scale) for c in color)
            thickness = 1 + int(3 * life)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color_scaled, thickness, cv2.LINE_AA)
        return frame

    def _apply_color_shift(self, frame, count):
        shift = int(4 + COLOR_SHIFT_AMOUNT * math.sin(self.time * COLOR_SHIFT_SPEED + count * 0.6))
        if shift == 0:
            return frame
        b, g, r = cv2.split(frame)
        b = np.roll(b, shift, axis=0)
        g = np.roll(g, -shift // 2, axis=1)
        r = np.roll(r, shift // 3, axis=0)
        return cv2.merge((b, g, r))

    def _apply_kaleidoscope(self, frame):
        h, w = frame.shape[:2]
        half_h = h // 2
        half_w = w // 2
        if half_h == 0 or half_w == 0:
            return frame
        quad = frame[:half_h, :half_w]
        top_right = cv2.flip(quad, 1)
        bottom_left = cv2.flip(quad, 0)
        bottom_right = cv2.flip(top_right, 0)
        kaleido = frame.copy()
        kaleido[:half_h, :half_w] = quad
        kaleido[:half_h, half_w:] = top_right
        kaleido[half_h:, :half_w] = bottom_left
        kaleido[half_h:, half_w:] = bottom_right
        alpha = KALEIDOSCOPE_ALPHA + 0.18 * math.sin(self.time * 0.8)
        return cv2.addWeighted(frame, 1 - alpha, kaleido, alpha, 0)

    def _apply_scanlines(self, frame):
        h, w = frame.shape[:2]
        offset = int(self.time * SCANLINE_SPEED) % SCANLINE_SPACING
        pattern = ((np.arange(h) + offset) % SCANLINE_SPACING < 3).astype(np.float32)
        pattern = pattern[:, None, None]
        overlay = (frame.astype(np.float32) * (0.55 + 0.45 * pattern)).astype(np.uint8)
        return cv2.addWeighted(frame, 0.78, overlay, 0.22, 0)

    def _apply_glitch_bars(self, frame, count):
        if count == 0:
            return frame
        h, w = frame.shape[:2]
        bars = min(GLITCH_BAR_MAX, 1 + count)
        for _ in range(bars):
            y = self.rng.randint(0, h - 1)
            bar_height = self.rng.randint(2, max(3, h // 14))
            shift = self.rng.randint(-w // 16, w // 16)
            slice_end = min(h, y + bar_height)
            frame[y:slice_end] = np.roll(frame[y:slice_end], shift, axis=1)
        return frame

    def _apply_glitch_text(self, frame, count):
        text = f"{count:02d} OBJECTS"
        base_pos = (20, 55)
        phase = self.time * GLITCH_TEXT_SPEED
        jitter = int(6 * math.sin(phase))
        shadow_color = (0, 0, 0)
        color_idx = int(self.time * 2) % len(COLOR_PALETTE)
        neon_color = COLOR_PALETTE[color_idx]
        cv2.putText(frame, text, (base_pos[0] + jitter, base_pos[1] + jitter),
                    cv2.FONT_HERSHEY_PLAIN, 1, shadow_color, 4, cv2.LINE_AA)
        cv2.putText(frame, text, (base_pos[0] - jitter // 2, base_pos[1] - jitter // 2),
                    cv2.FONT_HERSHEY_PLAIN, 1, neon_color, 2, cv2.LINE_AA)
        return frame

# ======================== Shared State (thread-safe) ========================
latest_frame = None
latest_detections = []  # list of (x1,y1,x2,y2,label,conf)
frame_lock = threading.Lock()
det_lock = threading.Lock()
running = True

# =========================== Model Initialization ===========================
def load_model():
    print(f"[info] Loading Ultralytics model '{ULTRA_MODEL}' ...")
    model = YOLO(ULTRA_MODEL)
    if DEVICE is not None:
        try:
            model.to(DEVICE)
        except Exception as e:
            print(f"[warn] Could not move model to {DEVICE}: {e}")
    return model

# ============================== Detection ===================================
def detect_ultra(model, frame):
    try:
        results = model.predict(frame, imgsz=ULTRA_IMAGE_SIZE, conf=CONFIDENCE_THRESHOLD, verbose=False)
    except Exception:
        return []
    if not results:
        return []
    r = results[0]
    boxes_obj = getattr(r, 'boxes', None)
    if boxes_obj is None:
        return []
    try:
        xyxy = boxes_obj.xyxy.cpu().numpy()
        confs = boxes_obj.conf.cpu().numpy()
        clss = boxes_obj.cls.cpu().numpy().astype(int)
        names = getattr(model, 'names', {})
        dets = []
        for (x1, y1, x2, y2), c, cls in zip(xyxy, confs, clss):
            if c >= CONFIDENCE_THRESHOLD:
                label = names.get(cls, str(cls)) if isinstance(names, dict) else str(cls)
                dets.append((int(x1), int(y1), int(x2), int(y2), label, float(c)))
        return dets
    except Exception:
        return []

# ============================ Threads =======================================
def capture_loop(cap):
    global latest_frame, running
    while running:
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
        if MIRROR_CAM:
            frame = cv2.flip(frame, 1)
        with frame_lock:
            latest_frame = frame
        time.sleep(0.0005)

def inference_loop(model):
    global latest_detections, running
    while running:
        with frame_lock:
            frame_copy = None if latest_frame is None else latest_frame.copy()
        if frame_copy is not None:
            dets = detect_ultra(model, frame_copy)
            with det_lock:
                latest_detections = dets
        time.sleep(DETECTION_INTERVAL)

# ============================ Drawing =======================================
def draw(frame, detections, fps, fx_state):
    for (x1, y1, x2, y2, label, conf) in detections:
        h, w = frame.shape[:2]
        x1 = max(0, min(x1, w-1)); x2 = max(0, min(x2, w-1))
        y1 = max(0, min(y1, h-1)); y2 = max(0, min(y2, h-1))
        color = fx_state.color_for_label(label, conf) if fx_state else (
            hash(label) & 255, (hash(label) >> 8) & 255, (hash(label) >> 16) & 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, BOX_THICKNESS, cv2.LINE_AA)
        txt = f"{label} {conf*100:.1f}%"
        cv2.putText(frame, txt, (x1 + 4, max(16, y1 + 16)),
                    cv2.FONT_HERSHEY_PLAIN, 1, color, 1, cv2.LINE_AA)
    if fx_state:
        frame = fx_state.process(frame, detections)
    cv2.putText(frame, f"FPS {fps:.1f}", (8, 20), cv2.FONT_HERSHEY_PLAIN, 1, (255,255,255), 1, cv2.LINE_AA)
    return frame

# ============================== Main ========================================
def main():
    global running
    print("[info] Glitchy Ultralytics-only detector starting...")
    model = load_model()
    print("[info] Ultralytics model ready.")

    fx_state = FXState()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[error] Cannot open webcam.")
        sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, 30)

    t_cap = threading.Thread(target=capture_loop, args=(cap,), daemon=True)
    t_inf = threading.Thread(target=inference_loop, args=(model,), daemon=True)
    t_cap.start(); t_inf.start()

    frame_interval = 1.0 / TARGET_FPS
    last_time = time.time()
    frames = 0
    fps = 0.0
    fps_timer = time.time()

    try:
        while True:
            now = time.time()
            with frame_lock:
                frame = None if latest_frame is None else latest_frame.copy()
            with det_lock:
                dets = list(latest_detections)
            if frame is not None:
                frames += 1
                if now - fps_timer >= 1.0:
                    fps = frames / (now - fps_timer)
                    fps_timer = now
                    frames = 0
                frame = draw(frame, dets, fps, fx_state)
                cv2.imshow("Ultralytics Glitch", frame)
            if (cv2.waitKey(1) & 0xFF) == ord('q'):
                break
            sleep_rem = frame_interval - (time.time() - last_time)
            if sleep_rem > 0:
                time.sleep(sleep_rem)
            last_time = time.time()
    except KeyboardInterrupt:
        print("\n[info] Ctrl+C received.")
    finally:
        running = False
        time.sleep(0.2)
        cap.release()
        cv2.destroyAllWindows()
        print("[info] Shutdown complete.")

if __name__ == "__main__":
    main()
