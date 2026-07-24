from alert import AlertSystem
from model.micronet import MicroNet
import os
import sys
import time
import json
import cv2
import torch
import numpy as np
from torchvision import transforms
from PIL import Image
import psutil

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "pipeline"))


VIDEO_PATH = os.path.join(PROJECT_ROOT, "pipeline", "input_video.mp4")
OUTPUT_PATH = os.path.join(PROJECT_ROOT, "pipeline", "output_demo.mp4")
ZONE_PATH = os.path.join(PROJECT_ROOT, "pipeline", "zone.json")

CLASSES = ["animal", "human", "vehicle"]
COLORS = {
    "animal": (0, 165, 255),
    "human": (0, 0, 255),
    "vehicle": (255, 165, 0),
    "unknown": (128, 128, 128)
}

CNN_CONF_THRESH = 0.60
MIN_CNN_AREA = 2000
MAX_ASPECT_RATIO = 2.5
ALERT_CLASS = "human"
DEVICE = torch.device("cpu")

with open(ZONE_PATH) as f:
    zone_data = json.load(f)
zone_points = [tuple(p) for p in zone_data["points"]]
zone_np = np.array(zone_points, dtype=np.int32)
print(f"Zone loaded — {len(zone_points)} points")


def in_zone(point):
    """Check if a point (foot position) is inside the restricted zone."""
    return cv2.pointPolygonTest(zone_np, point, False) >= 0


def draw_zone(frame, alert_active):
    overlay = frame.copy()
    color = (0, 0, 255) if alert_active else (0, 255, 0)
    cv2.fillPoly(overlay, [zone_np], color)
    cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)
    cv2.polylines(frame, [zone_np], isClosed=True, color=color, thickness=2)
    label = " INTRUDER IN ZONE " if alert_active else "RESTRICTED ZONE"
    cv2.putText(frame, label,
                (zone_points[0][0], zone_points[0][1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


class FrameDiffDetector:
    def __init__(self, threshold=15, min_area=300):
        self.prev_frame = None
        self.threshold = threshold
        self.min_area = min_area
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (35, 35))

    def detect(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (11, 11), 0)
        if self.prev_frame is None:
            self.prev_frame = gray
            return False, [], np.zeros_like(gray)
        diff = cv2.absdiff(self.prev_frame, gray)
        self.prev_frame = gray
        _, thresh = cv2.threshold(diff, self.threshold, 255, cv2.THRESH_BINARY)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN,  self.kernel)
        thresh = cv2.dilate(thresh, self.kernel, iterations=4)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, self.close_kernel)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for c in contours:
            if cv2.contourArea(c) > self.min_area:
                x, y, w, h = cv2.boundingRect(c)
                boxes.append((x, y, x+w, y+h))
        return len(boxes) > 0, boxes, thresh

    def reset(self):
        self.prev_frame = None


# Load MicroNet
model = MicroNet(num_classes=3)
model.load_state_dict(torch.load(
    os.path.join(PROJECT_ROOT, "weights", "micronet_best.pth"),
    map_location=DEVICE
))
model.eval()
print("MicroNet loaded.")

preprocess = transforms.Compose([
    transforms.Resize((96, 96)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# CNN inference


def classify_crop(frame, x1, y1, x2, y2):
    fh, fw = frame.shape[:2]
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(fw, x2)
    y2 = min(fh, y2)

    crop_w = x2 - x1
    crop_h = y2 - y1

    if crop_h > 0 and (crop_w / crop_h) > MAX_ASPECT_RATIO:
        return "vehicle", 1.0

    if crop_w * crop_h < MIN_CNN_AREA:
        return "unknown", 0.0

    crop = frame[y1:y2, x1:x2]
    crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(crop)
    tensor = preprocess(pil).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]

    conf, idx = probs.max(0)
    conf = conf.item()

    if conf < CNN_CONF_THRESH:
        return "unknown", conf
    return CLASSES[idx], conf

# Drawing


def draw_box(frame, x1, y1, x2, y2, label, conf, is_intruder=False):
    color = COLORS.get(label, COLORS["unknown"])
    thickness = 3 if is_intruder else 2
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    text = f"{label} {conf:.0%}" if label != "unknown" else "unknown"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
    cv2.putText(frame, text, (x1 + 2, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    # Draw foot point
    foot = (int((x1 + x2) / 2), y2)
    cv2.circle(frame, foot, 5, color, -1)


def draw_alert_banner(frame, intruder_count, alert_count):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 55), (0, 0, 180), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)
    cv2.putText(frame,
                f"  INTRUDER DETECTED — {intruder_count} person(s) in zone  |  Alert #{alert_count}",
                (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)


def draw_stats(frame, fps, cpu, n_motion, n_intruders, alert_count):
    lines = [
        f"FPS: {fps:.1f}",
        f"CPU: {cpu:.1f}%",
        f"Motion boxes : {n_motion}",
        f"Intruders    : {n_intruders}",
        f"Total alerts : {alert_count}",
    ]
    for i, line in enumerate(lines):
        cv2.putText(frame, line, (10, 75 + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                    (200, 200, 200), 1, cv2.LINE_AA)


alert_system = AlertSystem(cooldown=3)


def run(video_path, output_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"ERROR: Cannot open {video_path}")
        return

    fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    writer = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"avc1"),
        fps, (fw, fh)
    )

    print(f"Video  : {fw}×{fh} @ {fps:.1f}fps | {total_frames} frames")
    print(f"Output : {output_path}\n")

    detector = FrameDiffDetector(threshold=15, min_area=300)
    human_consecutive_count = 0
    CONSECUTIVE_THRESH = 5
    frame_idx = 0
    proc_start = time.time()
    process = psutil.Process(os.getpid())

    stats = {
        "frames_with_motion": 0,
        "cnn_calls": 0,
        "human_alerts": 0,
        "total_infer_ms": 0.0,
    }

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        timestamp = time.strftime('%Y-%m-%d %H:%M:%S')
        motion, boxes, _ = detector.detect(frame)

        intruders_this_frame = 0
        humans_in_frame = []

        if motion:
            stats["frames_with_motion"] += 1

            for (x1, y1, x2, y2) in boxes:
                t0 = time.perf_counter()
                label, conf = classify_crop(frame, x1, y1, x2, y2)
                infer_ms = (time.perf_counter() - t0) * 1000

                if label != "unknown":
                    stats["cnn_calls"] += 1
                    stats["total_infer_ms"] += infer_ms

                # Zone check
                foot = (int((x1 + x2) / 2), y2)
                in_zone_now = (label == ALERT_CLASS and in_zone(foot))

                if in_zone_now:
                    human_consecutive_count += 1
                else:
                    human_consecutive_count = 0

                is_intruder = (in_zone_now and
                               human_consecutive_count >= CONSECUTIVE_THRESH)

                if is_intruder:
                    intruders_this_frame += 1
                    stats["human_alerts"] += 1
                    humans_in_frame.append((x1, y1, x2, y2, label, conf, True))
                elif label != "unknown":
                    humans_in_frame.append(
                        (x1, y1, x2, y2, label, conf, False))

        draw_zone(frame, intruders_this_frame > 0)

        for (x1, y1, x2, y2, label, conf, is_intr) in humans_in_frame:
            draw_box(frame, x1, y1, x2, y2, label, conf, is_intruder=is_intr)

        if intruders_this_frame > 0:
            draw_alert_banner(frame, intruders_this_frame,
                              alert_system.alert_count + 1)

        elapsed = time.time() - proc_start
        cur_fps = frame_idx / elapsed if elapsed > 0 else 0
        cpu_pct = process.cpu_percent(interval=None)
        draw_stats(frame, cur_fps, cpu_pct,
                   len(boxes) if motion else 0,
                   intruders_this_frame,
                   alert_system.alert_count)

        cv2.putText(frame, f"Frame {frame_idx}/{total_frames}",
                    (fw - 200, fh - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

        alert_system.check(intruders_this_frame, frame, timestamp)

        writer.write(frame)

        if frame_idx % 100 == 0:
            pct = frame_idx / total_frames * 100
            avg_inf = (stats["total_infer_ms"] / stats["cnn_calls"]
                       if stats["cnn_calls"] else 0)
            print(f"  [{pct:5.1f}%] frame {frame_idx}/{total_frames}"
                  f" | motion={stats['frames_with_motion']}"
                  f" | cnn_calls={stats['cnn_calls']}"
                  f" | intruders={stats['human_alerts']}"
                  f" | alerts_sent={alert_system.alert_count}"
                  f" | avg_infer={avg_inf:.2f}ms")

    cap.release()
    writer.release()

    avg_infer = (stats["total_infer_ms"] / stats["cnn_calls"]
                 if stats["cnn_calls"] else 0)
    total_time = time.time() - proc_start
    motion_pct = stats["frames_with_motion"] / frame_idx * 100

    print(f"\nPipeline complete ")
    print(f"  Total frames processed  : {frame_idx}")
    print(
        f"  Frames with motion      : {stats['frames_with_motion']} ({motion_pct:.1f}%)")
    print(f"  CNN calls made          : {stats['cnn_calls']}")
    print(f"  CNN calls / frame       : {stats['cnn_calls']/frame_idx:.2f}")
    print(f"  Zone intrusion events   : {stats['human_alerts']}")
    print(f"  Email alerts sent       : {alert_system.alert_count}")
    print(f"  Avg CNN infer time      : {avg_infer:.2f} ms/crop")
    print(f"  Total processing time   : {total_time:.1f}s")
    print(f"\n  Output saved to: {output_path}")


if __name__ == "__main__":
    run(VIDEO_PATH, OUTPUT_PATH)
