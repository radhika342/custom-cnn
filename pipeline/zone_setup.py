import cv2
import numpy as np
import json

zone_points = []


def mouse_callback(event, x, y, flags, param):
    global zone_points
    if event == cv2.EVENT_LBUTTONDOWN:
        zone_points.append((x, y))
        print(
            f"  Point added: ({x}, {y})  —  total points: {len(zone_points)}")


def draw_zone_on_frame(frame, points, done=False):
    overlay = frame.copy()
    if len(points) >= 3:
        pts = np.array(points, dtype=np.int32)
        cv2.fillPoly(overlay, [pts], (0, 255, 0))
        cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)
        color = (0, 200, 0) if done else (0, 255, 0)
        cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=2)
    for i, pt in enumerate(points):
        cv2.circle(frame, pt, 6, (0, 0, 255), -1)
        cv2.putText(frame, str(i+1), (pt[0]+8, pt[1]-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    if len(points) > 1:
        for i in range(len(points)-1):
            cv2.line(frame, points[i], points[i+1], (0, 255, 0), 1)
        if not done and len(points) >= 3:
            cv2.line(frame, points[-1], points[0], (0, 255, 0), 1)
    return frame


VIDEO_PATH = "pipeline/input_video.mp4"
cap = cv2.VideoCapture(VIDEO_PATH)
ret, first_frame = cap.read()
cap.release()

if not ret:
    print("ERROR: Could not read first frame. Check VIDEO_PATH.")
    exit()

h, w = first_frame.shape[:2]
print(f"\nVideo resolution: {w}x{h}")
print("=" * 50)
print("INSTRUCTIONS:")
print("  Left-click  →  add a zone corner point")
print("  U           →  undo last point")
print("  Q / Enter   →  confirm zone and save")
print("  R           →  reset all points")
print("=" * 50)

cv2.namedWindow("Define Restricted Zone", cv2.WINDOW_NORMAL)
cv2.setMouseCallback("Define Restricted Zone", mouse_callback)

while True:
    display = first_frame.copy()
    display = draw_zone_on_frame(display, zone_points)

    instructions = [
        "Click to place zone corners",
        "U = undo | R = reset | Q/Enter = confirm"
    ]
    for i, txt in enumerate(instructions):
        cv2.putText(display, txt, (10, 25 + i*22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(display, txt, (10, 25 + i*22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)

    pt_count_txt = f"Points placed: {len(zone_points)}  (need at least 3)"
    cv2.putText(display, pt_count_txt, (10, h-15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    cv2.putText(display, pt_count_txt, (10, h-15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 0), 1)

    cv2.imshow("Define Restricted Zone", display)
    key = cv2.waitKey(20) & 0xFF

    if key == ord('u') and zone_points:
        removed = zone_points.pop()
        print(f"  Undo: removed point {removed}")
    elif key == ord('r'):
        zone_points = []
        print("  Reset: all points cleared")
    elif (key == ord('q') or key == 13) and len(zone_points) >= 3:
        confirm = first_frame.copy()
        confirm = draw_zone_on_frame(confirm, zone_points, done=True)
        cv2.putText(confirm, "Zone confirmed. Saving...", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("Define Restricted Zone", confirm)
        cv2.waitKey(1500)
        break
    elif (key == ord('q') or key == 13) and len(zone_points) < 3:
        print("  Need at least 3 points to define a zone")

cv2.destroyAllWindows()

zone_data = {"points": zone_points, "video_size": [w, h]}
with open("pipeline/zone.json", "w") as f:
    json.dump(zone_data, f)

print(f"\nZone saved to pipeline/zone.json")
print(f"Points: {zone_points}")
