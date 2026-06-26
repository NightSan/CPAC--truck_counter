from ultralytics import YOLO
from collections import deque
from datetime import datetime, timezone
import cv2
import numpy as np
import threading
import requests

# ==========================================
# API Configuration
# ==========================================

API_URL       = "https://cpaciot.cipcloud.net/iot-service/api/v1/camera-events"
API_KEY       = "camera-event-secret-token-2026"
CAMERA_ID     = "CAM-ZONE-B"
SERIAL_NUMBER = "CPAC-CAM-1030"
CAMERA_MODEL  = "Hikvision-DS-2CD2087G2"

# ==========================================
# Model & Video
# ==========================================

MODEL_PATH    = "runs/detect/concretemix_v9/weights/best.pt"
CAMERA_SOURCE = "4253CCC96C4C1915_2026-06-22T00-25-01-166Z.webm"

# ==========================================
# ROI Points
# ==========================================

roi_points = np.array([
    [94,  58],
    [231, 52],
    [219, 103],
    [418, 113],
    [420, 126],
    [449, 125],
    [460, 169],
    [576, 182],
    [639, 277],
    [639, 338],
    [619, 311],
    [520, 340],
    [487, 357],
    [144, 359],
    [138, 359],
    [117, 305],
    [61,  213],
    [113, 156],
    [94,  149],
], np.int32)

# ==========================================
# Tracking Config
# ==========================================

BUFFER_SIZE    = 10
CONFIRM_FRAMES = 3
MIN_BOX_AREA   = 3500

# ==========================================
# API Helper
# ==========================================

def send_api_event(frame, truck_count: int):
    """ส่ง have_truck_waiting พร้อมรูปไปยัง API (background thread)"""
    frame_copy = frame.copy()

    def _post():
        try:
            now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            headers = {"Authorization": f"Bearer {API_KEY}"}
            data = {
                "camera_id":     CAMERA_ID,
                "serial_number": SERIAL_NUMBER,
                "model":         CAMERA_MODEL,
                "event":         "have_truck_waiting",
                "event_at":      now_iso,
            }
            ok, buf = cv2.imencode(".jpg", frame_copy, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not ok:
                print("[API] ❌ encode frame ไม่ได้")
                return
            files = {"image": ("snapshot.jpg", buf.tobytes(), "image/jpeg")}
            resp  = requests.post(API_URL, headers=headers, data=data, files=files, timeout=10)
            msg   = resp.json().get("message", "")
            print(f"[API] have_truck_waiting (trucks={truck_count}) → {resp.status_code} {msg}")
        except Exception as e:
            print(f"[API] ❌ {e}")

    threading.Thread(target=_post, daemon=True).start()

# ==========================================
# Main
# ==========================================

if __name__ == "__main__":
    model = YOLO(MODEL_PATH)
    cap   = cv2.VideoCapture(CAMERA_SOURCE)

    print(f"[API] {API_URL}")

    count_buffer      = deque(maxlen=BUFFER_SIZE)
    confirmed_ids     = {}   # track_id → consecutive frames inside ROI
    prev_in_roi       = set()
    prev_stable_count = 0
    DEBUG_MODE        = False

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # --- YOLO Tracking ---
        results = model.track(
            frame,
            conf=0.35,
            iou=0.45,
            imgsz=1280,
            device="cpu",
            persist=True,
            tracker="botsort.yaml",
            verbose=False,
        )[0]

        current_count = 0
        active_ids    = set()

        # --- Draw ROI ---
        overlay = frame.copy()
        cv2.fillPoly(overlay, [roi_points], (0, 0, 60))
        frame = cv2.addWeighted(frame, 0.85, overlay, 0.15, 0)
        cv2.polylines(frame, [roi_points], isClosed=True, color=(0, 0, 255), thickness=2)

        # --- Process Detections ---
        boxes = results.boxes
        if boxes is not None and len(boxes) > 0:
            track_ids = (
                boxes.id.int().cpu().tolist()
                if boxes.id is not None
                else list(range(len(boxes)))
            )

            for box, t_id in zip(boxes, track_ids):
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx        = (x1 + x2) // 2
                cy        = (y1 + y2) // 2
                conf_val  = float(box.conf[0])

                # Debug: แสดงทุก box (สีเหลือง)
                if DEBUG_MODE:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 1)
                    cv2.putText(
                        frame, f"id:{t_id} {conf_val:.2f} sz:{(x2-x1)*(y2-y1)}",
                        (x1, y2 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1,
                    )

                # กรองกล่องเล็ก
                if (x2 - x1) * (y2 - y1) < MIN_BOX_AREA:
                    continue

                # กรองนอก ROI
                if cv2.pointPolygonTest(roi_points, (cx, cy), False) < 0:
                    continue

                # ถ้า ID กลับเข้ามาใหม่ → reset confirm
                if t_id not in prev_in_roi and confirmed_ids.get(t_id, 0) > 0:
                    confirmed_ids[t_id] = 0

                confirmed_ids[t_id] = confirmed_ids.get(t_id, 0) + 1
                active_ids.add(t_id)

                if confirmed_ids[t_id] >= CONFIRM_FRAMES:
                    current_count += 1
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), 2)
                    cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)
                    cv2.putText(
                        frame, f"ID:{t_id} {conf_val:.2f}",
                        (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2,
                    )

            # ลด counter ของ ID ที่หายไป
            for lid in set(confirmed_ids.keys()) - active_ids:
                confirmed_ids[lid] = max(0, confirmed_ids[lid] - 1)
                if confirmed_ids[lid] == 0:
                    confirmed_ids.pop(lid)

            prev_in_roi = active_ids.copy()

        # --- Smoothing ---
        count_buffer.append(current_count)
        stable_count = max(count_buffer) if count_buffer else 0

        # --- API: ส่งเมื่อจำนวนรถเปลี่ยน ---
        if stable_count != prev_stable_count:
            if stable_count > 0:
                print(f"[EVENT] have_truck_waiting — trucks in zone: {stable_count}")
                send_api_event(frame, stable_count)
            else:
                print("[EVENT] ลานว่าง — ไม่ส่ง API")
            prev_stable_count = stable_count

        # --- Draw UI ---
        h = frame.shape[0]
        cv2.putText(frame, f"Trucks: {stable_count}",
                    (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)
        cv2.putText(frame, f"(raw:{current_count})",
                    (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
        cv2.putText(frame, f"API: have_truck_waiting | last={prev_stable_count} trucks",
                    (5, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 255, 180), 1)

        cv2.imshow("Truck Counter", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):
            cv2.imwrite("roi_debug.jpg", frame)
            print("[Saved] roi_debug.jpg")
        elif key == ord("d"):
            DEBUG_MODE = not DEBUG_MODE
            print(f"[Debug] {'ON' if DEBUG_MODE else 'OFF'}")

    cap.release()
    cv2.destroyAllWindows()
