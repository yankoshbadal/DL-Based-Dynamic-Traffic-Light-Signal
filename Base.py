import cv2
import numpy as np
from ultralytics import YOLO
from collections import defaultdict
import matplotlib.pyplot as plt
import json
import time

# ------------------ CONFIG ------------------
video_paths = [
    r'C:\Storage\Semester Project\Dynamic Traffic\video1.mp4',
    r'C:\Storage\Semester Project\Dynamic Traffic\video2.mp4',
    r'C:\Storage\Semester Project\Dynamic Traffic\video3.mp4',
    r'C:\Storage\Semester Project\Dynamic Traffic\video4.mp4'
]
video_names = ["video1.mp4", "video2.mp4", "video3.mp4", "video4.mp4"]
model_path = r'C:\Storage\Semester Project\Dynamic Traffic\yolov8n.pt'
confidence_threshold = 0.35
COCO_VEHICLE_CLASSES = {'car', 'bus', 'truck', 'motorcycle', 'bicycle'}
COCO_CLASS_NAMES = [
    'person','bicycle','car','motorcycle','airplane','bus','train','truck','boat',
    'traffic light','fire hydrant','stop sign','parking meter','bench','bird','cat',
    'dog','horse','sheep','cow','elephant','bear','zebra','giraffe','backpack','umbrella',
    'handbag','tie','suitcase','frisbee','skis','snowboard','sports ball','kite',
    'baseball bat','baseball glove','skateboard','surfboard','tennis racket','bottle',
    'wine glass','cup','fork','knife','spoon','bowl','banana','apple','sandwich','orange',
    'broccoli','carrot','hot dog','pizza','donut','cake','chair','couch','potted plant',
    'bed','dining table','toilet','TV','laptop','mouse','remote','keyboard','cell phone',
    'microwave','oven','toaster','sink','refrigerator','book','clock','vase','scissors',
    'teddy bear','hair drier','toothbrush'
]
JSON_PATH = r"C:\Storage\Semester Project\Dynamic Traffic\traffic_density.json"
VEHICLE_WEIGHTS = {
    "motorcycle": 1,
    "bicycle": 1,
    "car": 2,
    "bus": 3,
    "truck": 3
}

TARGET_HEIGHT = 360

# --- Line vertical positions (% of height) -- 8 lanes)
lane_lines_percent = [
    {'top': 0.10, 'bottom': 0.70, 'x_range': (0.0, 0.5)},  # V 1 Up
    {'top': 0.25, 'bottom': 0.85, 'x_range': (0.5, 1.0)},  # V 1 Down

    {'top': 0.10, 'bottom': 0.70, 'x_range': (0.0, 0.5)},  # V 2 Up
    {'top': 0.25, 'bottom': 0.85, 'x_range': (0.5, 1.0)},  # V 2 Down

    {'top': 0.10, 'bottom': 0.70, 'x_range': (0.0, 0.5)},  # V 3 Up
    {'top': 0.25, 'bottom': 0.85, 'x_range': (0.5, 1.0)},  # V 3 Down

    {'top': 0.10, 'bottom': 0.70, 'x_range': (0.0, 0.5)},  # V 4 Up
    {'top': 0.25, 'bottom': 0.85, 'x_range': (0.5, 1.0)},  # V 4 Down
]

# --- Centroid Tracker ---
class CentroidTracker:
    def __init__(self, max_distance=50):
        self.next_id = 0
        self.objects = {}
        self.max_distance = max_distance

    def update(self, detections):
        new_objects = {}
        for det in detections:
            (x1, y1, x2, y2), cls = det
            cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)

            matched_id = None
            min_dist = 9999
            for obj_id, (ox, oy, ocls) in self.objects.items():
                if ocls == cls:
                    dist = np.hypot(cx - ox, cy - oy)
                    if dist < min_dist and dist < self.max_distance:
                        min_dist = dist
                        matched_id = obj_id

            if matched_id is not None:
                new_objects[matched_id] = (cx, cy, cls)
            else:
                new_objects[self.next_id] = (cx, cy, cls)
                self.next_id += 1

        self.objects = new_objects
        return self.objects

# --- Setup ---
model = YOLO(model_path)
caps = [cv2.VideoCapture(p) for p in video_paths]
trackers = [CentroidTracker() for _ in video_paths]

# --- IDs and density per lane --- (Important hai- Tracks which vehicle has entered/exited)
entered_ids_left = [set() for _ in video_paths]
exited_ids_left  = [set() for _ in video_paths]
density_left     = [defaultdict(int) for _ in video_paths]

entered_ids_right = [set() for _ in video_paths]
exited_ids_right  = [set() for _ in video_paths]
density_right     = [defaultdict(int) for _ in video_paths]

# --- Setup Graph for 8 lanes ---
plt.ion()
fig, ax = plt.subplots()
lane_labels = []
for i in range(len(video_paths)):
    lane_labels.append(f"Video {i+1} Up")
    lane_labels.append(f"Video {i+1} Down")
lines = {label: ax.plot([], [], label=label)[0] for label in lane_labels}
ax.set_xlabel("Frames")
ax.set_ylabel("Vehicle Density")
ax.set_title("Vehicle Density per Lane (All Videos)")
ax.legend()
history = {label: [] for label in lane_labels}
frame_idx = 0

# --- Main Loop ---
while True:
    frames = []
    any_active = False
    #total_density_per_lane = [0]*8  # 8 lanes

    for i, cap in enumerate(caps):
        ret, frame = cap.read()
        if not ret:
            frames.append(np.zeros((TARGET_HEIGHT,640,3), np.uint8))
            continue

        any_active = True
        scale = TARGET_HEIGHT / frame.shape[0]
        frame = cv2.resize(frame, (int(frame.shape[1]*scale), TARGET_HEIGHT))
        h, w = frame.shape[:2]
        mid_x = w // 2

        # --- Convert percentage lines to pixels for this video ---
        top_line_left = int(lane_lines_percent[i*2]['top'] * h)
        bottom_line_left = int(lane_lines_percent[i*2]['bottom'] * h)
        top_x1_left, top_x2_left = int(lane_lines_percent[i*2]['x_range'][0]*w), int(lane_lines_percent[i*2]['x_range'][1]*w)
        bottom_x1_left, bottom_x2_left = int(lane_lines_percent[i*2]['x_range'][0]*w), int(lane_lines_percent[i*2]['x_range'][1]*w)

        top_line_right = int(lane_lines_percent[i*2+1]['top'] * h)
        bottom_line_right = int(lane_lines_percent[i*2+1]['bottom'] * h)
        top_x1_right, top_x2_right = int(lane_lines_percent[i*2+1]['x_range'][0]*w), int(lane_lines_percent[i*2+1]['x_range'][1]*w)
        bottom_x1_right, bottom_x2_right = int(lane_lines_percent[i*2+1]['x_range'][0]*w), int(lane_lines_percent[i*2+1]['x_range'][1]*w)

        # YOLO Detection
        results = model.predict(frame, imgsz=640, conf=confidence_threshold, verbose=False)[0]
        detections = []
        for box in results.boxes:
            xyxy = box.xyxy.numpy().astype(int).reshape(-1)
            cls_id = int(box.cls.cpu().numpy().item())
            if cls_id >= len(COCO_CLASS_NAMES): continue
            cls_name = COCO_CLASS_NAMES[cls_id]
            if cls_name in COCO_VEHICLE_CLASSES:
                detections.append((xyxy, cls_name))

        objects = trackers[i].update(detections)

        # Counting
        for obj_id, (cx, cy, cls_name) in objects.items():
            matched_bbox = None
            for (x1,y1,x2,y2), cname in detections:
                if cname == cls_name and abs(cx-(x1+x2)/2)<20 and abs(cy-(y1+y2)/2)<20:
                    matched_bbox = (x1,y1,x2,y2)
                    cv2.rectangle(frame, (x1,y1),(x2,y2),(0,255,0),2)
                    cv2.putText(frame, f"{cls_name} {obj_id}", (x1, y1-6),
                                cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,255,0),2)
                    break
            if matched_bbox is None: continue
            x1,y1,x2,y2 = matched_bbox

            # LEFT lane (Up)
            lane_idx = i*2
            if cx < mid_x:
                if y1 < bottom_line_left <= y2 and obj_id not in entered_ids_left[i]:
                    entered_ids_left[i].add(obj_id)
                    density_left[i][cls_name] += 1
                if y1 < top_line_left <= y2 and obj_id not in exited_ids_left[i]:
                    exited_ids_left[i].add(obj_id)
                    density_left[i][cls_name] = max(0, density_left[i][cls_name]-1)
                #total_density_per_lane[lane_idx] += sum(density_left[i].values())

            # RIGHT lane (Down)
            lane_idx = i*2+1
            if cx >= mid_x:
                if y1 < top_line_right <= y2 and obj_id not in entered_ids_right[i]:
                    entered_ids_right[i].add(obj_id)
                    density_right[i][cls_name] += 1
                if y1 < bottom_line_right <= y2 and obj_id not in exited_ids_right[i]:
                    exited_ids_right[i].add(obj_id)
                    density_right[i][cls_name] = max(0, density_right[i][cls_name]-1)
                #total_density_per_lane[lane_idx] += sum(density_right[i].values())

        # Draw lane lines
        cv2.line(frame,(mid_x,0),(mid_x,h),(255,255,0),2)
        cv2.line(frame,(top_x1_left,top_line_left),(top_x2_left,top_line_left),(255,0,0),2)
        cv2.line(frame,(bottom_x1_left,bottom_line_left),(bottom_x2_left,bottom_line_left),(0,0,255),2)
        cv2.line(frame,(top_x1_right,top_line_right),(top_x2_right,top_line_right),(255,0,0),2)
        cv2.line(frame,(bottom_x1_right,bottom_line_right),(bottom_x2_right,bottom_line_right),(0,0,255),2)

        # Display density per lane
        y0 = 30
        for k,v in density_left[i].items():
            cv2.putText(frame,f"{k} Up: {v}", (10,y0),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,255),2)
            y0+=25
        y0=30
        for k,v in density_right[i].items():
            cv2.putText(frame,f"{k} Down: {v}", (mid_x+10,y0),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,255),2)
            y0+=25

        frames.append(frame)

    total_density_per_lane = [0] * 8
    for i in range(len(video_paths)):

        # UP lane
        weighted_up = 0
        for vtype, count in density_left[i].items():
            weighted_up += VEHICLE_WEIGHTS.get(vtype, 1) * count
        total_density_per_lane[i*2] = weighted_up

        # DOWN lane
        weighted_down = 0
        for vtype, count in density_right[i].items():
            weighted_down += VEHICLE_WEIGHTS.get(vtype, 1) * count
        total_density_per_lane[i*2 + 1] = weighted_down

    # --- WRITE LIVE DENSITY TO JSON (FOR DJANGO) ---
    lane_density_json = {
        "timestamp": time.time(),
        "lanes": {
            "video1_up": total_density_per_lane[0],
            "video1_down": total_density_per_lane[1],
            "video2_up": total_density_per_lane[2],
            "video2_down": total_density_per_lane[3],
            "video3_up": total_density_per_lane[4],
            "video3_down": total_density_per_lane[5],
            "video4_up": total_density_per_lane[6],
            "video4_down": total_density_per_lane[7],
        }
    }

    # write every 5 frames (recommended)
    frame_idx += 1
    if frame_idx % 1 == 0:
            with open(JSON_PATH, "w") as f:
                json.dump(lane_density_json, f)

    if not any_active: break

    # --- Combine into 2x2 grid with borders and video names ---
    border_thickness = 4
    border_color = (255, 255, 255)
    frames_with_border = []
    for idx, frame in enumerate(frames):
        frame = cv2.copyMakeBorder(frame, border_thickness, border_thickness,
                                   border_thickness, border_thickness,
                                   cv2.BORDER_CONSTANT, value=border_color)
        # Video name
        text = video_names[idx]
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.8
        thickness = 2

        # Get text width
        text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
        text_x = (frame.shape[1] - text_size[0]) // 2  # center horizontally
        text_y = frame.shape[0] - 10  # 10 pixels from bottom

        cv2.putText(frame, text, (text_x, text_y), font, font_scale, (0, 0, 255), thickness)
        frames_with_border.append(frame)

    # Combine grid
    try:
        top = np.hstack((frames_with_border[0], frames_with_border[1]))
        bottom = np.hstack((frames_with_border[2], frames_with_border[3]))
        grid = np.vstack((top,bottom))
    except:
        grid = frames_with_border[0]

    # --- Show grid ---
    cv2.imshow("Vehicle Density Detection (8 Lanes, 360p)",grid)

    # --- Update Graph ---
    frame_idx += 1
    for idx,label in enumerate(lane_labels):
        history[label].append(total_density_per_lane[idx])
        lines[label].set_data(range(len(history[label])), history[label])
    ax.relim()
    ax.autoscale_view()
    plt.pause(0.001)

    if cv2.waitKey(1) & 0xFF == ord('q'): break

# --- Cleanup ---
for cap in caps: cap.release()
cv2.destroyAllWindows()
plt.ioff()
plt.show()