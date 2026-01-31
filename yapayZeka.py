import cv2
from ultralytics import YOLO
import pyttsx3
import threading
import time
import queue
import sys
import os


FOCAL_LENGTH = 450 

REAL_WIDTHS = {
    "person": 0.50, "bicycle": 0.40, "car": 1.80, "motorcycle": 0.70,
    "bus": 2.50, "truck": 2.50
}
DEFAULT_WIDTH = 0.5 

DIST_THRESHOLDS = {
    "person": 2.5, "car": 6.0, "bus": 7.0, "default": 3.0   
}

KALABALIK_LIMITI = 2
TRAFIK_LIMITI = 2
IZINLI_NESNELER = [0, 1, 2, 3, 5, 7]

GENEL_COOLDOWN = 6.0
ID_COOLDOWN = 15.0 


speech_queue = queue.Queue()

def speech_worker():
    while True:
        text = speech_queue.get()
        if text is None: break
        try:
            temp_engine = pyttsx3.init()
            temp_engine.setProperty('rate', 160)
            temp_engine.say(text)
            temp_engine.runAndWait()
            del temp_engine
        except: pass
        speech_queue.task_done()

worker_thread = threading.Thread(target=speech_worker, daemon=True)
worker_thread.start()

def add_to_speech_queue(text):
    with speech_queue.mutex:
        speech_queue.queue.clear()
    speech_queue.put(text)


print("Model Yükleniyor...")
model = YOLO("yolov8n.pt") 

klasor_yolu = os.path.dirname(os.path.abspath(__file__))
video_path = os.path.join(klasor_yolu, "test_yuruyus.mp4")

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("HATA: Video bulunamadı!")
    sys.exit()

object_zone_history = {} 
last_warnings = {}      
id_last_warning = {}    
id_first_seen = {}      

window_name = "Insancil Arac Algisi"
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

print("Sistem Hazır!")
print("- Arabalar için 'İnsan Mantığı' (Refleks Payı) eklendi.")
print("- Yan şeritten geçen arabalar filtreleniyor.")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    
    height, width, _ = frame.shape
    aspect_ratio = height / width
    new_width = 1024
    new_height = int(new_width * aspect_ratio)
    frame = cv2.resize(frame, (new_width, new_height))
    height, width, _ = frame.shape
    
    left_limit = width // 3
    right_limit = 2 * (width // 3)
    cv2.line(frame, (left_limit, 0), (left_limit, height), (200, 200, 200), 1)
    cv2.line(frame, (right_limit, 0), (right_limit, height), (200, 200, 200), 1)

    results = model.track(frame, persist=True, verbose=False, conf=0.40, classes=IZINLI_NESNELER, tracker="bytetrack.yaml")
    
    current_time = time.time()
    
    zone_data = {
        "Left": {"person": 0, "vehicle": 0},
        "Ahead": {"person": 0, "vehicle": 0},
        "Right": {"person": 0, "vehicle": 0}
    }
    
    current_frame_ids = []
    draw_list = []

    for r in results:
        boxes = r.boxes
        for box in boxes:
            if box.id is None: continue

            obj_id = int(box.id[0])
            cls = int(box.cls[0])
            class_name = model.names[cls]
            current_frame_ids.append(obj_id)
            
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            center_x = int((x1 + x2) / 2)
            
            
            pixel_width = x2 - x1 
            real_width = REAL_WIDTHS.get(class_name, DEFAULT_WIDTH)
            try: distance = (real_width * FOCAL_LENGTH) / pixel_width
            except: distance = 99.0 
            distance_m = round(distance, 1)

            limit = DIST_THRESHOLDS.get(class_name, DIST_THRESHOLDS["default"])
            is_close = distance_m <= limit

            if center_x < left_limit: position = "Left"
            elif center_x > right_limit: position = "Right"
            else: position = "Ahead"

            if is_close:
                
                
                if class_name in ["car", "bus", "truck", "motorcycle"]:
                   
                    required_patience = distance_m * 0.3
                    
                    
                    if position in ["Left", "Right"]:
                        required_patience += 0.8
                        
                else:
                    
                    required_patience = distance_m * 1.0
                    if position in ["Left", "Right"]:
                        required_patience += 1.8 
                
                
                if position == "Ahead" and distance_m < 1.0:
                    required_patience = 0.0

             
                if obj_id not in id_first_seen:
                    id_first_seen[obj_id] = current_time
                    elapsed_time = 0
                else:
                    elapsed_time = current_time - id_first_seen[obj_id]
                
                if elapsed_time < required_patience:
                    
                    color = (0, 255, 255) 
                    remaining = round(required_patience - elapsed_time, 1)
                    status_text = f"Wait {remaining}s"
                    is_confirmed = False
                else:
                    
                    color = (0, 0, 255) 
                    status_text = "DANGER"
                    is_confirmed = True
                    
                    if class_name == "person":
                        zone_data[position]["person"] += 1
                    else:
                        zone_data[position]["vehicle"] += 1
                
                draw_list.append((x1, y1, x2, y2, color, class_name, obj_id, position, distance_m, status_text))

                if is_confirmed:
                    last_known_zone = object_zone_history.get(obj_id)
                    if last_known_zone != position:
                        object_zone_history[obj_id] = position
                        warning_key = f"{class_name} {position}"
                        
                        specific_key = f"{obj_id}_{position}"
                        if (current_time - id_last_warning.get(specific_key, 0) > 3.0):
                            print(f"HAREKET: {warning_key}")
                            add_to_speech_queue(warning_key)
                            id_last_warning[specific_key] = current_time

    
    seen_ids = list(id_first_seen.keys())
    for oid in seen_ids:
        if oid not in current_frame_ids:
            del id_first_seen[oid]

    
    for zone in ["Left", "Ahead", "Right"]:
        p_count = zone_data[zone]["person"]
        v_count = zone_data[zone]["vehicle"]
        
        
        if v_count >= TRAFIK_LIMITI:
            warning_key = f"Traffic {zone}"
            if (current_time - last_warnings.get(warning_key, 0) > GENEL_COOLDOWN):
                print(f"GRUPLAMA: {warning_key}")
                add_to_speech_queue(warning_key)
                last_warnings[warning_key] = current_time
        
        
        elif p_count >= KALABALIK_LIMITI:
            warning_key = f"Crowd {zone}"
            if (current_time - last_warnings.get(warning_key, 0) > GENEL_COOLDOWN):
                print(f"GRUPLAMA: {warning_key}")
                add_to_speech_queue(warning_key)
                last_warnings[warning_key] = current_time
        
       
        elif (p_count == 1) or (v_count == 1):
            for item in draw_list:
                
                if item[7] == zone and item[9] == "DANGER":
                    
                    
                    should_speak = False
                    if item[5] == "person" and p_count == 1: should_speak = True
                    if item[5] != "person" and v_count == 1: should_speak = True
                    
                    if should_speak:
                        obj_id = item[6]
                        name = item[5]
                        specific_key = f"{obj_id}_{zone}"
                        
                        if (current_time - id_last_warning.get(specific_key, 0) > ID_COOLDOWN):
                            msg = f"{name} {zone}"
                            print(f"UYARI: {msg} (ID: {obj_id})")
                            add_to_speech_queue(msg)
                            id_last_warning[specific_key] = current_time

    
    for (x1, y1, x2, y2, color, name, obj_id, pos, dist, status) in draw_list:
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
        label = f"{name}#{obj_id} {dist}m"
        cv2.putText(frame, label, (x1, y1 - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.putText(frame, status, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    cv2.imshow(window_name, frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
sys.exit()