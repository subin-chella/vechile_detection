import cv2
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
import numpy as np
from util import get_car, read_license_plate
from config import PROCESS_FIRST_N_SECONDS

def process_video(video_path, progress_bar):
    results = {}
    mot_tracker = DeepSort(max_age=30)
    coco_model = YOLO('./models/yolov8n.pt')
    license_plate_detector = YOLO('./models/license_plate_detector.pt')
    cap = cv2.VideoCapture(video_path)
    
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    max_frames = None
    if PROCESS_FIRST_N_SECONDS and PROCESS_FIRST_N_SECONDS > 0:
        max_frames = int(fps * PROCESS_FIRST_N_SECONDS)
        total_frames = min(total_frames, max_frames)

    vehicles = [2, 3, 5, 7]
    frame_nmr = -1
    ret = True
    last_known_license_plate = {}
    while ret:
        frame_nmr += 1
        if max_frames is not None and frame_nmr >= max_frames:
            break
        ret, frame = cap.read()
        if ret:
            progress_bar.progress(frame_nmr / total_frames, text=f"Detecting vehicles and license plates in frame {frame_nmr}/{total_frames}")
            results[frame_nmr] = {}
            detections = coco_model(frame)[0]
            detections_ = []
            for detection in detections.boxes.data.tolist():
                x1, y1, x2, y2, score, class_id = detection
                if int(class_id) in vehicles:
                    detections_.append((([int(x1), int(y1), int(x2 - x1), int(y2 - y1)], score, 'car')))
            
            tracks = mot_tracker.update_tracks(detections_, frame=frame)
            track_ids = []
            for track in tracks:
                if not track.is_confirmed():
                    continue
                track_id = track.track_id
                ltrb = track.to_ltrb()
                track_ids.append([ltrb[0], ltrb[1], ltrb[2], ltrb[3], track_id])

            # Preprocess frame for license plate detection
            gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            equ_frame = cv2.equalizeHist(gray_frame)
            license_plates_frame = cv2.cvtColor(equ_frame, cv2.COLOR_GRAY2BGR)

            license_plates = license_plate_detector(license_plates_frame, conf=0.5)[0]
            for license_plate in license_plates.boxes.data.tolist():
                x1, y1, x2, y2, score, class_id = license_plate
                xcar1, ycar1, xcar2, ycar2, car_id = get_car(license_plate, np.array(track_ids))
                if car_id != -1:
                    license_plate_crop = frame[int(y1):int(y2), int(x1): int(x2), :]
                    license_plate_crop_gray = cv2.cvtColor(license_plate_crop, cv2.COLOR_BGR2GRAY)
                    _, license_plate_crop_thresh = cv2.threshold(license_plate_crop_gray, 64, 255, cv2.THRESH_BINARY_INV)
                    license_plate_text, license_plate_text_score = read_license_plate(license_plate_crop_thresh)
                    if license_plate_text is not None:
                        if car_id not in last_known_license_plate or license_plate_text_score > last_known_license_plate[car_id]['text_score']:
                            last_known_license_plate[car_id] = {'text': license_plate_text, 'text_score': license_plate_text_score}

            for car_id in last_known_license_plate.keys():
                if car_id in [track[4] for track in track_ids]:
                    xcar1, ycar1, xcar2, ycar2, _ = [track for track in track_ids if track[4] == car_id][0]
                    results[frame_nmr][car_id] = {'car': {'bbox': [xcar1, ycar1, xcar2, ycar2]},
                                                  'license_plate': {'bbox': [x1, y1, x2, y2],
                                                                    'text': last_known_license_plate[car_id]['text'],
                                                                    'bbox_score': score,
                                                                    'text_score': last_known_license_plate[car_id]['text_score']}}
    cap.release()
    return results, max_frames
