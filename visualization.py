import cv2
import numpy as np
import pandas as pd
import ast

def draw_border(img, top_left, bottom_right, color=(0, 255, 0), thickness=10, line_length_x=200, line_length_y=200):
    x1, y1 = top_left
    x2, y2 = bottom_right

    cv2.line(img, (x1, y1), (x1, y1 + line_length_y), color, thickness)  #-- top-left
    cv2.line(img, (x1, y1), (x1 + line_length_x, y1), color, thickness)

    cv2.line(img, (x1, y2), (x1, y2 - line_length_y), color, thickness)  #-- bottom-left
    cv2.line(img, (x1, y2), (x1 + line_length_x, y2), color, thickness)

    cv2.line(img, (x2, y1), (x2 - line_length_x, y1), color, thickness)  #-- top-right
    cv2.line(img, (x2, y1), (x2, y1 + line_length_y), color, thickness)

    cv2.line(img, (x2, y2), (x2, y2 - line_length_y), color, thickness)  #-- bottom-right
    cv2.line(img, (x2, y2), (x2 - line_length_x, y2), color, thickness)

    return img

def visualize_results(video_path, results_csv_path, output_video_path, max_frames=None):
    results = pd.read_csv(results_csv_path)

    # load video
    cap = cv2.VideoCapture(video_path)

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # Specify the codec
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

    frame_nmr = -1

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    # read frames
    ret = True
    last_known_license_plate = {}
    last_known_bbox = {}
    while ret:
        ret, frame = cap.read()
        frame_nmr += 1
        if max_frames is not None and frame_nmr >= max_frames:
            break
        if ret:
            df_ = results[results['frame_nmr'] == frame_nmr]
            for row_indx in range(len(df_)):
                car_id = df_.iloc[row_indx]['car_id']
                license_plate_number = df_.iloc[row_indx]['license_number']
                license_plate_text_score = df_.iloc[row_indx]['license_number_score']

                if license_plate_number != '0':
                    if car_id not in last_known_license_plate or license_plate_text_score > last_known_license_plate[car_id]['text_score']:
                        last_known_license_plate[car_id] = {'text': license_plate_number, 'text_score': license_plate_text_score}

                car_x1, car_y1, car_x2, car_y2 = ast.literal_eval(
                    df_.iloc[row_indx]['car_bbox'].replace('[ ', '[').replace('   ', ' ').replace('  ', ' ').replace(' ', ','))
                last_known_bbox[car_id] = (car_x1, car_y1, car_x2, car_y2)

            for car_id in last_known_bbox.keys():
                if car_id in last_known_license_plate:
                    car_x1, car_y1, car_x2, car_y2 = last_known_bbox[car_id]
                    draw_border(frame, (int(car_x1), int(car_y1)), (int(car_x2), int(car_y2)), (0, 255, 0), 25,
                                line_length_x=200, line_length_y=200)

                    if car_id in df_['car_id'].values:
                        # draw license plate
                        x1, y1, x2, y2 = ast.literal_eval(
                            df_[df_['car_id'] == car_id]['license_plate_bbox'].iloc[0].replace('[ ', '[').replace('   ', ' ').replace('  ', ' ').replace(' ', ','))
                        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 12)

                    (text_width, text_height), _ = cv2.getTextSize(
                        last_known_license_plate.get(car_id, {}).get('text', ""),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        4.3,
                        17)

                    # Create a white background for the text
                    background_height = text_height + 40
                    cv2.rectangle(frame, (int((car_x2 + car_x1 - text_width) / 2) - 20, int(car_y1 - background_height) - 40), (int((car_x2 + car_x1 + text_width) / 2) + 20, int(car_y1) - 40), (255, 255, 255), -1)

                    cv2.putText(frame,
                                last_known_license_plate.get(car_id, {}).get('text', ""),
                                (int((car_x2 + car_x1 - text_width) / 2), int(car_y1 - 60)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                4.3,
                                (0, 0, 0),
                                17)

            out.write(frame)

    out.release()
    cap.release()
    return output_video_path