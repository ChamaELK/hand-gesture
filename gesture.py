

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time
from collections import deque

import argparse

## python gesture.py hand_model hand_landmarker.task gesture_model gesture_recognizer.task
parser = argparse.ArgumentParser()
parser.add_argument("--hand_model")
parser.add_argument("--gesture_model")


args = parser.parse_args()


#visualisation parameters 
row_size = 50  # pixels
left_margin = 24  # pixels
text_color = (0, 0, 0)  # black
font_size = 1
font_thickness = 1
fps_avg_frame_count = 10

# Label box parameters
label_text_color = (255, 255, 255)  # white
label_font_size = 1
label_thickness = 2

fps_avg_frame_count = 10

COUNTER, FPS = 0, 0
START_TIME = time.time()


recognition_frame = None
recognition_result_list = []

def save_result(result: vision.GestureRecognizerResult,
                unused_output_image: mp.Image, timestamp_ms: int):
    global FPS, COUNTER, START_TIME

    # Calculate the FPS
    if COUNTER % fps_avg_frame_count == 0:
        FPS = fps_avg_frame_count / (time.time() - START_TIME)
        START_TIME = time.time()


recognition_frame = None
recognition_result_list = []

def save_result(result: vision.GestureRecognizerResult,
                unused_output_image: mp.Image, timestamp_ms: int):
    global FPS, COUNTER, START_TIME

    # Calculate the FPS
    if COUNTER % fps_avg_frame_count == 0:
        FPS = fps_avg_frame_count / (time.time() - START_TIME)
        START_TIME = time.time()

    recognition_result_list.append(result)
    COUNTER += 1

# Load model
hand_base_options = python.BaseOptions(
    model_asset_path = args.hand_model 
)
hand_options = vision.HandLandmarkerOptions(
    base_options=hand_base_options,
    num_hands=2
)
hand_detector = vision.HandLandmarker.create_from_options(hand_options)



# Load model
hand_base_options = python.BaseOptions(
    model_asset_path = args.hand_model # "hand_landmarker.task"
)
hand_options = vision.HandLandmarkerOptions(
    base_options=hand_base_options,
    num_hands=2
)
hand_detector = vision.HandLandmarker.create_from_options(hand_options)


# gesture model 
gesture_base_options = python.BaseOptions(model_asset_path= args.gesture_model)
gesture_options = vision.GestureRecognizerOptions(base_options=gesture_base_options,
                                          running_mode=vision.RunningMode.LIVE_STREAM,
                                          result_callback=save_result)
recognizer = vision.GestureRecognizer.create_from_options(gesture_options)

# Hand connections (Tasks-safe)
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20)
]

#vd = cv2.VideoCapture(0)

import cv2

vd = cv2.VideoCapture(0, cv2.CAP_ANY)  # fallback to any backend
# Or explicitly try:
# cap = cv2.VideoCapture(0, cv2.CAP_GSTREAMER)
# https://sr.ht/~dr_tutut/cc-interpolator/
volume_signal = []
osc_active = False
gesture_action_counter = 100
gesture_queue = deque(maxlen=2)
category  = ""
while True:
    ret, frame = vd.read()
    if not ret:
        break

    frm = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frm, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )
    

    recognizer.recognize_async(mp_image, time.time_ns() // 1_000_000)
    
    # Show the FPS
    fps_text = 'FPS = {:.1f}'.format(FPS)
    text_location = (left_margin, row_size)
    current_frame = frm
    cv2.putText(current_frame, fps_text, text_location, cv2.FONT_HERSHEY_DUPLEX,
                font_size, text_color, font_thickness, cv2.LINE_AA)

    if recognition_result_list:

      # Draw landmarks and write the text for each hand.
      for hand_index, hand_landmarks in enumerate(
          recognition_result_list[0].hand_landmarks):
        # Calculate the bounding box of the hand
        x_min = min([landmark.x for landmark in hand_landmarks])
        y_min = min([landmark.y for landmark in hand_landmarks])
        y_max = max([landmark.y for landmark in hand_landmarks])

        # Convert normalized coordinates to pixel values
        frame_height, frame_width = current_frame.shape[:2]
        x_min_px = int(x_min * frame_width)
        y_min_px = int(y_min * frame_height)
        y_max_px = int(y_max * frame_height)

        if recognition_result_list[0].gestures:
          
          gesture = recognition_result_list[0].gestures[hand_index]
          category_name = gesture[0].category_name
          score = round(gesture[0].score, 2)
          result_text = f'{category_name} ({score})'
          
          

          # Compute text size
          text_size = \
          cv2.getTextSize(result_text, cv2.FONT_HERSHEY_DUPLEX, label_font_size,
                          label_thickness)[0]
          text_width, text_height = text_size

          # Calculate text position (above the hand)
          text_x = x_min_px
          text_y = y_min_px - 10  # Adjust this value as needed

          


          # Make sure the text is within the frame boundaries
          if text_y < 0:
            text_y = y_max_px + text_height

          cv2.putText(current_frame, result_text , (text_x, text_y),
                      cv2.FONT_HERSHEY_DUPLEX, label_font_size,
                      label_text_color, label_thickness, cv2.LINE_AA)

    recognition_frame = current_frame
    recognition_result_list.clear()

    if recognition_frame is not None:
        cv2.imshow('gesture_recognition', recognition_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

vd.release()
cv2.destroyAllWindows()
