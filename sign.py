import numpy as np
import cv2
from tensorflow.keras.models import load_model
import mediapipe as mp
import time 

model = load_model('sign.h5')

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.7)

ROI_TOP = 100
ROI_BOTTOM = 400
ROI_LEFT = 100
ROI_RIGHT = 400

def is_hand_in_roi(frame, roi_coords):
    top, bottom, left, right = roi_coords
    roi = frame[top:bottom, left:right]
    roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    results = hands.process(roi_rgb)
    
    return results.multi_hand_landmarks is not None

def predict(image):
    if image is None:
        return ""  
    gray = cv2.resize(image, (64, 64))
    gray = gray / 64.0
    test =  gray.reshape(1, 64, 64, 3)
    pred = np.argmax(model.predict(test))
    

    labels = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
              'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j',
              'k', 'l', 'm', 'n', 'o', 'p', 'q', 'r', 's', 't',
              'u', 'v', 'w', 'x', 'y', 'z', '  ']
    
    if pred < len(labels):
        return labels[pred]
    else:
        return "Not valid"

cap = cv2.VideoCapture(1)
text = ''
last_time = 0
hand_detected = False


while True:
    current_time = time.time()
    ret, frame = cap.read()
    
    if not ret:
        break
    
    hand_detected = is_hand_in_roi(frame, (ROI_TOP, ROI_BOTTOM, ROI_LEFT, ROI_RIGHT))
    
    color = (0, 255, 0) if hand_detected else (0, 0, 255)
    cv2.rectangle(frame, (ROI_LEFT, ROI_TOP), (ROI_RIGHT, ROI_BOTTOM), color, 2)
    

    status = "Hand Detected" if hand_detected else "No Hand - Place hand in box"
    cv2.putText(frame, status, (ROI_LEFT, ROI_TOP - 10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    roi = frame[ROI_TOP:ROI_BOTTOM, ROI_LEFT:ROI_RIGHT]

    
    if current_time - last_time >= 1.2:
        if roi.size > 0 and hand_detected:  
            predicted_char = predict(roi)
            if predicted_char and predicted_char != "Not valid":
                text = text + predicted_char
        last_time = time.time()
    
    
    cv2.putText(frame, f"Text: {text}", (25, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    if roi.size > 0:
        roi_display = cv2.resize(roi, (200, 200))
        status_color = (0, 255, 0) if hand_detected else (0, 0, 255)
        cv2.putText(roi_display, "HAND OK" if hand_detected else "NO HAND", 
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
        cv2.imshow('ROI', roi_display)
    
    cv2.imshow('Sign Language Recognition', frame)
    
    key = cv2.waitKey(1) & 0xFF
    

    if key == ord('q'):
        break
    elif key == ord('c'): 
        text = ''
    elif key == ord(' '):  
        text = text + ' '
    elif key == 8:  
        text = text[:-1]

cap.release()
cv2.destroyAllWindows()