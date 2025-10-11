import numpy as np
import cv2
from tensorflow.keras.models import load_model
import mediapipe as mp
import time 


model = load_model('sign.h5')
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5)


def detect_and_crop_hand(image):
    h, w, _ = image.shape
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = hands.process(image_rgb)

    if results.multi_hand_landmarks:
        # Get bounding box around hand
        hand_landmarks = results.multi_hand_landmarks[0]
        x_coords = [lm.x for lm in hand_landmarks.landmark]
        y_coords = [lm.y for lm in hand_landmarks.landmark]
        xmin, xmax = int(min(x_coords) * w), int(max(x_coords) * w)
        ymin, ymax = int(min(y_coords) * h), int(max(y_coords) * h)
        
        
        pad = 20
        xmin, ymin = max(0, xmin - pad), max(0, ymin - pad)
        xmax, ymax = min(w, xmax + pad), min(h, ymax + pad)
        
        cropped = image[ymin:ymax, xmin:xmax]
        return cropped
    else:

        return None

def predict(image):
    if image is None:
        return ""  
    image = cv2.resize(image,(64,64))
    test = image.reshape(1,64,64,3)
    pred = np.argmax(model.predict(test))
    
    if pred == 0:
        return '0'
    elif pred == 1:
        return '1'
    elif pred == 2:
        return '2'
    elif pred == 3:
        return '3'
    elif pred == 4:
        return '4'
    elif pred == 5:
        return '5'
    elif pred == 6:
        return '6'
    elif pred == 7:
        return '7'
    elif pred == 8:
        return '8'
    elif pred == 9:
        return '9'
    elif pred == 10:
        return 'a'
    elif pred == 11:
        return 'b'
    elif pred == 12:
        return 'c'
    elif pred == 13:
        return 'd'
    elif pred == 14:
        return 'e'
    elif pred == 15:
        return 'f'
    elif pred == 16:
        return 'g'
    elif pred == 17:
        return 'h'
    elif pred == 18:
        return 'i'
    elif pred == 19:
        return 'j'
    elif pred == 20:
        return 'k'
    elif pred == 21:
        return 'l'
    elif pred == 22:
        return 'm'
    elif pred == 23:
        return 'n'
    elif pred == 24:
        return 'o'
    elif pred == 25:
        return 'p' 
    elif pred == 26:
        return 'q'
    elif pred == 27:
        return 'r'
    elif pred == 28:
        return 's'
    elif pred == 29:
        return 't'
    elif pred == 30:
        return 'u'
    elif pred == 31:
        return 'v'
    elif pred == 32:
        return 'w'
    elif pred == 33:
        return 'x'
    elif pred == 34:
        return 'y'
    elif pred == 35:
        return 'z'
    elif pred == 36:
        return " "
    else :
        return "Not valid"

cap = cv2.VideoCapture(0)
text = ''
last_time = 0
while True:
    current_time = time.time()
    _,frame = cap.read()
    if current_time - last_time >= 0.8:
     test = detect_and_crop_hand(frame)
     text = text + predict(test) 
     last_time = time.time() 
    cv2.putText(frame, text, (25,100), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 1)
    cv2.imshow('sign',frame)
    



    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()   
