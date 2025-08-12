import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import cv2
from cvzone.HandTrackingModule import HandDetector
import numpy as np
import math
import tensorflow as tf
import mediapipe as mp
import string

model = tf.keras.models.load_model('ASL_model.h5')


labels = [str(i) for i in range(10)] + list(string.ascii_uppercase)

cap = cv2.VideoCapture(0)
detector = HandDetector(maxHands=1, detectionCon=0.8)

img_size = 100
offset = 20

try:
    while True:
        success, img = cap.read()
        if not success:
            print("Failed to capture image")
            continue

        img_output = img.copy()
        hands, img = detector.findHands(img, draw=False)

        if hands:
            hand = hands[0]
            x, y, w, h = hand['bbox']
            
            img_height, img_width = img.shape[:2]
            x1, y1 = max(0, x-offset), max(0, y-offset)
            x2, y2 = min(img_width, x+w+offset), min(img_height, y+h+offset)
            
            if x2 <= x1 or y2 <= y1:
                print("Invalid crop area")
            else:
                img_crop = img[y1:y2, x1:x2]
                
                img_white = np.ones((img_size, img_size, 3), np.uint8) * 255  
                aspect_ratio = h / w

                try:
                    if aspect_ratio > 1:
                        k = img_size / h
                        w_cal = math.ceil(k * w)
                        img_resize = cv2.resize(img_crop, (w_cal, img_size))
                        w_gap = math.ceil((img_size - w_cal) / 2)
                        img_white[:, w_gap:w_cal+w_gap] = img_resize
                    else:
                        k = img_size / w
                        h_cal = math.ceil(k * h)
                        img_resize = cv2.resize(img_crop, (img_size, h_cal))
                        h_gap = math.ceil((img_size - h_cal) / 2)
                        img_white[h_gap:h_cal+h_gap, :] = img_resize

                 
                    img_white = cv2.cvtColor(img_white, cv2.COLOR_BGR2RGB)
                    img_white = cv2.resize(img_white, (100, 100))
                    img_white = img_white / 255.0
                    img_white = img_white.reshape(1, 100, 100, 3)  
                    
                    prediction = np.argmax(model.predict(img_white), axis=1)
                    predicted_label = labels[prediction[0]]
                    
                    cv2.putText(img_output, predicted_label, 
                               (x, y-30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    cv2.rectangle(img_output, (x-offset, y-offset),
                                 (x+w+offset, y+h+offset), (0, 255, 0), 2)
                except Exception as e:
                    print(f"Error in processing: {e}")

        cv2.imshow("Hand Sign Recognition", img_output)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except Exception as e:
    print(f"An error occurred: {str(e)}")
finally:
    cap.release()
    cv2.destroyAllWindows()