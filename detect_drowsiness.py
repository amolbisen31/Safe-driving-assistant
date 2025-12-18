import cv2
import numpy as np
import tensorflow as tf
import winsound
import time

model = tf.keras.models.load_model("model/drowsiness_model.h5")

eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye.xml"
)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

sleep_counter = 0
drowsy = False
last_alert_time = 0

THRESHOLD = 0.4
FRAME_LIMIT = 6
ALERT_DURATION = 3   # seconds

while True:
    ret, frame = cap.read()
    if not ret or frame is None:
        continue

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    eyes = eye_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in eyes:
        eye = gray[y:y+h, x:x+w]
        eye = cv2.resize(eye, (64, 64))
        eye = eye.reshape(1, 64, 64, 1) / 255.0

        pred = model.predict(eye, verbose=0)[0][0]

        if pred > THRESHOLD:
            sleep_counter += 1
        else:
            sleep_counter = max(sleep_counter - 1, 0)

    # 🔥 Trigger drowsy state
    if sleep_counter >= FRAME_LIMIT and not drowsy:
        drowsy = True
        last_alert_time = time.time()
        winsound.Beep(1000, 800)

    # 🔥 Maintain alert for few seconds
    if drowsy:
        cv2.putText(frame, "DROWSY!", (40, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                    (0, 0, 255), 3)

        if time.time() - last_alert_time > ALERT_DURATION:
            drowsy = False
            sleep_counter = 0

    cv2.imshow("Driver Drowsiness Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
