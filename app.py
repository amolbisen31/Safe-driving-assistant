from flask import Flask, render_template, Response, jsonify
import cv2
import tensorflow as tf

app = Flask(__name__)

model = tf.keras.models.load_model("model/drowsiness_model.h5")
eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye.xml"
)

# ✅ Open camera ONCE
camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

sleep_counter = 0
drowsy_status = False

THRESHOLD = 0.4
FRAME_LIMIT = 6

def gen_frames():
    global sleep_counter, drowsy_status

    while True:
        success, frame = camera.read()
        if not success or frame is None:
            continue

        display = frame.copy()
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

        if sleep_counter >= FRAME_LIMIT:
            drowsy_status = True
            cv2.putText(display, "DROWSY!", (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                        (0, 0, 255), 3)
        else:
            drowsy_status = False

        ret, buffer = cv2.imencode(".jpg", display)
        if not ret:
            continue

        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" +
               buffer.tobytes() + b"\r\n")

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/video_feed")
def video_feed():
    return Response(gen_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/status")
def status():
    return jsonify({"drowsy": drowsy_status})

if __name__ == "__main__":
    # ❌ NO debug, NO threaded
    app.run()
