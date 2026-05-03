import cv2
import numpy as np
import os
import time
from gpiozero import OutputDevice
from time import sleep

#default settings
relay_pin = 18
camera_index = 0

dataset_dir = "dataset"
model_file = "trainer.yml"
face_xml = "haarcascade_frontalface_default.xml"
authorised_name = "Sean"

confidence_requirement = 55
unlock = 3
cooldown = 8

relay = OutputDevice(relay_pin, active_high=True, initial_value=False)

def lock_door():
    relay.off()

def unlock_door():
    print("ACCESS GRANTED - Unlocking door")
    relay.on()
    sleep(unlock)
    relay.off()
    print("Door locked again")

face_detector = cv2.CascadeClassifier(face_xml)
recognizer = cv2.face.LBPHFaceRecognizer_create()

def train_model():
    faces = []
    labels = []

    for file in os.listdir(dataset_dir):
        if file.endswith(".jpg"):
            img_path = os.path.join(dataset_dir, file)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

            if img is not None:
                faces.append(img)
                labels.append(1)

    if len(faces) == 0:
        print("No training images found.")
        return False

    recognizer.train(faces, np.array(labels))
    recognizer.save(model_file)
    print("Training complete.")
    return True

def capture_dataset():
    os.makedirs(dataset_dir, exist_ok=True)

    cap = cv2.VideoCapture(camera_index)
    count = 0

    print("Capturing 40 images for authorised user.")
    print("Move your head slightly: left, right, closer, further.")

    while count < 40:
        ret, frame = cap.read()
        if not ret:
            print("Camera error.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_detector.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            count += 1
            face = gray[y:y+h, x:x+w]
            face = cv2.resize(face, (200, 200))

            cv2.imwrite(f"{dataset_dir}/sean_{count}.jpg", face)

            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, f"Capturing {count}/40", (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            print(f"Captured {count}/40")
            time.sleep(0.15)

        cv2.imshow("Capturing Authorised Face", frame)

        if cv2.waitKey(1) == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

def run_lock():
    recognizer.read(model_file)

    cap = cv2.VideoCapture(camera_index)

    last_unlock_time = 0
    print("Smart lock running. Press ESC in the camera window to stop.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Camera error.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_detector.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            face = gray[y:y+h, x:x+w]
            face = cv2.resize(face, (200, 200))

            label, confidence = recognizer.predict(face)
            print(f"Confidence: {confidence:.2f}")

            if label == 1 and confidence < confidence_requirement:
                status = f"{authorised_name} - ACCESS GRANTED"
                colour = (0, 255, 0)

                if time.time() - last_unlock_time > cooldown:
                    unlock_door()
                    last_unlock_time = time.time()
            else:
                status = "UNKNOWN - ACCESS DENIED"
                colour = (0, 0, 255)
                lock_door()

            cv2.rectangle(frame, (x, y), (x+w, y+h), colour, 2)
            cv2.putText(frame, status, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)

        cv2.imshow("Smart Door Lock - Face Recognition", frame)

        if cv2.waitKey(1) == 27:
            break

    cap.release()
    cv2.destroyAllWindows()
    lock_door()

if __name__ == "__main__":
    lock_door()

    if not os.path.exists(model_file):
        capture_dataset()
        train_model()

    run_lock()
