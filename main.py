import tensorflow
from tensorflow import keras
from keras.models import load_model
from keras.preprocessing.image import img_to_array
import os
import cv2
import numpy as np

# Get the project directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load Haar Cascade face detector
face_classifier = cv2.CascadeClassifier(
    os.path.join(BASE_DIR, 'haarcascade_frontalface_default.xml')
)

# Load trained emotion detection model
classifier = load_model(
    os.path.join(BASE_DIR, 'model.h5')
)

# Define emotion labels
emotion_labels = [
    'Angry',
    'Disgust',
    'Fear',
    'Happy',
    'Neutral',
    'Sad',
    'Surprise'
]

# Initialize webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        print("Unable to access webcam.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_classifier.detectMultiScale(gray)

    for (x, y, w, h) in faces:
        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 255),
            2
        )

        roi_gray = gray[y:y + h, x:x + w]

        roi_gray = cv2.resize(
            roi_gray,
            (48, 48),
            interpolation=cv2.INTER_AREA
        )

        if np.sum(roi_gray) != 0:
            roi = roi_gray.astype('float') / 255.0

            roi = img_to_array(roi)

            roi = np.expand_dims(roi, axis=0)

            prediction = classifier.predict(roi, verbose=0)[0]

            label = emotion_labels[prediction.argmax()]

            label_position = (x, y)

            cv2.putText(
                frame,
                label,
                label_position,
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

        else:
            cv2.putText(
                frame,
                'No Faces',
                (30, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

    cv2.imshow('Emotion Detector', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release webcam and close windows
cap.release()
cv2.destroyAllWindows()
```
