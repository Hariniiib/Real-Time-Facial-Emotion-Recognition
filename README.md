# Real-Time Facial Emotion Recognition

A Python-based facial emotion recognition system that uses computer vision and deep learning to detect faces and classify facial expressions from a live webcam feed.

## Overview

The Real-Time Facial Emotion Recognition System uses OpenCV, Haar Cascade face detection and a Convolutional Neural Network (CNN) to classify facial expressions into seven categories:

- Angry
- Disgust
- Fear
- Happy
- Neutral
- Sad
- Surprise

The application processes live video captured through a webcam, detects faces and displays the predicted expression on the video frame.

## Project Workflow

1. A CNN model is developed and trained for facial expression classification.
2. The dataset used for training and testing is the [Face Expression Recognition Dataset](https://www.kaggle.com/datasets/jonathanoheix/face-expression-recognition-dataset) available on Kaggle.
3. The Jupyter notebook `real-time-facial-emotion-classification-cnn-using-keras.ipynb` contains the model development workflow.
4. The trained model is saved in HDF5 format as `model.h5`.
5. The model achieved:
   - Training accuracy: 72%
   - Validation accuracy: 60%
6. The Haar Cascade Classifier (`haarcascade_frontalface_default.xml`) is used to detect faces in webcam frames.
7. Detected face regions are converted to grayscale, resized and preprocessed before being passed to the CNN model.
8. The model predicts one of the seven facial expression categories, and the predicted label is displayed on the video frame.

## Sample Output

The following screenshots demonstrate the facial expression recognition system.

See the `OutputScreenshots` folder for additional examples.

## Technologies Used

- Python
- TensorFlow
- Keras
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Convolutional Neural Networks (CNN)
- Haar Cascade Classifier

## Project Structure

```text
Real-Time-Facial-Emotion-Recognition/
│
├── OutputScreenshots/
├── haarcascade_frontalface_default.xml
├── main.py
├── model.h5
├── README.md
└── real-time-facial-emotion-classification-cnn-using-keras.ipynb
```

## Prerequisites

- Python
- TensorFlow
- Keras
- OpenCV
- NumPy

Additional libraries may be required to run the Jupyter notebook.

## Installation and Usage

1. Clone the repository:

```bash
git clone https://github.com/Hariniiib/Real-Time-Facial-Emotion-Recognition.git
```

2. Navigate to the project directory:

```bash
cd Real-Time-Facial-Emotion-Recognition
```

3. Install the required Python libraries:

```bash
pip install tensorflow keras opencv-python numpy pandas matplotlib seaborn
```

4. Ensure that `model.h5` and `haarcascade_frontalface_default.xml` are available in the project directory.

5. Run the application:

```bash
python main.py
```

6. Allow webcam access to start real-time facial expression recognition.

Press `q` to close the application.

## Results

The application detects faces from live webcam video and displays the corresponding predicted facial expression from the seven supported categories.

**Note:** The predicted labels represent facial expression classifications and should not be interpreted as definitive measurements of a person's internal emotional state.
