
# MNIST Handwritten Digit Recognition Using CNN

## Project Overview

This project implements a handwritten digit recognition
system using a Convolutional Neural Network (CNN).

The system recognizes handwritten digits from 0 to 9
using the MNIST dataset and provides predictions through
an interactive Streamlit web application.

## Project Objectives

- Develop a CNN model for handwritten digit recognition.
- Train and evaluate the model using MNIST.
- Save the trained model.
- Build a web application using Streamlit.
- Display predicted digits and confidence scores.

## Technologies Used

- Python
- TensorFlow
- Keras
- NumPy
- Matplotlib
- Pillow
- Streamlit

## Dataset

The project uses the MNIST handwritten digit dataset.

The dataset contains grayscale images of handwritten
digits from 0 to 9.

Each image has dimensions of 28 × 28 pixels.

## Model Architecture

The project uses a Convolutional Neural Network.

Main components include:

- Convolutional layers
- Pooling layers
- Flatten layer
- Dense layers
- Softmax output layer

## Application Features

- Upload handwritten digit images.
- Automatic image preprocessing.
- Digit prediction using the trained CNN.
- Prediction confidence display.
- Prediction probability graph.
- Prediction history.
- Interactive Streamlit interface.

## Project Structure

MNIST_CNN_Streamlit/
|
|-- app.py
|-- mnist_cnn_model.keras
|-- README.md
|-- requirements.txt
|-- screenshots/
## Screenshots

### Homepage
![Homepage](screenshots/homepage.png)

### Prediction Result
![Prediction](screenshots/prediction.png)

### Confidence Graph
![Graph](screenshots/graph.png)

## Installation

Install the required libraries:

pip install -r requirements.txt

## Running the Application

Run the following command:

streamlit run app.py

The application will open in your browser.

## Model File

The trained CNN model is saved as:

mnist_cnn_model.keras

## Future Improvements

- Improve recognition of real-world handwriting.
- Add support for multiple digit recognition.
- Improve image preprocessing.
- Deploy the application online.

## Author

Aryan Chahal

B.Tech - Computer Science Engineering

VIT Bhopal University
