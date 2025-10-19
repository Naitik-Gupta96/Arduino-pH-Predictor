Arduino TinyML pH Predictor

This project uses an Arduino Nano 33 BLE Sense and a camera module to predict the pH value of a solution in real-time. The device captures the color of a litmus paper strip and runs a pre-trained TensorFlow Lite model to perform on-device machine learning inference.

This is an introductory project for getting started with TinyML on embedded systems.

📸 Hardware Required

Arduino Nano 33 BLE Sense

OV767X Camera Module

Arduino TinyML Shield (for easy connections)

Micro-USB cable

💻 Software & Setup

1. Arduino IDE

The project is built using the Arduino IDE. You will need to install the following libraries through the Library Manager (Tools > Manage Libraries...):

ArduTFLite (and its dependencies)

Arduino_OV767X

2. AI Model

The AI model is a simple neural network trained to associate RGB color values with a corresponding pH level (0-14).

Training: The original model (pH.h5) was created and trained in Python using Keras/TensorFlow.

Conversion: The Keras model was then converted into a C++ header file (ph_model.h) using a Python script. This step is essential for making the model small and efficient enough to run on the microcontroller.

🚀 How to Use

Assemble the Hardware: Connect the Arduino Nano and OV767X camera to the TinyML Shield.

Open the Sketch: Open the pH_Final.ino file in the Arduino IDE.

Add the Model File: Create a new tab in the Arduino IDE named ph_model.h and paste the contents of the model data file into it.

Upload: Connect the Arduino to your computer and upload the pH_Final sketch.

View Results: Open the Serial Monitor and set the baud rate to 9600. Point the camera at a litmus strip (or a colored object) to see live pH predictions printed every two seconds.

📁 Project Files

pH_Final.ino: The main Arduino sketch that contains all the logic for initializing the camera, running the TensorFlow Lite interpreter, and making predictions.

ph_model.h: A C++ header file containing the converted TensorFlow Lite model data as a large byte array.

converter.py: The Python script used to convert the original .h5 Keras model into the ph_model.h C++ file.

pH.h5: The original, pre-trained Keras model file that serves as the source for the conversion process.
