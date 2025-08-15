# Vehicle Detection and License Plate Recognition using YOLOv8

This project is a Streamlit web application that uses the YOLOv8 object detection model to detect vehicles and recognize license plates in videos. It can track vehicles, identify their license plates, and display the results in real-time.

## Features

*   Upload and process videos to detect vehicles and license plates.
*   Real-time vehicle detection and tracking using DeepSORT.
*   License plate recognition using a custom-trained YOLOv8 model and EasyOCR.
*   Smooth and stable display of license plate numbers.
*   Download the processed video with the detected information.

## Project Structure

*   `app.py`: The main Streamlit web application.
*   `main.py`: The entry point for processing.
*   `processing.py`: Contains the core logic for video processing, vehicle detection, and license plate recognition.
*   `sort/`: Contains the DeepSORT implementation for object tracking.
*   `models/`: Contains the pre-trained YOLOv8 model for vehicle detection and the custom-trained model for license plate recognition.
*   `sample_input_output/`: Contains sample input videos and corresponding output videos.
*   `requirements.txt`: A list of all the Python packages required to run the project.

## Getting Started

### Prerequisites

*   Python 3.10 or higher
*   pip

### Installation

1.  Clone the repository.
2.  Navigate to the project directory:
    ```bash
    cd vechile_detection
    ```
3.  Install the required dependencies:
    ```bash
    pip install -r requirements.txt
    ```

### Usage

1.  Run the Streamlit application:
    ```bash
    streamlit run app.py
    ```
2.  Open the application in your web browser.
3.  Upload a video file.
4.  Click the "Process Video" button to start the vehicle and license plate recognition.
5.  Once the processing is complete, you can view and download the output video.

## Sample Videos

The `sample_input_output` directory contains sample videos that you can use to test the application. You can upload `sample1.mp4` or `sample2.mp4` to see the vehicle detection and license plate recognition in action. The corresponding output videos are also provided for reference.

## Technologies Used

*   Python
*   Streamlit
*   YOLOv8
*   DeepSORT
*   OpenCV
*   EasyOCR
*   Pandas
*   NumPy
