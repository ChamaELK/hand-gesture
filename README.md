# MediaPipe Hand Gesture Recognition

A simple real-time hand gesture recognition project using MediaPipe and OpenCV.
Download mediapipe model 
```
get_hand_model.sh
```

and run 
```
python gesture.py --hand_model hand_landmarker.task --gesture_model gesture_recognizer.task
```
or train on custom dataset  then provide your model to gesture.py 

# Train mediapipe model 

## Dataset Structure

MediaPipe Gesture Recognizer requires a **`none`** class in addition to the gesture classes you want to train. The `none` class should contain examples that do not belong to any target gesture.

Organize your dataset as follows:

```text
dataset/
├── label1/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
├── label2/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
├── ...
└── none/
    ├── image1.jpg
    ├── image2.jpg
    └── ...
```
## Train


python train.py dataset_path <custom_path> export_dir <export_model_path>  model_name <custom_mp_recognizer.task>
