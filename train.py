import os
import tensorflow as tf

assert tf.__version__.startswith('2')
from mediapipe_model_maker import gesture_recognizer
import argparse

## python train.py dataset_path /home/chama/src/gesture-osc/train_gesture/data/images/train/ export_dir export_model  model_name osc_recognizer.task


parser = argparse.ArgumentParser()
parser.add_argument("dataset_path")
parser.add_argument("export_dir")
parser.add_argument("model_name")


args = parser.parse_args()

dataset_path = args.dataset_path

print(dataset_path)
labels = []
for i in os.listdir(dataset_path):
  if os.path.isdir(os.path.join(dataset_path, i)):
    labels.append(i)

print(labels)
data = gesture_recognizer.Dataset.from_folder(
    dirname=dataset_path,
    hparams=gesture_recognizer.HandDataPreprocessingParams()
)
train_data, rest_data = data.split(0.8)
validation_data, test_data = rest_data.split(0.5)

hparams = gesture_recognizer.HParams(
    export_dir= args.export_model,
    batch_size=32,
    epochs=30,
    shuffle=True,
    learning_rate=0.005,
    lr_decay=0.999,
)
moptions = gesture_recognizer.ModelOptions(dropout_rate=0.05)
options = gesture_recognizer.GestureRecognizerOptions(
    hparams=hparams, model_options=moptions
)

model = gesture_recognizer.GestureRecognizer.create(
    train_data=train_data,
    validation_data=validation_data,
    options=options
)
loss, acc = model.evaluate(test_data, batch_size=32)
print(f"Test loss: {loss:.4f}, Test accuracy: {acc:.2%}")

model.export_model(args.model_name)
print("model export end")

