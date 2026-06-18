import mediapipe as mp
from mediapipe.tasks.python.vision.gesture_recognizer import GestureRecognizer
import numpy as np
from mediapipe_model_maker import gesture_recognizer
import pathlib 
from matplotlib import pyplot as plt
import pandas as pd
import tqdm

import argparse

def find_images(root: str | pathlib.Path) -> list[pathlib.Path]:
    return list(pathlib.Path(root).glob("**/*.[jpJP][npNP][egEG]*"))



parser = argparse.ArgumentParser()
parser.add_argument("--dataset_path")
parser.add_argument("--export_dir")
parser.add_argument("--model_name")

args = parser.parse_args()

dataset_test = args.dataset_path 
hparams = gesture_recognizer.HParams(export_dir=args.export_dir)
handparams = gesture_recognizer.HandDataPreprocessingParams(
    min_detection_confidence=0.5
)

test_data = gesture_recognizer.Dataset.from_folder(
    str(dataset_test), handparams
)
testfiles = find_images(dataset_test)

base_options = mp.tasks.BaseOptions(
    model_asset_path=hparams.export_dir + "/" + args.model_name
)
options = mp.tasks.vision.GestureRecognizerOptions(
    base_options=base_options, running_mode=mp.tasks.vision.RunningMode.IMAGE
)


test_samples = np.random.choice(np.asarray(testfiles), 10)

#with GestureRecognizer.create_from_options(options) as recognizer:
#    fig, axarr = plot_recognizer_predictions(test_samples, recognizer, 5)






test_results = []
with mp.tasks.vision.GestureRecognizer.create_from_options(
    options
) as recognizer:
    for filename in tqdm.tqdm(testfiles):
        mp_image = mp.Image.create_from_file(str(filename))
        result = recognizer.recognize(mp_image)
        if len(result.gestures) > 0:
            pred = result.gestures[0][0].category_name or "n/a"
        else:
            pred = "empty"
        test_results.append((filename, filename.parent.name, pred))

results_df = pd.DataFrame(test_results, columns=["filename", "label", "pred"])

import sklearn.metrics

classes = sorted(test_data.label_names + ["n/a", "empty"])
cm = sklearn.metrics.confusion_matrix(
    results_df["label"], results_df["pred"], labels=classes, normalize="true"
)
sklearn.metrics.ConfusionMatrixDisplay(cm * 100, display_labels=classes).plot(
    include_values=False
)


import seaborn as sns

results_df["result"] = np.where(
    results_df.pred == results_df.label,
    "correct",
    np.where(results_df.pred.isin(["n/a", "empty"]), "not found", "incorrect"),
)
print(results_df.result.value_counts(normalize=True))
sns.histplot(
    data=results_df, x="label", hue="result", multiple="stack", stat="count"
)


plt.show()