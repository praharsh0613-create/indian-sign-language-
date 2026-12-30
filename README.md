# ISL Translator

An Indian Sign Language isolated-sign recognition demo with a local web interface, video uploads, a sign library, and personal sign examples. It recognizes one sign per clip and collects words in order.

## Setup

Use Python 3.13 and install the dependencies:

~~~powershell
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
~~~

## Local assets

The repository excludes the dataset, trained checkpoints, MediaPipe task files, and personal recordings. Obtain the relevant assets and permissions before use.

- Put the prepared dataset in `dataset/`, including `class_mapping.json`, `metadata/` with the three `include50_*.parquet` splits, `raw_videos/`, and `landmarks/`. The demo currently checks these assets at startup.
- Put the trained Transformer checkpoint at `checkpoints/selected_best.pt`. A maintainer can provide it as a GitHub Release asset after confirming distribution rights. You can also train locally using the scripts in `training/`.
- Put the MediaPipe Hand Landmarker and Pose Landmarker Lite task files at `models/hand_landmarker.task` and `models/pose_landmarker_lite.task`. Obtain them from the official MediaPipe model distribution.

The source dataset is [INCLUDE](https://huggingface.co/datasets/ai4bharat/INCLUDE). The AI4Bharat dataset card identifies its published Parquet dataset as CC BY 4.0. Verify the terms for the original videos and any derived assets separately before sharing them. See [the original project](https://github.com/AI4Bharat/INCLUDE) and cite Sridhar et al., *INCLUDE: A Large Scale Dataset for Indian Sign Language Recognition*, ACM Multimedia 2020, DOI 10.1145/3394171.3413528.

To prepare data from a full authorized source dataset, set `ISL_SOURCE_DATASET` to its directory, then run `preprocessing/prepare_splits.py`, `preprocessing/extract_landmarks.py`, and `preprocessing/validate_dataset.py`.

## Run

~~~powershell
.venv\Scripts\python.exe -m uvicorn web_demo:app --host 127.0.0.1 --port 8765
~~~

Open http://127.0.0.1:8765. Personal examples are saved locally in `dataset/user_signs/My Signs/`, with records in `user_library/records/`.

## Checks

~~~powershell
python -B -m unittest discover -s tests -v
~~~

The dataset audit check is skipped when local data is absent. Saved evaluation results are in `evaluation/reports/`. The reported Transformer test accuracy is 86.03% on the project's held-out clips.
