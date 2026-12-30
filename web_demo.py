"""Local-only FastAPI demo for webcam, clip prediction, sign learning, and personal examples."""
from __future__ import annotations

import json
import mimetypes
import re
import tempfile
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from config import DATASET, ROOT
from inference.predictor import Predictor
from preprocessing.extract_landmarks import MediaPipeVideoDetectors
from preprocessing.features import extract_sequence, prepare_sequence

WEB_DIR = ROOT / "web"
USER_DATA = ROOT / "user_library"
USER_VIDEOS = USER_DATA / "videos"
USER_RECORDS = USER_DATA / "records"
USER_DATASET = DATASET / "user_signs"
PREVIEW_CACHE = ROOT / "results" / "web_previews"
MAX_VIDEO_BYTES = 120 * 1024 * 1024
CUSTOM_MATCH_MIN_SIMILARITY = 0.62


def load_dataset():
    mapping = json.loads((DATASET / "class_mapping.json").read_text(encoding="utf-8"))
    frames = [pd.read_parquet(DATASET / "metadata" / f"include50_{s}.parquet") for s in ("train", "val", "test")]
    rows = pd.concat(frames, ignore_index=True)
    if rows.label.nunique() != 50 or len(mapping["class_to_id"]) != 50:
        raise RuntimeError("INCLUDE-50 project data is incomplete: expected 50 classes")
    expected = set(range(50))
    for split, frame in zip(("train", "val", "test"), frames):
        if set(frame.class_id.unique()) != expected:
            raise RuntimeError(f"The {split} split is missing an INCLUDE-50 class")
    # Confirm the model's 929 selected cached sequences are present and readable before serving.
    missing = []
    invalid = []
    for rel in rows.video_path.unique():
        video = DATASET / "raw_videos" / Path(rel)
        feature = DATASET / "landmarks" / Path(rel).with_suffix(".npz")
        if not video.is_file():
            missing.append(rel)
        try:
            with np.load(feature, allow_pickle=False) as archive:
                seq = archive["sequence"]
                if seq.shape != (30, 258) or not np.isfinite(seq).all(): invalid.append(rel)
        except Exception:
            invalid.append(rel)
    if missing:
        raise RuntimeError(f"Missing raw videos for {len(missing)} selected samples")
    if invalid:
        raise RuntimeError(f"Unreadable or invalid landmark caches for {len(invalid)} selected samples")
    rows["word"] = rows.label.map(lambda x: re.sub(r"^\d+\.\s*", "", x))
    return mapping, rows


@asynccontextmanager
async def lifespan(app: FastAPI):
    mapping, rows = load_dataset()
    app.state.mapping = mapping
    app.state.rows = rows
    app.state.predictor = Predictor(ROOT / "checkpoints" / "selected_best.pt")
    app.state.dataset_ready = True
    USER_VIDEOS.mkdir(parents=True, exist_ok=True)
    USER_RECORDS.mkdir(parents=True, exist_ok=True)
    USER_DATASET.mkdir(parents=True, exist_ok=True)
    PREVIEW_CACHE.mkdir(parents=True, exist_ok=True)
    yield


app = FastAPI(title="ISL Translator", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


@app.get("/")
def home():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/health")
def health():
    ready = bool(getattr(app.state, "dataset_ready", False))
    rows = getattr(app.state, "rows", pd.DataFrame())
    return {"ready": ready, "classes": int(rows.label.nunique()) if ready else 0,
            "samples": int(rows.video_path.nunique()) if ready else 0,
            "model": "ISL Sign Recognition" if ready else None,
            "device": str(app.state.predictor.device) if ready else None}


@app.get("/api/signs")
def signs():
    rows = app.state.rows
    counts = rows.groupby("label").video_path.nunique().to_dict()
    mapping = app.state.mapping["class_to_id"]
    items = []
    for label in sorted(counts, key=lambda x: mapping[x]):
        sample = rows[rows.label == label].iloc[0]
        items.append({"id": int(sample.class_id), "word": sample.word, "label": label,
                      "category": sample.parent_label, "examples": int(counts[label]),
                      "preview": f"/api/signs/{int(sample.class_id)}/preview.gif"})
    return items


@app.get("/api/signs/{class_id}/preview.gif")
def sign_preview(class_id: int):
    rows = app.state.rows
    match = rows[rows.class_id == class_id]
    if match.empty:
        raise HTTPException(404, "Sign not found")
    cached = PREVIEW_CACHE / f"{class_id}.gif"
    if cached.is_file():
        return FileResponse(cached, media_type="image/gif", headers={"Cache-Control": "public, max-age=86400"})
    source = DATASET / "raw_videos" / Path(match.iloc[0].video_path)
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise HTTPException(422, "Could not decode this example video")
    total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    indices = set(np.linspace(0, total - 1, 14).round().astype(int).tolist())
    frames, index = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if index in indices:
            h, w = frame.shape[:2]
            width = 360
            frame = cv2.resize(frame, (width, max(1, round(h * width / w))))
            frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        index += 1
        if index > max(indices):
            break
    cap.release()
    if not frames:
        raise HTTPException(422, "Could not read frames from this example")
    frames[0].save(cached, save_all=True, append_images=frames[1:], duration=100, loop=0, optimize=True)
    return FileResponse(cached, media_type="image/gif", headers={"Cache-Control": "public, max-age=86400"})


def predict_video_bytes(data: bytes, suffix: str):
    if not data:
        raise HTTPException(400, "The selected video is empty")
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(data)
        path = Path(f.name)
    detector = None
    try:
        detector = MediaPipeVideoDetectors()
        raw_sequence, meta = extract_sequence(path, detector, target=30, normalize=False)
        hand_points = raw_sequence[:, :126].reshape(len(raw_sequence), 2, 21, 3)
        visible_hand_frames = np.any(np.abs(hand_points) > 1e-8, axis=(1, 2, 3))
        if int(visible_hand_frames.sum()) < 3:
            raise HTTPException(
                422,
                "No clear hand was detected. Keep your signing hand visible in the camera and record again.",
            )
        # Training caches are legacy-normalized. Apply the same transform to
        # raw camera landmarks so inference receives the feature distribution
        # used to fit the selected checkpoint.
        sequence = prepare_sequence(
            raw_sequence,
            {"normalization": "legacy", "impute_short_gaps": False, "velocity": False},
            input_format="raw",
        )
        # Uploaded and stop-to-predict clips are separate samples. Do not let a
        # previous clip's rolling webcam vote override this clip's prediction.
        word, confidence, probs = app.state.predictor.predict(sequence, smooth=False)
        top = np.argsort(probs)[-3:][::-1]
        names = app.state.mapping.get("id_to_word", app.state.mapping["id_to_class"])
        top_predictions = [{"word": names[str(int(i))], "confidence": float(probs[i])} for i in top]
        custom = match_personal_sign(sequence)
        if custom:
            custom_word, custom_confidence, distance = custom
            top_predictions = [{"word": custom_word, "confidence": custom_confidence}, *top_predictions[:2]]
            return {"word": custom_word, "confidence": custom_confidence,
                    "top_predictions": top_predictions,
                    "sampled_frames": int(meta.get("sampled_frames", len(sequence))),
                    "model": "Personal sign matcher + ISL sign recognition",
                    "custom_match": True, "match_distance": distance}
        return {"word": word, "confidence": confidence, "top_predictions": top_predictions,
                "sampled_frames": int(meta.get("sampled_frames", len(sequence))),
                "model": "ISL sign recognition", "custom_match": False}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(422, f"Could not recognize this clip: {exc}") from exc
    finally:
        if detector is not None:
            detector.close()
        path.unlink(missing_ok=True)


def sequence_embedding(sequence: np.ndarray) -> np.ndarray:
    """Read the sign-motion representation immediately before the trained classifier head."""
    x = np.asarray(sequence, dtype=np.float32)
    if x.shape != (30, 258):
        raise ValueError(f"Expected custom sign features shaped (30, 258), got {x.shape}")
    predictor = app.state.predictor
    model, device = predictor.model, predictor.device
    tensor = torch.from_numpy(x[None]).to(device)
    lengths = torch.tensor([len(x)], device=device)
    mask = torch.arange(len(x), device=device)[None, :] < lengths[:, None]
    with torch.no_grad():
        hidden = model.input(tensor)
        if model.arch in ("bilstm", "bigru"):
            from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
            packed = pack_padded_sequence(hidden, lengths.cpu(), batch_first=True, enforce_sorted=False)
            packed, _ = model.temporal(packed)
            hidden, _ = pad_packed_sequence(packed, batch_first=True, total_length=len(x))
        elif model.arch == "tcn":
            hidden = (hidden * mask.unsqueeze(-1)).transpose(1, 2)
            mask1 = mask.unsqueeze(1)
            for block in model.temporal:
                hidden = (hidden + block(hidden)) * mask1
            hidden = hidden.transpose(1, 2)
        else:
            hidden = model.temporal(hidden + model.pos[:, :len(x)], src_key_padding_mask=~mask)
        hidden = model.norm(hidden)
        vector = (hidden * mask.unsqueeze(-1)).sum(1) / lengths.clamp(min=1).unsqueeze(-1)
        vector = torch.nn.functional.normalize(vector, p=2, dim=-1)
    return vector[0].detach().cpu().numpy().astype(np.float32)


def match_personal_sign(sequence: np.ndarray):
    """Return a label only when a saved example is close in learned sign-motion space."""
    per_label: dict[str, list[float]] = {}
    records = list(USER_RECORDS.glob("*.json"))
    if not records:
        return None
    query_embedding = sequence_embedding(sequence)
    for record in records:
        try:
            item = json.loads(record.read_text(encoding="utf-8"))
            feature_rel = item.get("feature_path")
            label = str(item.get("name", "")).strip()
            if not feature_rel or not label:
                continue
            feature_path = (DATASET / feature_rel).resolve()
            feature_path.relative_to(USER_DATASET.resolve())
            with np.load(feature_path, allow_pickle=False) as archive:
                example_embedding = archive["embedding"] if "embedding" in archive else sequence_embedding(archive["sequence"])
            similarity = float(np.dot(query_embedding, example_embedding) /
                               max(1e-8, np.linalg.norm(query_embedding) * np.linalg.norm(example_embedding)))
            if np.isfinite(similarity):
                per_label.setdefault(label, []).append(similarity)
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            continue
    if not per_label:
        return None
    # Use the two closest enrollment examples for each sign to reduce one-off noise.
    ranked = sorted(((float(np.mean(sorted(scores, reverse=True)[:2])), label)
                     for label, scores in per_label.items()), reverse=True)
    similarity, label = ranked[0]
    if similarity < CUSTOM_MATCH_MIN_SIMILARITY:
        return None
    confidence = float(np.clip(0.55 + 0.45 * (similarity - CUSTOM_MATCH_MIN_SIMILARITY) /
                               (1.0 - CUSTOM_MATCH_MIN_SIMILARITY), 0.55, 1.0))
    return label, confidence, max(0.0, 1.0 - similarity)


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    suffix = Path(file.filename or "clip.mp4").suffix.lower()
    if suffix not in {".mp4", ".mov", ".m4v", ".webm", ".avi", ".mkv"}:
        suffix = ".mp4"
    data = await file.read(MAX_VIDEO_BYTES + 1)
    await file.close()
    if len(data) > MAX_VIDEO_BYTES:
        raise HTTPException(413, "Video must be smaller than 120 MB")
    return predict_video_bytes(data, suffix)


@app.get("/api/personal-signs")
def personal_signs():
    items = []
    for record in sorted(USER_RECORDS.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            item = json.loads(record.read_text(encoding="utf-8"))
            items.append(item)
        except (OSError, json.JSONDecodeError):
            continue
    return items


@app.post("/api/personal-signs")
async def save_personal_sign(name: str = Form(...), folder_name: str = Form("My Signs"),
                             dataset_filename: str = Form(""), notes: str = Form(""),
                             file: UploadFile = File(...)):
    name = name.strip()
    if not name:
        raise HTTPException(400, "Add a sign name")
    folder_name = folder_name.strip()
    if (not folder_name or folder_name in {".", ".."} or folder_name[-1:] in {".", " "}
            or not re.fullmatch(r"[\w][\w .-]{0,79}", folder_name, flags=re.UNICODE)):
        raise HTTPException(400, "Folder name may use letters, numbers, spaces, dots, underscores, and hyphens")
    suffix = Path(file.filename or "clip.mp4").suffix.lower()
    if suffix not in {".mp4", ".mov", ".m4v", ".webm", ".avi", ".mkv"}:
        raise HTTPException(400, "Choose an MP4, MOV, M4V, WebM, AVI, or MKV video")
    token = uuid.uuid4().hex
    if not dataset_filename.strip():
        slug = re.sub(r"[^\w-]+", "-", name, flags=re.UNICODE).strip("-_")[:60] or "sign"
        dataset_filename = f"{slug}-{token[:12]}{suffix}"
    dataset_filename = Path(dataset_filename.strip()).name
    if (not dataset_filename or dataset_filename in {".", ".."}
            or not re.fullmatch(r"[\w][\w .-]{0,99}\.(mp4|mov|m4v|webm|avi|mkv)", dataset_filename,
                                flags=re.IGNORECASE | re.UNICODE)):
        raise HTTPException(400, "File name must end with .mp4, .mov, .m4v, .webm, .avi, or .mkv")
    if Path(dataset_filename).suffix.lower() != suffix:
        raise HTTPException(400, "File name extension must match the uploaded video")
    data = await file.read(MAX_VIDEO_BYTES + 1)
    await file.close()
    if not data:
        raise HTTPException(400, "The selected video is empty")
    if len(data) > MAX_VIDEO_BYTES:
        raise HTTPException(413, "Video must be smaller than 120 MB")
    sign_folder = USER_DATASET / folder_name
    sign_folder.mkdir(parents=True, exist_ok=True)
    video_path = sign_folder / dataset_filename
    feature_path = video_path.with_name(video_path.stem + ".landmarks.npz")
    if video_path.exists() or feature_path.exists():
        raise HTTPException(409, "That file already exists in this dataset folder. Choose a different file name.")
    video_path.write_bytes(data)
    detector = None
    try:
        detector = MediaPipeVideoDetectors()
        raw_sequence, _ = extract_sequence(video_path, detector, target=30, normalize=False)
        hand_frames = np.any(np.abs(raw_sequence[:, :126].reshape(30, 2, 63)) > 1e-8, axis=(1, 2))
        if int(hand_frames.sum()) < 3:
            raise HTTPException(422, "No clear hand landmarks were found. Use a clip with your signing hand visible.")
        sequence = prepare_sequence(
            raw_sequence,
            {"normalization": "legacy", "impute_short_gaps": False, "velocity": False},
            input_format="raw",
        )
        np.savez_compressed(feature_path, sequence=sequence.astype(np.float32),
                            embedding=sequence_embedding(sequence))
    except HTTPException:
        video_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        video_path.unlink(missing_ok=True)
        feature_path.unlink(missing_ok=True)
        raise HTTPException(422, f"Could not add this sign to the recognition dataset: {exc}") from exc
    finally:
        if detector is not None:
            detector.close()
    relative_path = video_path.relative_to(DATASET).as_posix()
    feature_relative_path = feature_path.relative_to(DATASET).as_posix()
    item = {"id": token, "name": name, "notes": notes.strip(), "folder_name": folder_name,
            "filename": dataset_filename, "dataset_path": relative_path, "feature_path": feature_relative_path,
            "video": f"/api/personal-signs/{token}/video", "saved_at": datetime.now(timezone.utc).isoformat()}
    (USER_RECORDS / f"{token}.json").write_text(json.dumps(item, indent=2), encoding="utf-8")
    return item


@app.get("/api/personal-signs/{token}/video")
def personal_video(token: str):
    record = USER_RECORDS / f"{token}.json"
    if not record.is_file():
        raise HTTPException(404, "Saved example not found")
    item = json.loads(record.read_text(encoding="utf-8"))
    if item.get("dataset_path"):
        path = (DATASET / item["dataset_path"]).resolve()
        try:
            path.relative_to(USER_DATASET.resolve())
        except ValueError as exc:
            raise HTTPException(404, "Saved video path is invalid") from exc
        if not path.is_file():
            raise HTTPException(404, "Saved video file is missing")
    else:
        # Read older personal entries that were saved before dataset folder support.
        candidates = list(USER_VIDEOS.glob(f"{token}.*"))
        if not candidates:
            raise HTTPException(404, "Saved video file is missing")
        path = candidates[0]
    return FileResponse(path, media_type=mimetypes.guess_type(path.name)[0] or "application/octet-stream")
