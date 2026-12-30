"""Video decoding and fixed-size MediaPipe feature extraction."""
from __future__ import annotations

import cv2
import numpy as np

from config import FEATURES_PER_FRAME, NUM_FRAMES


def sample_frame_indices(frame_count: int, target: int = NUM_FRAMES) -> np.ndarray:
    if frame_count <= 0:
        return np.zeros(target, dtype=np.int64)
    return np.linspace(0, frame_count - 1, target).round().astype(np.int64)


def normalize_landmarks(frame: np.ndarray) -> np.ndarray:
    """Safely center visible landmarks on shoulders without moving missing sentinels."""
    out = np.nan_to_num(np.asarray(frame, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if out.shape != (FEATURES_PER_FRAME,):
        raise ValueError(f"Expected {FEATURES_PER_FRAME} features, got {out.shape}")
    pose = out[126:].reshape(33, 4)
    # MediaPipe pose indices 11/12 are shoulders; 23/24 are hips for fallback scale.
    has_shoulders = pose[11, 3] > 0 and pose[12, 3] > 0
    origin = (pose[11, :3] + pose[12, :3]) / 2 if has_shoulders else np.zeros(3, dtype=np.float32)
    scale = float(np.linalg.norm(pose[11, :2] - pose[12, :2])) if has_shoulders else 0.0
    if scale < 1e-3 and pose[23, 3] > 0 and pose[24, 3] > 0:
        scale = float(np.linalg.norm(pose[23, :2] - pose[24, :2]))
        origin = (pose[23, :3] + pose[24, :3]) / 2
    scale = max(scale, 1e-3)

    hands = out[:126].reshape(2, 21, 3)
    for hand in hands:
        # A fully zero hand is MediaPipe's missing-hand sentinel; keep it zero.
        if np.any(np.abs(hand) > 1e-8):
            hand[:] = (hand - origin) / scale
        else:
            hand[:] = 0.0
    pose_visible = pose[:, 3] > 0
    pose[pose_visible, :3] = (pose[pose_visible, :3] - origin) / scale
    pose[~pose_visible, :3] = 0.0
    return out


def normalize_landmarks_legacy(frame: np.ndarray) -> np.ndarray:
    """Original normalization retained to reproduce the recorded baseline."""
    out = np.nan_to_num(np.asarray(frame, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if out.shape != (FEATURES_PER_FRAME,):
        raise ValueError(f"Expected {FEATURES_PER_FRAME} features, got {out.shape}")
    pose = out[126:].reshape(33, 4)
    visible = (pose[11, 3] > 0) and (pose[12, 3] > 0)
    origin = (pose[11, :3] + pose[12, :3]) / 2 if visible else np.zeros(3, dtype=np.float32)
    span = float(np.linalg.norm(pose[11, :2] - pose[12, :2])) if visible else 1.0
    span = max(span, 1e-3)
    out[:126].reshape(2, 21, 3)[:] = (out[:126].reshape(2, 21, 3) - origin) / span
    pose[:, :3] = (pose[:, :3] - origin) / span
    return out


def sanitize_legacy_sequence(sequence: np.ndarray) -> np.ndarray:
    """Restore zero sentinels for missing landmarks in cached legacy features."""
    out = np.nan_to_num(np.asarray(sequence, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0).copy()
    if out.ndim != 2 or out.shape[1] != FEATURES_PER_FRAME:
        raise ValueError(f"Expected [frames, {FEATURES_PER_FRAME}], got {out.shape}")
    for frame in out:
        hands = frame[:126].reshape(2, 21, 3)
        for hand in hands:
            # A transformed missing hand has the same coordinate repeated at all 21 joints.
            if np.max(np.std(hand, axis=0)) < 1e-7:
                hand[:] = 0.0
        pose = frame[126:].reshape(33, 4)
        pose[pose[:, 3] <= 0, :3] = 0.0
    return out


def impute_short_hand_gaps(sequence: np.ndarray, max_gap: int = 2) -> np.ndarray:
    """Carry forward each hand for at most max_gap missing frames; longer gaps stay zero."""
    out = np.asarray(sequence, dtype=np.float32).copy()
    for hand_index in range(2):
        start = hand_index * 63
        hand = out[:, start:start + 63]
        missing = np.all(np.abs(hand) <= 1e-8, axis=1)
        last_valid = None
        gap = 0
        for t in range(len(hand)):
            if missing[t]:
                gap += 1
                if last_valid is not None and gap <= max_gap:
                    hand[t] = hand[last_valid]
            else:
                last_valid = t
                gap = 0
    return out


def add_velocity_features(sequence: np.ndarray) -> np.ndarray:
    """Append first differences for XYZ coordinates, leaving visibility channels unchanged."""
    x = np.asarray(sequence, dtype=np.float32)
    coordinate_indices = np.r_[0:126, *[126 + 4 * i + j for i in range(33) for j in range(3)]]
    coords = x[:, coordinate_indices]
    velocity = np.zeros_like(coords)
    velocity[1:] = coords[1:] - coords[:-1]
    return np.concatenate([x, velocity], axis=1).astype(np.float32)


def prepare_sequence(sequence: np.ndarray, preprocessing: dict | None = None,
                     input_format: str = "raw") -> np.ndarray:
    """Shared train/video/webcam transform. input_format is raw or legacy_normalized."""
    cfg = preprocessing or {"normalization": "safe", "impute_short_gaps": False, "velocity": False}
    x = np.asarray(sequence, dtype=np.float32)
    if input_format == "raw":
        normalizer = normalize_landmarks_legacy if cfg.get("normalization") == "legacy" else normalize_landmarks
        x = np.stack([normalizer(frame) for frame in x])
    elif input_format == "legacy_normalized":
        if cfg.get("normalization") != "legacy":
            x = sanitize_legacy_sequence(x)
    else:
        raise ValueError(f"Unknown input format: {input_format}")
    if cfg.get("impute_short_gaps", False):
        x = impute_short_hand_gaps(x, max_gap=int(cfg.get("max_missing_gap", 2)))
    if cfg.get("velocity", False):
        x = add_velocity_features(x)
    return np.nan_to_num(x.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def extract_sequence(video_path, detectors, target: int = NUM_FRAMES, normalize: bool = True) -> tuple[np.ndarray, dict]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = sample_frame_indices(count, target)
    sampled, i = [], 0
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps <= 0:
        fps = 30.0
    last_timestamp = -1
    wanted = set(indices.tolist())
    while i <= int(indices[-1]) if len(indices) else False:
        ok, bgr = cap.read()
        if not ok:
            break
        if i in wanted:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            timestamp = max(last_timestamp + 1, int(i * 1000 / fps))
            hres, pres = detectors.process(rgb, timestamp)
            last_timestamp = timestamp
            f = np.zeros(FEATURES_PER_FRAME, dtype=np.float32)
            if hres.multi_hand_landmarks:
                handed = hres.multi_handedness or []
                for j, hand in enumerate(hres.multi_hand_landmarks[:2]):
                    side = handed[j].classification[0].label if j < len(handed) else ("Left" if j == 0 else "Right")
                    slot = 0 if side.lower() == "left" else 1
                    coords = np.array([[p.x, p.y, p.z] for p in hand.landmark], dtype=np.float32)
                    f[slot * 63:(slot + 1) * 63] = coords.flatten()
            if pres.pose_landmarks:
                pts = pres.pose_landmarks.landmark
                f[126:] = np.array([[p.x, p.y, p.z, p.visibility] for p in pts], dtype=np.float32).flatten()
            sampled.append(normalize_landmarks(f) if normalize else f)
        i += 1
    cap.release()
    if not sampled:
        raise ValueError(f"No decodable frames: {video_path}")
    seq = np.stack(sampled).astype(np.float32)
    # Preserve target length when frame count metadata was inaccurate or decoding ended early.
    if len(seq) < target:
        seq = np.concatenate([seq, np.repeat(seq[-1:], target - len(seq), axis=0)], axis=0)
    return seq[:target], {"frame_count": count, "sampled_frames": min(len(sampled), target)}
