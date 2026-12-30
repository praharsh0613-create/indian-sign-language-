"""Fill only missing or unreadable caches with MediaPipe Tasks Hands and Pose."""
import os,sys
from pathlib import Path
from types import SimpleNamespace
import mediapipe as mp, numpy as np, pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from config import DATASET,NUM_FRAMES,ROOT
from preprocessing.features import extract_sequence

class MediaPipeVideoDetectors:
    def __init__(self):
        vision=mp.tasks.vision; mode=vision.RunningMode.VIDEO
        self.hands=vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(ROOT/'models'/'hand_landmarker.task')),
            running_mode=mode,num_hands=2,min_hand_detection_confidence=.45,min_hand_presence_confidence=.45,min_tracking_confidence=.45))
        self.pose=vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(ROOT/'models'/'pose_landmarker_lite.task')),
            running_mode=mode,num_poses=1,min_pose_detection_confidence=.4,min_pose_presence_confidence=.4,min_tracking_confidence=.4))
        self.last_timestamp=-1
    def process(self,rgb,timestamp):
        timestamp=max(self.last_timestamp+1,int(timestamp)); self.last_timestamp=timestamp
        image=mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb); h=self.hands.detect_for_video(image,timestamp); p=self.pose.detect_for_video(image,timestamp)
        hands=[SimpleNamespace(landmark=v) for v in (h.hand_landmarks or [])]
        labels=[SimpleNamespace(classification=[SimpleNamespace(label=c[0].category_name)]) for c in (h.handedness or [])]
        pose=SimpleNamespace(landmark=p.pose_landmarks[0]) if p.pose_landmarks else None
        return SimpleNamespace(multi_hand_landmarks=hands,multi_handedness=labels),SimpleNamespace(pose_landmarks=pose)
    def close(self): self.hands.close(); self.pose.close()

def main():
    for split in ('train','val','test'):
        for row in pd.read_parquet(DATASET/'metadata'/f'include50_{split}.parquet').itertuples():
            rel=Path(row.video_path); dst=DATASET/'landmarks'/rel.with_suffix('.npz'); valid=False
            if dst.is_file():
                try:
                    with np.load(dst,allow_pickle=False) as z:
                        x=z['sequence']; valid=x.ndim==2 and x.shape[1]==258 and len(x)>0 and np.isfinite(x).all()
                except Exception: pass
            if valid: continue
            video=DATASET/'raw_videos'/rel
            if not video.is_file(): print(f'MISSING VIDEO {rel}',flush=True); continue
            detector=MediaPipeVideoDetectors()
            try:
                seq,_=extract_sequence(video,detector,target=NUM_FRAMES,normalize=True)
                dst.parent.mkdir(parents=True,exist_ok=True); tmp=dst.with_name(dst.name+'.tmp.npz'); np.savez_compressed(tmp,sequence=seq); os.replace(tmp,dst)
                print(f'EXTRACTED {rel}',flush=True)
            except Exception as e: print(f'FAILED {rel}: {e}',flush=True)
            finally: detector.close()
if __name__=='__main__': main()
