import argparse,sys,time
from pathlib import Path
from collections import deque
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from inference.predictor import Predictor
from inference.sentence_builder import SentenceBuilder
from preprocessing.features import prepare_sequence

def main():
 p=argparse.ArgumentParser(); p.add_argument('--camera',type=int,default=0); p.add_argument('--threshold',type=float,default=.70); a=p.parse_args()
 try: import cv2,mediapipe as mp
 except ImportError as e: raise SystemExit('Install webcam dependencies with pip install -r requirements.txt') from e
 root=Path(__file__).resolve().parents[1]; vision=mp.tasks.vision; mode=vision.RunningMode.VIDEO
 hands=vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
  base_options=mp.tasks.BaseOptions(model_asset_path=str(root/'models'/'hand_landmarker.task')),
  running_mode=mode,num_hands=2,min_hand_detection_confidence=.55,min_hand_presence_confidence=.55,min_tracking_confidence=.55))
 pose=vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
  base_options=mp.tasks.BaseOptions(model_asset_path=str(root/'models'/'pose_landmarker_lite.task')),
  running_mode=mode,num_poses=1,min_pose_detection_confidence=.5,min_pose_presence_confidence=.5,min_tracking_confidence=.5))
 predictor=Predictor(); builder=SentenceBuilder(a.threshold); buf=deque(maxlen=30); cap=cv2.VideoCapture(a.camera); active=False; accepted=''; conf=0.; last_ts=0
 if not cap.isOpened(): hands.close(); pose.close(); raise SystemExit(f'Cannot open camera {a.camera}')
 try:
  while True:
   ok,frame=cap.read()
   if not ok: break
   rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB); image=mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb)
   ts=max(last_ts+1,time.monotonic_ns()//1_000_000); last_ts=ts
   hr=hands.detect_for_video(image,ts); pr=pose.detect_for_video(image,ts); feat=np.zeros(258,dtype=np.float32)
   for i,hand in enumerate(hr.hand_landmarks or []):
    handed=(hr.handedness[i][0].category_name if hr.handedness and i<len(hr.handedness) else 'Left')
    slot=0 if handed.casefold()=='left' else 1
    feat[slot*63:(slot+1)*63]=np.asarray([[v.x,v.y,v.z] for v in hand],dtype=np.float32).reshape(-1)
   if pr.pose_landmarks:
    feat[126:]=np.asarray([[v.x,v.y,v.z,v.visibility] for v in pr.pose_landmarks[0]],dtype=np.float32).reshape(-1)
   if active:
    buf.append(prepare_sequence(feat[None],{'normalization':'legacy'},input_format='raw')[0])
   if active and len(buf)==30:
    accepted,conf,_=predictor.predict(np.stack(buf))
    if conf<a.threshold: accepted='—'
   cv2.putText(frame,f'{accepted}  {conf:.2f}',(20,40),cv2.FONT_HERSHEY_SIMPLEX,.8,(40,240,60),2)
   cv2.putText(frame,builder.text[-70:],(20,80),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2)
   cv2.putText(frame,f'{"RUNNING" if active else "PAUSED"} | S start/stop  Space add  C clear  B undo  M correct  Q quit',(20,frame.shape[0]-20),cv2.FONT_HERSHEY_SIMPLEX,.48,(220,220,220),1)
   cv2.imshow('ISL INCLUDE-50',frame); key=cv2.waitKey(1)&0xff
   if key==ord('q'): break
   if key==ord('s'): active=not active; buf.clear(); predictor.votes.clear(); accepted=''; conf=0.
   if key==ord(' '): builder.add(accepted,conf)
   if key==ord('c'): builder.reset()
   if key==ord('b'): builder.undo()
   if key==ord('m') and builder.words:
    correction=input('Correct last recognized word: ').strip()
    if correction: builder.correct_last(correction)
 finally:
  cap.release(); cv2.destroyAllWindows(); hands.close(); pose.close()
if __name__=='__main__': main()
