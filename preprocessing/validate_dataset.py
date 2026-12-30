import json,sys
from pathlib import Path
import numpy as np,pandas as pd
import cv2
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from config import DATASET
def main():
 meta=DATASET/'metadata'; mapping=json.loads((DATASET/'class_mapping.json').read_text())['class_to_id']; all_rows=[]
 for split in ('train','val','test'):
  f=meta/f'include50_{split}.parquet'
  if not f.is_file(): raise SystemExit(f'Missing {f}; run prepare_splits.py')
  d=pd.read_parquet(f); d['observed_split']=split; all_rows.append(d)
 df=pd.concat(all_rows,ignore_index=True); errors=[]; shapes=[]; ranges=[]; corrupt_videos=[]
 if df.label.nunique()!=50: errors.append(f'Expected 50 classes, got {df.label.nunique()}')
 if df.video_path.duplicated().any(): errors.append('Duplicate video metadata paths')
 if df.groupby('content_sha256').observed_split.nunique().max()>1: errors.append('Content hash leakage')
 class_presence={s:sorted(pd.concat(all_rows).query('observed_split == @s').class_id.unique().tolist()) for s in ('train','val','test')}
 for r in df.itertuples():
  vp=DATASET/'raw_videos'/Path(r.video_path); cap=cv2.VideoCapture(str(vp))
  if not cap.isOpened(): corrupt_videos.append(r.video_path)
  else:
   n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); ok_first,_=cap.read(); ok_last=False
   if n>1: cap.set(cv2.CAP_PROP_POS_FRAMES,n-1); ok_last,_=cap.read()
   if not ok_first or (n>1 and not ok_last): corrupt_videos.append(r.video_path)
  cap.release()
  p=DATASET/'landmarks'/Path(r.video_path).with_suffix('.npz')
  try:
   with np.load(p,allow_pickle=False) as z:
    x=z['sequence']
    if x.ndim!=2 or x.shape[1]!=258 or len(x)==0 or not np.isfinite(x).all(): errors.append(f'Invalid landmarks: {r.video_path}')
    else: shapes.append(x.shape[0]); ranges.extend((float(x.min()),float(x.max())))
  except Exception as e: errors.append(f'Unreadable landmark {r.video_path}: {e}')
 if corrupt_videos: errors.append(f'{len(corrupt_videos)} videos are unreadable')
 audit=json.loads((meta/'dataset_audit_report.json').read_text())
 report={'classes':len(mapping),'samples':len(df),'split_counts':df.observed_split.value_counts().to_dict(),'split_percentages':(df.observed_split.value_counts(normalize=True)*100).round(2).to_dict(),'class_counts':df.groupby(['observed_split','label']).size().unstack(fill_value=0).to_dict(),'class_presence':{k:len(v) for k,v in class_presence.items()},'excluded_missing_video_paths':audit.get('missing_video_paths',[]),'excluded_conflicting_paths':audit.get('conflicting_paths_excluded',0),'corrupt_videos':corrupt_videos,'landmark_shapes':{'sequence_lengths_min':min(shapes) if shapes else 0,'sequence_lengths_max':max(shapes) if shapes else 0,'feature_dimension':258,'coordinate_min':min(ranges) if ranges else None,'coordinate_max':max(ranges) if ranges else None},'errors':errors,'valid':not errors}
 (meta/'validation_report.json').write_text(json.dumps(report,indent=2)); print(json.dumps({k:v for k,v in report.items() if k!='class_counts'},indent=2))
 if errors: raise SystemExit(1)
if __name__=='__main__': main()
