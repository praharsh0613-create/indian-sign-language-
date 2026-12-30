import json,sys
from collections import Counter,deque
from pathlib import Path
import numpy as np,torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from config import DATASET,ROOT
from models.common import build_model
class Predictor:
 def __init__(self,checkpoint=None,device=None,window=30,smooth=7):
  self.device=torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu')); self.window=window; self.votes=deque(maxlen=smooth)
  ckpath=Path(checkpoint) if checkpoint else ROOT/'checkpoints'/'selected_best.pt'
  ck=torch.load(ckpath,map_location=self.device,weights_only=False); self.model=build_model(ck['arch']).to(self.device); self.model.load_state_dict(ck['model']); self.model.eval()
  mapping=json.loads((DATASET/'class_mapping.json').read_text()); self.labels=mapping.get('id_to_word',mapping['id_to_class'])
 def predict(self,sequence,smooth=True):
  x=np.asarray(sequence,dtype=np.float32)[-self.window:]
  if x.ndim!=2 or x.shape[1]!=258: raise ValueError(f'Expected sequence shape [T,258], got {x.shape}')
  if len(x)<self.window: x=np.concatenate([np.repeat(x[:1],self.window-len(x),axis=0),x])
  with torch.no_grad(): logits=self.model(torch.from_numpy(x[None]).to(self.device),torch.tensor([self.window],device=self.device)); p=logits.softmax(-1)[0].cpu().numpy()
  cid=int(p.argmax())
  if smooth:
   self.votes.append(cid); voted=Counter(self.votes).most_common(1)[0][0]
  else: voted=cid
  return self.labels[str(voted)],float(p[voted]),p
