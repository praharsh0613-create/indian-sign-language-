import argparse,csv,json,random,sys,time
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
from sklearn.metrics import f1_score,accuracy_score
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from config import DATASET,ROOT,SEED,MAX_EPOCHS,PATIENCE,BATCH_SIZE,LEARNING_RATE
from models.common import build_model

class Features(Dataset):
 def __init__(self,split): self.df=pd.read_parquet(DATASET/'metadata'/f'include50_{split}.parquet')
 def __len__(self): return len(self.df)
 def __getitem__(self,i):
  r=self.df.iloc[i]; p=DATASET/'landmarks'/Path(r.video_path).with_suffix('.npz')
  with np.load(p,allow_pickle=False) as z: x=z['sequence'].astype('float32')
  return torch.from_numpy(x),int(r.class_id)
def collate(batch):
 lens=torch.tensor([len(x) for x,y in batch]); dim=batch[0][0].shape[1]; x=torch.zeros(len(batch),int(lens.max()),dim); y=[]
 for i,(a,b) in enumerate(batch): x[i,:len(a)]=a; y.append(b)
 return x,lens,torch.tensor(y)
def evaluate(model,loader,device,loss_fn):
 model.eval(); ys=[]; ps=[]; losses=[]
 with torch.no_grad():
  for x,l,y in loader:
   x,l,y=x.to(device),l.to(device),y.to(device)
   with torch.autocast(device_type='cuda',enabled=device.type=='cuda'): logits=model(x,l); loss=loss_fn(logits,y)
   losses.append(loss.item()); ys.extend(y.cpu().tolist()); ps.extend(logits.argmax(1).cpu().tolist())
 return float(np.mean(losses)),accuracy_score(ys,ps),f1_score(ys,ps,average='macro'),ys,ps
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--model',required=True,choices=['bilstm','bigru','tcn','transformer']); ap.add_argument('--epochs',type=int,default=MAX_EPOCHS); ap.add_argument('--batch-size',type=int,default=BATCH_SIZE); ap.add_argument('--patience',type=int,default=PATIENCE); ap.add_argument('--resume',action='store_true'); a=ap.parse_args()
 random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
 device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); train=DataLoader(Features('train'),batch_size=a.batch_size,shuffle=True,collate_fn=collate,num_workers=0); val=DataLoader(Features('val'),batch_size=a.batch_size,shuffle=False,collate_fn=collate,num_workers=0)
 model=build_model(a.model).to(device); opt=torch.optim.AdamW(model.parameters(),lr=LEARNING_RATE,weight_decay=1e-3); sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',factor=.5,patience=4); loss_fn=nn.CrossEntropyLoss(label_smoothing=.05)
 out=ROOT/'checkpoints'/a.model; out.mkdir(parents=True,exist_ok=True); bestpath=out/'best.pt'; lastpath=out/'last.pt'; start=0; best=-1; best_acc=0.; best_loss=float('inf'); stale=0; history=[]
 if a.resume and lastpath.exists():
  ck=torch.load(lastpath,map_location=device,weights_only=False); model.load_state_dict(ck['model']); opt.load_state_dict(ck['optimizer']); start=ck['epoch']+1; best=ck.get('best_macro_f1',-1); best_acc=ck.get('best_validation_accuracy',0.); best_loss=ck.get('best_validation_loss',float('inf')); history=ck.get('history',[])
 scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda'); began=time.time()
 for epoch in range(start,a.epochs):
  model.train(); sums=[]; correct=total=0
  for x,l,y in train:
   x,l,y=x.to(device),l.to(device),y.to(device); opt.zero_grad(set_to_none=True)
   with torch.autocast(device_type='cuda',enabled=device.type=='cuda'): logits=model(x,l); loss=loss_fn(logits,y)
   scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(),1.0); scaler.step(opt); scaler.update()
   sums.append(loss.item()); correct+=(logits.argmax(1)==y).sum().item(); total+=len(y)
  vl,va,vf,_,_=evaluate(model,val,device,loss_fn); sched.step(vf)
  row={'epoch':epoch+1,'train_loss':float(np.mean(sums)),'train_accuracy':correct/total,'val_loss':vl,'val_accuracy':va,'val_macro_f1':vf,'elapsed_seconds':time.time()-began}; history.append(row); print(json.dumps(row),flush=True)
  improved=vf>best
  if improved: best=vf; best_acc=va; best_loss=vl; stale=0
  else: stale+=1
  ck={'model':model.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch,'best_macro_f1':best,'best_validation_accuracy':best_acc,'best_validation_loss':best_loss,'history':history,'arch':a.model}; torch.save(ck,lastpath)
  if improved: torch.save(ck,bestpath)
  if stale>=a.patience: break
 pd.DataFrame(history).to_csv(out/'history.csv',index=False)
 (out/'selection.json').write_text(json.dumps({'model':a.model,'best_validation_macro_f1':best,'best_validation_accuracy':best_acc,'best_validation_loss':best_loss,'epochs_completed':len(history),'device':str(device),'training_seconds':time.time()-began},indent=2))
if __name__=='__main__': main()
