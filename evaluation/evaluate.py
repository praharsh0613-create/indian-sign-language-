import json,sys,time
from pathlib import Path
import numpy as np,pandas as pd,torch
from sklearn.metrics import accuracy_score,precision_recall_fscore_support,confusion_matrix,classification_report
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from config import DATASET,ROOT
from models.common import build_model
from training.train_model import Features,collate
from torch.utils.data import DataLoader
def main():
 names=json.loads((DATASET/'class_mapping.json').read_text())['id_to_class']; device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); loader=DataLoader(Features('test'),batch_size=32,collate_fn=collate); rows=[]; class_ids=sorted(map(int,names))
 for name in ('bilstm','bigru','tcn','transformer'):
  p=ROOT/'checkpoints'/name/'best.pt'
  if not p.exists(): print('skip',name,'(checkpoint missing)'); continue
  ck=torch.load(p,map_location=device,weights_only=False); model=build_model(name).to(device); model.load_state_dict(ck['model']); model.eval(); ys=[]; ps=[]; lat=[]
  with torch.no_grad():
   for x,l,y in loader:
    x,l=x.to(device),l.to(device)
    if device.type=='cuda': torch.cuda.synchronize()
    t=time.perf_counter(); pred=model(x,l).argmax(1)
    if device.type=='cuda': torch.cuda.synchronize()
    lat.extend([(time.perf_counter()-t)/len(x)*1000]*len(x)); ys.extend(y.tolist()); ps.extend(pred.cpu().tolist())
  pr,re,f1,_=precision_recall_fscore_support(ys,ps,labels=class_ids,zero_division=0); acc=accuracy_score(ys,ps)
  selection=json.loads((ROOT/'checkpoints'/name/'selection.json').read_text()); hist=pd.read_csv(ROOT/'checkpoints'/name/'history.csv'); best_row=hist.loc[hist.val_macro_f1.idxmax()]
  rows.append({'model':name,'best_epoch':int(best_row.epoch),'validation_macro_f1':selection['best_validation_macro_f1'],'validation_accuracy':selection['best_validation_accuracy'],'train_accuracy_at_best':float(best_row.train_accuracy),'train_val_accuracy_gap':float(best_row.train_accuracy-best_row.val_accuracy),'accuracy':acc,'macro_precision':float(pr.mean()),'macro_recall':float(re.mean()),'macro_f1':float(f1.mean()),'weighted_f1':float(precision_recall_fscore_support(ys,ps,average='weighted',zero_division=0)[2]),'training_seconds':selection['training_seconds'],'inference_ms_per_sample':float(np.mean(lat))})
  d=ROOT/'evaluation'/'reports'/name; d.mkdir(parents=True,exist_ok=True)
  pd.DataFrame(confusion_matrix(ys,ps,labels=class_ids),index=[names[str(i)] for i in class_ids],columns=[names[str(i)] for i in class_ids]).to_csv(d/'confusion_matrix.csv')
  (d/'per_class_report.json').write_text(json.dumps(classification_report(ys,ps,labels=class_ids,target_names=[names[str(i)] for i in class_ids],output_dict=True,zero_division=0),indent=2))
  pd.DataFrame({'class_id':class_ids,'class_name':[names[str(i)] for i in class_ids],'precision':pr,'recall':re,'f1':f1}).to_csv(d/'per_class_metrics.csv',index=False)
 comparison=pd.DataFrame(rows); comparison.to_csv(ROOT/'evaluation'/'reports'/'model_comparison.csv',index=False)
 if rows:
  chosen=max(rows,key=lambda r:(r['validation_macro_f1'],r['validation_accuracy']))
  import shutil; shutil.copy2(ROOT/'checkpoints'/chosen['model']/'best.pt',ROOT/'checkpoints'/'selected_best.pt')
  (ROOT/'evaluation'/'reports'/'best_model.json').write_text(json.dumps({'selected_by':'validation_macro_f1','selected_model':chosen['model'],'test_metrics':chosen},indent=2))
  import matplotlib.pyplot as plt
  reports=ROOT/'evaluation'/'reports'; comparison.plot(x='model',y=['accuracy','macro_f1','weighted_f1','validation_macro_f1'],kind='bar',figsize=(10,5),ylim=(0,1),rot=0); plt.tight_layout(); plt.savefig(reports/'accuracy_comparison.png',dpi=160); plt.close()
  for name in comparison.model:
   h=pd.read_csv(ROOT/'checkpoints'/name/'history.csv'); plt.plot(h.epoch,h.train_loss,label=f'{name} train'); plt.plot(h.epoch,h.val_loss,linestyle='--',label=f'{name} val')
  plt.xlabel('Epoch'); plt.ylabel('Cross-entropy loss'); plt.legend(ncol=2); plt.tight_layout(); plt.savefig(reports/'loss_curves.png',dpi=160); plt.close()
  for name in comparison.model:
   cm=pd.read_csv(reports/name/'confusion_matrix.csv',index_col=0).to_numpy(); fig,ax=plt.subplots(figsize=(11,10)); im=ax.imshow(cm,cmap='Blues'); fig.colorbar(im,ax=ax); ax.set_title(name+' test confusion matrix'); ax.set_xlabel('Predicted class'); ax.set_ylabel('True class'); plt.tight_layout(); plt.savefig(reports/name/'confusion_matrix.png',dpi=140); plt.close()
 print(comparison.to_string(index=False))
if __name__=='__main__': main()
