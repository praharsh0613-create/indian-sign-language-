"""Filter INCLUDE-50, validate/copy its assets, hash duplicates and make a stratified 70/15/15 split."""
import hashlib, json, os, shutil, sys
import re
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import DATASET, SEED, SOURCE_DATASET

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""): h.update(chunk)
    return h.hexdigest()

def link_or_copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists(): return
    try: os.link(src, dst)
    except OSError: shutil.copy2(src, dst)

def stratified_group_split(df):
    # Assign global SHA groups so even cross-label duplicate content stays together.
    rng=np.random.default_rng(SEED); classes=sorted(df.class_id.unique()); ci={c:i for i,c in enumerate(classes)}
    groups=[]
    for digest, part in df.groupby("content_sha256",sort=False):
        vec=np.zeros(len(classes),dtype=float)
        for c,n in part.class_id.value_counts().items(): vec[ci[c]]=n
        groups.append((digest,part,vec))
    targets=np.stack([df.class_id.value_counts().reindex(classes,fill_value=0).to_numpy()*r for r in (.70,.15,.15)])
    total=np.zeros_like(targets); assigned={}; present=np.zeros_like(targets,dtype=bool)
    # Seed missing (class,split) cells first; each selected digest is still assigned globally.
    while not present.all():
        choices=[]
        for gi,(digest,part,vec) in enumerate(groups):
            if digest in assigned: continue
            coverage=(~present & (vec[None,:]>0)).sum()
            if coverage==0: continue
            for s in range(3):
                gained=(~present[s] & (vec>0)).sum()
                if gained:
                    after=total.copy(); after[s]+=vec
                    cost=np.square((after-targets)/np.maximum(targets,1)).sum()
                    choices.append((-gained,cost,rng.random(),gi,s))
        if not choices: raise RuntimeError("Cannot represent every class in all splits without hash leakage")
        _,_,_,gi,s=min(choices); digest,part,vec=groups[gi]; assigned[digest]=s; total[s]+=vec; present[s]|=vec>0
    for digest,part,vec in groups:
        if digest in assigned: continue
        opts=[]
        for s in range(3):
            after=total.copy(); after[s]+=vec
            cost=np.square((after-targets)/np.maximum(targets,1)).sum()+.3*((after[s].sum()/len(df))-(.70,.15,.15)[s])**2
            opts.append((cost,rng.random(),s))
        s=min(opts)[2]; assigned[digest]=s; total[s]+=vec
    rows=[]; names=("train","val","test")
    for digest,part,vec in groups:
        p=part.copy(); p["split"]=names[assigned[digest]]; rows.append(p)
    out=pd.concat(rows, ignore_index=True)
    # Fail closed if any class/group is missing from a required split.
    expected=set(df.class_id.unique())
    for split in ("train","val","test"):
        sub=out[out.split==split]
        if set(sub.class_id.unique()) != expected: raise RuntimeError(f"Not all classes represented in {split}")
    if out.groupby("content_sha256").split.nunique().max()>1: raise RuntimeError("Hash leakage detected")
    return out

def main():
    meta=SOURCE_DATASET/"metadata"
    parts=[]
    for split in ("train","val","test"):
        d=pd.read_parquet(meta/f"{split}.parquet")
        d=d[d.include_50.eq(True)].copy(); d["publisher_split"]=split; parts.append(d)
    source_rows=pd.concat(parts,ignore_index=True)
    df=source_rows.copy()
    conflicting=set(df.groupby("video_path").label.nunique().loc[lambda s:s>1].index)
    duplicate_same_label=int(df.duplicated(["video_path","label"]).sum())
    df=df[~df.video_path.isin(conflicting)].drop_duplicates(["video_path","label"]).copy()
    labels=sorted(df.label.unique()); mapping={label:i for i,label in enumerate(labels)}
    if len(labels)!=50: raise ValueError(f"Expected 50 classes, found {len(labels)}")
    df["class_id"]=df.label.map(mapping).astype(int)
    if df.video_path.duplicated().any(): raise ValueError("Duplicate metadata video paths remain after exact deduplication")
    audits=[]
    for row in df.itertuples():
        rel=Path(row.video_path); video=SOURCE_DATASET/"raw_videos"/rel
        landmark=SOURCE_DATASET/"landmarks"/rel.with_suffix(".npz")
        video_ok=video.is_file() and video.stat().st_size>0
        digest=sha256(video) if video_ok else f"MISSING:{row.video_path}"
        lm_ok=False; shape=None; lm_error=""
        if landmark.is_file():
            try:
                with np.load(landmark, allow_pickle=False) as z:
                    a=z["sequence"] if "sequence" in z else z[z.files[0]]
                    lm_ok=a.ndim==2 and a.shape[1]>=258 and a.shape[0]>0 and np.isfinite(a).all()
                    shape=list(a.shape)
            except Exception as e: lm_error=str(e)
        audits.append({"video_path":row.video_path,"label":row.label,"class_id":row.class_id,
                       "video_exists":video_ok,"landmark_path":str(rel.with_suffix(".npz")),
                       "landmark_valid":lm_ok,"landmark_shape":shape,"landmark_error":lm_error,
                       "content_sha256":digest,"duplicate_content":False})
    audit=pd.DataFrame(audits)
    dup_counts=audit[audit.video_exists].groupby("content_sha256").size()
    audit.loc[audit.content_sha256.isin(dup_counts[dup_counts>1].index),"duplicate_content"]=True
    df=df.merge(audit[["video_path","video_exists","landmark_valid","content_sha256"]],on="video_path")
    # Preserve every metadata sample; never silently drop missing or invalid assets.
    usable=df[df.video_exists & df.landmark_valid].copy()
    split=stratified_group_split(usable)
    for sub in ("raw_videos","landmarks","metadata"): (DATASET/sub).mkdir(parents=True,exist_ok=True)
    for row in usable.itertuples():
        rel=Path(row.video_path); srcv=SOURCE_DATASET/"raw_videos"/rel
        srcl=SOURCE_DATASET/"landmarks"/rel.with_suffix(".npz")
        dstv=DATASET/"raw_videos"/rel; dstl=DATASET/"landmarks"/rel.with_suffix(".npz")
        if srcv.is_file(): link_or_copy(srcv,dstv)
        if srcl.is_file(): link_or_copy(srcl,dstl)
    outcols=["parent_label","label","video_path","class_id","content_sha256","publisher_split","split"]
    for name in ("train","val","test"):
        split[split.split==name][outcols].to_parquet(DATASET/"metadata"/f"include50_{name}.parquet",index=False)
    ids={str(v):k for k,v in mapping.items()}
    words={str(v):re.sub(r"^\d+\.\s*","",k) for k,v in mapping.items()}
    (DATASET/"class_mapping.json").write_text(json.dumps({"class_to_id":mapping,"id_to_class":ids,"id_to_word":words},indent=2),encoding="utf-8")
    audit.to_csv(DATASET/"metadata"/"dataset_audit.csv",index=False)
    conflict_rows=source_rows[source_rows.video_path.isin(conflicting)].copy()
    conflict_rows["video_exists"]=[(SOURCE_DATASET/"raw_videos"/Path(p)).is_file() for p in conflict_rows.video_path]
    conflict_rows["landmark_exists"]=[(SOURCE_DATASET/"landmarks"/Path(p).with_suffix(".npz")).is_file() for p in conflict_rows.video_path]
    conflict_rows.to_csv(DATASET/"metadata"/"conflicting_metadata_paths.csv",index=False)
    counts=split.groupby(["split","label"]).size().unstack(fill_value=0)
    counts.to_csv(DATASET/"metadata"/"per_class_split_counts.csv")
    all_source_paths=set(source_rows.video_path)
    missing_source_paths=sorted(p for p in all_source_paths if not (SOURCE_DATASET/"raw_videos"/Path(p)).is_file())
    missing_source_landmarks=sorted(p for p in all_source_paths if not (SOURCE_DATASET/"landmarks"/Path(p).with_suffix(".npz")).is_file())
    report={"source":str(SOURCE_DATASET),"source_include50_metadata_records":len(source_rows),
            "conflicting_paths_excluded":len(conflicting),"same_label_duplicate_rows_removed":duplicate_same_label,
            "metadata_records_after_conflict_removal":len(df),"unique_classes":len(labels),"usable_samples":len(usable),
            "missing_video_paths_in_source_metadata":len(missing_source_paths),"missing_video_paths":missing_source_paths,
            "missing_landmark_paths_in_source_metadata":len(missing_source_landmarks),"missing_landmark_paths":missing_source_landmarks,
            "invalid_or_missing_landmarks_in_eligible_records":int((~audit.landmark_valid).sum()),
            "duplicate_content_groups":int((dup_counts>1).sum()),"split_counts":split.split.value_counts().to_dict(),
            "split_percentages":(split.split.value_counts(normalize=True)*100).round(3).to_dict(),"class_counts":counts.to_dict(),
            "seed":SEED,"group_leakage":False}
    (DATASET/"metadata"/"dataset_audit_report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k!="class_counts"},indent=2))
if __name__=="__main__": main()
