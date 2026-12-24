"""Local-only Colab experiment helpers. Source videos are decoded once into a fixed ROI cache."""
from __future__ import annotations
import hashlib
import json
import math
import os
import shutil
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import psutil
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment

from evaluate_unified import APPROACH, MATCH_DISTANCE_M, detection_scores, evaluate_trajectories, in_box, load_ground_truth
from mapping import pixels_to_world

DET = ["frame", "x1", "y1", "x2", "y2", "conf"]
TRACK = ["frame", "track_id", "x", "y"]
ROI = (1281, 704, 2931, 2459)
TILES = [(1281,704,2241,1664),(1971,704,2931,1664),(1281,1499,2241,2459),(1971,1499,2931,2459)]


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def iou(a, b):
    a, b = np.asarray(a).reshape(-1, 4), np.asarray(b).reshape(-1, 4)
    lo = np.maximum(a[:, None, :2], b[None, :, :2])
    hi = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.maximum(hi-lo, 0).prod(2)
    area_a = np.maximum(a[:, 2:]-a[:, :2], 0).prod(1)
    area_b = np.maximum(b[:, 2:]-b[:, :2], 0).prod(1)
    return inter / np.maximum(area_a[:, None]+area_b[None, :]-inter, 1e-9)


def nms(boxes, threshold=.5):
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 5)
    if not len(boxes):
        return boxes
    order = np.argsort(-boxes[:, 4], kind="stable")
    keep = []
    while len(order):
        index = order[0]
        keep.append(index)
        order = order[1:][iou(boxes[index:index+1,:4], boxes[order[1:],:4])[0] <= threshold]
    return boxes[keep]


def positions(dets, coef):
    xy = (dets[["x1","y1"]].to_numpy()+dets[["x2","y2"]].to_numpy())/2
    world = pixels_to_world(xy, coef)
    return pd.DataFrame({"frame":dets.frame.astype(int), "track_id":np.arange(len(dets)), "x":world[:,0],"y":world[:,1]})


def restrict_approach(dets, coef):
    xy = positions(dets, coef)
    return dets.loc[in_box(xy, APPROACH).index]


def box_scores(ref, dets, frames, operating_conf=.15):
    """One fixed pseudo-box reference; 101-point AP with confidence ranking."""
    gt = {int(f):g[["x1","y1","x2","y2"]].to_numpy() for f,g in ref.groupby("frame")}
    n = len(ref)
    ranked = dets.loc[dets.frame.isin(frames)].sort_values("conf",ascending=False,kind="stable")
    per_frame = {f:np.zeros(len(b), dtype=bool) for f,b in gt.items()}
    # Precompute the IoUs once; AP uses greedy confidence-ordered assignment.
    overlaps = [(r.frame, r.conf, iou([[r.x1,r.y1,r.x2,r.y2]],gt.get(r.frame, np.empty((0,4))))[0]) for r in ranked.itertuples()]
    aps = []
    for threshold in np.arange(.5,.951,.05):
        used = {f:v.copy() for f,v in per_frame.items()}
        tp=[]
        for frame, _, scores in overlaps:
            if len(scores):
                available = np.where(used[frame], -1, scores)
                j = int(available.argmax())
                hit = available[j]>=threshold
                if hit: used[frame][j]=True
            else: hit=False
            tp.append(int(hit))
        hit=np.cumsum(tp,dtype=float)
        recall=hit/n if n else np.zeros(len(hit))
        precision=hit/np.arange(1,len(hit)+1)
        ap = float(np.mean([precision[recall>=r].max(initial=0) for r in np.linspace(0,1,101)])) if n else np.nan
        aps.append(ap)
        if len(aps)==1:
            k=int((ranked.conf>=operating_conf).sum())
            matched=int(hit[k-1]) if k else 0
            result={"box_precision50":matched/k if k else np.nan,"box_recall50":matched/n if n else np.nan}
    return result | {"pseudo_map50":aps[0], "pseudo_map50_95":float(np.mean(aps))}


def interpolate_tracks(table, stride):
    if stride==1 or table.empty:
        return table.assign(interpolated=False)
    extra=[]
    for tid, g in table.sort_values("frame").groupby("track_id"):
        rows=list(g.itertuples(index=False))
        for a,b in zip(rows,rows[1:]):
            if b.frame-a.frame != stride:
                continue
            for f in range(a.frame+1,b.frame):
                q=(f-a.frame)/stride
                extra.append((f,tid,a.x+q*(b.x-a.x),a.y+q*(b.y-a.y),True))
    return pd.concat([table.assign(interpolated=False), pd.DataFrame(extra,columns=TRACK+["interpolated"])],ignore_index=True).sort_values(["frame","track_id"])


def track(dets, frames, coef, cfg, stride=1):
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.byte_tracker import BYTETracker
    params=SimpleNamespace(track_high_thresh=cfg["high"],track_low_thresh=cfg["low"],
        new_track_thresh=cfg["new"],track_buffer=math.ceil(30/stride),match_thresh=cfg["match"],fuse_score=True)
    tracker=BYTETracker(params)
    groups={int(f):g[["x1","y1","x2","y2","conf"]].to_numpy(dtype=np.float32) for f,g in dets.groupby("frame")}
    rows=[]
    for f in frames[::stride]:
        data=groups.get(f,np.empty((0,5),np.float32))
        data=data[data[:,4]>=cfg["low"]]
        found=tracker.update(Boxes(np.column_stack([data,np.zeros(len(data),np.float32)]),(3000,4000)))
        found=np.asarray(found)
        if found.size:
            centers=(found[:,:2]+found[:,2:4])/2
            for result,(x,y) in zip(found,pixels_to_world(centers,coef)):
                rows.append((f,int(result[4]),x,y))
    return interpolate_tracks(pd.DataFrame(rows,columns=TRACK),stride)


class FrameCache:
    def __init__(self, source, n, directory, storage="auto"):
        self.n=n
        self.directory=Path(directory)
        self.directory.mkdir(parents=True,exist_ok=True)
        x1,y1,x2,y2=ROI
        self.shape=(n,y2-y1,x2-x1,3)
        required=math.prod(self.shape)
        available=psutil.virtual_memory().available
        free=shutil.disk_usage(self.directory).free
        self.mode=storage if storage!="auto" else ("ram" if required<.35*available else "memmap" if free>required+6*2**30 else "jpeg")
        if self.mode=="ram":
            if required>.60*available: raise MemoryError("ROI cache exceeds available RAM")
            self.data=np.empty(self.shape,np.uint8)
        elif self.mode=="memmap":
            if required+3*2**30>free: raise OSError("Insufficient disk for ROI memmap")
            self.data=np.lib.format.open_memmap(self.directory/"roi.npy",mode="w+",dtype=np.uint8,shape=self.shape)
        elif self.mode=="jpeg":
            if free<3*2**30: raise OSError("Insufficient disk for JPEG cache")
            self.data=None
        else: raise ValueError(self.mode)
        start=time.perf_counter()
        cap=cv2.VideoCapture(str(source))
        fps=cap.get(cv2.CAP_PROP_FPS)
        try:
            for f in range(n):
                ok,im=cap.read()
                if not ok: raise OSError(f"Source stopped at frame {f}/{n}")
                if im.shape[:2]!=(3000,4000): raise ValueError(im.shape)
                crop=im[y1:y2,x1:x2]
                if self.mode=="jpeg":
                    if not cv2.imwrite(str(self.directory/f"{f:06}.jpg"),crop,[cv2.IMWRITE_JPEG_QUALITY,96]):
                        raise OSError("ROI JPEG cache write failed")
                else: self.data[f]=crop
                if (f+1)%250==0: print(f"Cached {f+1}/{n} frames",flush=True)
        finally:
            cap.release()
        if self.mode=="memmap": self.data.flush()
        self.info={"frames":n,"fps":fps,"shape":self.shape,"storage":self.mode,"raw_bytes":required,
                   "decode_crop_cache_wall_s":time.perf_counter()-start}
        save_json(self.directory/"cache_info.json",self.info)

    def get(self,f):
        if not 0<=f<self.n: raise IndexError(f)
        if self.mode=="jpeg":
            im=cv2.imread(str(self.directory/f"{f:06}.jpg"))
            if im is None: raise OSError(f"Cache frame {f} missing")
            return im
        return np.asarray(self.data[f])


def colour(im, variant):
    if variant=="original": return im
    if variant=="grayscale": return cv2.cvtColor(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),cv2.COLOR_GRAY2BGR)
    if variant=="hue_shift":
        hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
        hsv[:,:,0]=(hsv[:,:,0].astype(np.int16)+45)%180
        return cv2.cvtColor(hsv,cv2.COLOR_HSV2BGR)
    raise ValueError(variant)


def hats(im):
    mask=cv2.inRange(cv2.cvtColor(im,cv2.COLOR_BGR2HSV),(35,70,70),(80,255,255))
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((15,15),np.uint8))
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((9,9),np.uint8))
    _,_,stats,_=cv2.connectedComponentsWithStats(mask)
    rows=stats[1:]
    rows=rows[(rows[:,4]>600)&(rows[:,4]<8000)]
    x,y,w,h,_=rows.T
    return np.column_stack([x+ROI[0],y+ROI[1],x+w+ROI[0],y+h+ROI[1],np.ones(len(rows))]).astype(np.float32)


class Detector:
    def __init__(self, weight, imgsz=640, device=0, conf=.02, batch_tiles=True):
        from ultralytics import YOLO
        self.model=YOLO(str(weight),task="detect")
        self.imgsz,self.device,self.conf,self.batch_tiles=imgsz,device,conf,batch_tiles

    def __call__(self,im):
        crops=[np.ascontiguousarray(im[y1-ROI[1]:y2-ROI[1],x1-ROI[0]:x2-ROI[0]]) for x1,y1,x2,y2 in TILES]
        opts=dict(imgsz=self.imgsz,device=self.device,conf=self.conf,iou=.5,classes=[0],verbose=False,max_det=500)
        results=self.model.predict(crops,**opts) if self.batch_tiles else [self.model.predict(c,**opts)[0] for c in crops]
        rows=[]
        for result,(x,y,_,_) in zip(results,TILES):
            xyxy=result.boxes.xyxy.cpu().numpy()+np.array([x,y,x,y])
            rows.extend(np.column_stack([xyxy,result.boxes.conf.cpu().numpy()]))
        return nms(rows)


def collect(detector, cache, frames, variant="original"):
    rows=[]
    for i,f in enumerate(frames,1):
        boxes=detector(colour(cache.get(f),variant))
        rows.extend((f,*b) for b in boxes)
        if i%250==0: print(f"Inference {i}/{len(frames)}",flush=True)
    return pd.DataFrame(rows,columns=DET)

class Study:
    def __init__(self,root,out,cfg):
        self.root,self.out,self.cfg=Path(root),Path(out),cfg
        self.out.mkdir(parents=True,exist_ok=False)
        data=self.root/"data/processed/cv/verified_dec20"
        self.data=data
        self.manifest=pd.read_csv(data/"training_image_manifest_colab.csv")
        self.spec=pd.read_csv(self.root/"data/splits/recordings.csv").set_index("split")
        self.counts=pd.read_csv(data/"recording_decode_counts.csv").set_index("split")
        self.coef=np.asarray(json.loads((data/"mapping_train_only.json").read_text())["coefficients"])
        self.cache={}
        self.gt={}
        self.reference={}
        self.results=[]
        self.trained=[]
        self.tracking=[]
        self.density=[]
        self.det_cache={}
        self.sources=[]
        self.frozen=False
        self.weights={}
        for name in ["model_sources.csv","box_variant_data_counts.csv","recording_decode_counts.csv","mapping_train_only.json","tile_selection.json"]:
            shutil.copy2(data/name,self.out/name)
        shutil.copy2(self.root/"data/splits/recordings.csv",self.out/"recordings.csv")
        save_json(self.out/"config.json",cfg)
        train=self.truth("train")
        counts=in_box(train,APPROACH).groupby("frame").size().reindex(self.sampled("train"),fill_value=0)
        self.buckets=np.quantile(counts,[1/3,2/3]).tolist()
        save_json(self.out/"density_thresholds.json",{"train_only_approach_count_tertiles":self.buckets})

    def guard(self, split):
        if split=="test" and not self.frozen:
            raise RuntimeError("Test unavailable before validation configuration freeze")

    def truth(self,split):
        self.guard(split)
        if split not in self.gt:
            self.gt[split]=load_ground_truth(self.root/self.spec.loc[split,"trajectory_path"],0,int(self.counts.loc[split,"usable_last_frame"]))
        return self.gt[split]

    def sampled(self,split):
        self.guard(split)
        return sorted(self.manifest.loc[(self.manifest.split==split)&(self.manifest.form=="full"),"frame"].unique().astype(int).tolist())

    def frames(self,split):
        self.guard(split)
        return list(range(int(self.counts.loc[split,"usable_last_frame"])+1))

    def make_cache(self,split):
        self.guard(split)
        if split not in self.cache:
            self.cache[split]=FrameCache(self.root/self.spec.loc[split,"video_path"],len(self.frames(split)),
                self.root/"roi_cache"/split,self.cfg["storage"])
            if abs(self.cache[split].info["fps"]-self.counts.loc[split,"fps"])>.01:
                raise ValueError("Video FPS mismatch")
            save_json(self.out/f"{split}_cache.json",self.cache[split].info)
        return self.cache[split]

    def refs(self,split):
        self.guard(split)
        if split not in self.reference:
            rows=[]
            for r in self.manifest.loc[(self.manifest.split==split)&(self.manifest.form=="full")].itertuples():
                for line in (self.root/r.petrack_label_path).read_text().splitlines():
                    cls,x,y,w,h=map(float,line.split())
                    rows.append((r.frame,(x-w/2)*4000,(y-h/2)*3000,(x+w/2)*4000,(y+h/2)*3000,1.))
            self.reference[split]=restrict_approach(pd.DataFrame(rows,columns=DET),self.coef)
        return self.reference[split]

    def dataset(self,form,box):
        import yaml
        folder=self.root/"dataset_views"/f"{form}_{box}"
        descriptor=folder/"data.yaml"
        if descriptor.exists(): return descriptor
        sub=self.manifest.loc[(self.manifest.form==form)&self.manifest.split.isin(["train","validation"])]
        for row in sub.itertuples():
            split="val" if row.split=="validation" else "train"
            image=self.root/row.image_path
            label=self.root/(row.tight_label_path if box=="019" else row.petrack_label_path)
            for kind, src in [("images",image),("labels",label)]:
                path=folder/kind/split/src.name
                path.parent.mkdir(parents=True,exist_ok=True)
                os.link(src,path)
        descriptor.write_text(yaml.safe_dump(dict(path=str(folder),train="images/train",val="images/val",names={0:"head"})))
        return descriptor

    def setup_weights(self):
        from huggingface_hub import HfApi,hf_hub_download
        local=self.root/"data/weights/yolov8s.pt"
        self.weights["coco_v8s"]=local
        self.sources.append(dict(name="coco_v8s",path=str(local),sha256=sha(local),revision="local checkpoint"))
        repo="wesjos/YOLO-head-detection"
        revision=HfApi().model_info(repo).sha
        for name,file in [("wesjos_n","v8n-head.pt"),("wesjos_s","v8s-head.pt")]:
            w=Path(hf_hub_download(repo_id=repo,filename=file,revision=revision,cache_dir=self.root/"weights_cache"))
            self.weights[name]=w
            self.sources.append(dict(name=name,path=str(w),sha256=sha(w),revision=revision))
        pd.DataFrame(self.sources).to_csv(self.out/"checkpoint_provenance.csv",index=False)
        return self.weights

    def detect(self,name,split,detector,frames,variant="original"):
        self.guard(split)
        key=(name,split,variant)
        old,completed=self.det_cache.get(key,(pd.DataFrame(columns=DET),set()))
        missing=[f for f in frames if f not in completed]
        if missing:
            new=collect(detector,self.make_cache(split),missing,variant)
            old=new if not len(old) else pd.concat([old,new],ignore_index=True)
            completed.update(missing)
            self.det_cache[key]=(old,completed)
        return old.loc[old.frame.isin(frames)].copy()

    def score(self,name,split,dets,frames,variant="original",box_kind="head"):
        self.guard(split)
        gt=self.truth(split)
        selected=dets.loc[dets.conf>=self.cfg["operating_conf"]]
        position=detection_scores(gt,positions(selected,self.coef),frames,APPROACH)
        ref=self.refs(split)
        ref=ref.loc[ref.frame.isin(frames)]
        boxes=box_scores(ref,restrict_approach(dets,self.coef),frames,self.cfg["operating_conf"]) if box_kind=="head" else {}
        row=dict(name=name,split=split,colour=variant,frames=len(frames),box_kind=box_kind,**position,**boxes)
        self.results.append(row)
        pd.DataFrame(self.results).to_csv(self.out/"detection_metrics.csv",index=False)
        counts=in_box(gt,APPROACH).groupby("frame").size().reindex(frames,fill_value=0)
        bucket=np.digitize(counts,self.buckets,right=True)
        for index,label in enumerate(["low","medium","high"]):
            subset=counts.index[bucket==index].tolist()
            if subset:
                self.density.append(dict(name=name,split=split,colour=variant,bucket=label,frames=len(subset),
                    **detection_scores(gt,positions(selected,self.coef),subset,APPROACH)))
        pd.DataFrame(self.density).to_csv(self.out/"density_metrics.csv",index=False)
        return row

    def evaluate_detector(self,name,split,detector,variant="original",box_kind="head"):
        frames=self.sampled(split)
        return self.score(name,split,self.detect(name,split,detector,frames,variant),frames,variant,box_kind)

    def config_row(self, name, box, size="n", imgsz=640, form="crops", colour="A", lr=.001, epochs=None):
        return dict(name=name,box=box,size=size,imgsz=imgsz,form=form,colour=colour,lr=lr,epochs=epochs or self.cfg["epochs"])

    def train_one(self,conf,seed):
        from ultralytics import YOLO
        import albumentations as A
        name=f'{conf["name"]}_seed{seed}'
        data=self.dataset(conf["form"],conf["box"])
        model=YOLO(str(self.weights["wesjos_"+conf["size"]]))
        aug=conf["colour"]=="B"
        form_count=len(self.manifest.loc[(self.manifest.form==conf["form"])&self.manifest.split.ne("test")])
        estimate=form_count*960*960*3
        disk=shutil.disk_usage(self.root).free
        cache="ram" if estimate<.30*psutil.virtual_memory().available else "disk"
        if cache=="disk" and disk<estimate+4*2**30:
            raise OSError("Not enough disk for training image cache; free space or reduce configured runs")
        kwargs=dict(data=str(data),imgsz=conf["imgsz"],epochs=conf["epochs"],batch=self.cfg["batch960"] if conf["imgsz"]==960 else self.cfg["batch640"],
             device=0,workers=self.cfg["workers"],cache=cache,amp=True,seed=seed,deterministic=True,patience=self.cfg["patience"],
             optimizer="AdamW",lr0=conf["lr"],project=str(self.out/"training"),name=name,exist_ok=False,
             hsv_h=.04 if aug else 0.,hsv_s=.5 if aug else 0.,hsv_v=.3 if aug else 0.,
             augmentations=[A.ToGray(p=.25)] if aug else [],mosaic=0.,mixup=0.,fliplr=.5,
             plots=True,verbose=False,save=True,pretrained=True,max_det=500)
        save_json(self.out/"run_configs"/f"{name}.json",conf|{"seed":seed,"train_args":kwargs})
        start=time.perf_counter()
        model.train(**kwargs)
        path=Path(model.trainer.best)
        if not path.is_file(): raise OSError("No best checkpoint: "+str(path))
        del model
        import gc,torch
        gc.collect()
        torch.cuda.empty_cache()
        det=Detector(path,imgsz=conf["imgsz"],conf=self.cfg["min_conf"])
        score=self.evaluate_detector(name,"validation",det)
        record=conf|{"seed":seed,"run":name,"weight":str(path),"sha256":sha(path),"train_and_val_s":time.perf_counter()-start,
                     "val_position_f1_pct":score["f1_pct"],"val_pseudo_map50":score["pseudo_map50"]}
        self.trained.append(record)
        pd.DataFrame(self.trained).to_csv(self.out/"training_comparison.csv",index=False)
        del det
        gc.collect()
        torch.cuda.empty_cache()
        return record

    def train_configs(self,configs):
        for conf in configs:
            for seed in self.cfg["seeds"]:
                print("Training",conf["name"],"seed",seed,flush=True)
                self.train_one(conf,seed)
        return self.rank([c["name"] for c in configs])

    def rank(self,names):
        rows=pd.DataFrame(self.trained)
        rows=rows.loc[rows.name.isin(names)]
        grouped=rows.groupby("name",as_index=False).agg(seeds=("seed","nunique"),val_f1_mean=("val_position_f1_pct","mean"),
            val_f1_sd=("val_position_f1_pct","std"),val_map50_mean=("val_pseudo_map50","mean"))
        if len(grouped)!=len(names) or not (grouped.seeds==len(self.cfg["seeds"])).all() or grouped.val_f1_mean.isna().any():
            raise RuntimeError("Incomplete configuration comparison: no winner may be claimed")
        return grouped.sort_values(["val_f1_mean","val_map50_mean","name"],ascending=[False,False,True])

    def selected_row(self,name):
        return sorted([r for r in self.trained if r["name"]==name],key=lambda r:(-r["val_position_f1_pct"],-r["val_pseudo_map50"],r["seed"]))[0]

    def track_score(self,name,split,dets,params,stride=1,save_tracks=False):
        self.guard(split)
        frames=self.frames(split)
        trajectories=track(dets,frames,self.coef,params,stride)
        metrics=evaluate_trajectories(self.truth(split),trajectories,start_frame=frames[0],end_frame=frames[-1],
              approach_box=APPROACH,width_m=float(self.spec.loc[split,"width_m"]),fps=float(self.counts.loc[split,"fps"]),
              split=split,clip_id="full_usable",method=name,recording=self.spec.loc[split,"recording"])
        metrics["roi_partial_neck_density_diagnostic_mae_p_m2"]=metrics.pop("neck_density_mae_p_m2")
        metrics["neck_density_mae_p_m2"]=None
        metrics["neck_density_status"]="undefined: fixed ROI does not cover full x=0..2 m neck; exit x=1 m gate is covered by training mapping"
        row=dict(name=name,stride=stride,**params,**metrics)
        self.tracking.append(row)
        pd.DataFrame(self.tracking).to_csv(self.out/"tracking_metrics.csv",index=False)
        if save_tracks:
            trajectories.to_csv(self.out/f"{split}_{name}_stride{stride}_tracks.csv",index=False)
        return row

    def tune_tracker(self,row):
        detector=Detector(row["weight"],imgsz=row["imgsz"],conf=self.cfg["min_conf"])
        dets=self.detect(row["run"],"validation",detector,self.frames("validation"))
        candidates=[]
        for i,(high,low,new,match) in enumerate(self.cfg["tracker_grid"]):
            params=dict(high=high,low=low,new=new,match=match)
            metrics=self.track_score(f"grid{i}","validation",dets,params)
            candidates.append(dict(grid=i,**params,idf1=metrics["idf1"],f1=metrics["f1"],mota=metrics["mota"]))
        table=pd.DataFrame(candidates).sort_values(["idf1","f1","grid"],ascending=[False,False,True])
        table.to_csv(self.out/"tracker_validation_grid.csv",index=False)
        if pd.isna(table.iloc[0].idf1): raise ValueError("Undefined validation IDF1")
        return {k:float(table.iloc[0][k]) for k in ["high","low","new","match"]}

    def freeze(self,box,ranking,winner,tracker_params,colour_models):
        self.rank(ranking.name.tolist())
        freeze=dict(box=box,ranking=ranking.to_dict("records"),winner=winner,tracker=tracker_params,
            colour_models=colour_models,selection_recording=self.spec.loc["validation","recording"],position_gate_m=MATCH_DISTANCE_M,
            test_used_for_selection=False,baseline_tracker=self.cfg["baseline_tracker"],operating_conf=self.cfg["operating_conf"])
        save_json(self.out/"frozen_selection.json",freeze)
        self.frozen=True
        return freeze

    def failures(self, name, split, detector):
        import matplotlib.pyplot as plt
        frames=self.sampled(split)
        det=self.detect(name,split,detector,frames)
        det=det.loc[det.conf>=self.cfg["operating_conf"]]
        refs=self.refs(split)
        candidates=[]
        for f in frames:
            a=refs.loc[refs.frame==f]
            b=restrict_approach(det.loc[det.frame==f],self.coef)
            z=iou(a[["x1","y1","x2","y2"]],b[["x1","y1","x2","y2"]])
            ia,ib=linear_sum_assignment(np.where(z>=.5,1-z,1000)) if z.size else (np.array([],int),np.array([],int))
            ok=z[ia,ib]>=.5
            am=set(ia[ok]); bm=set(ib[ok])
            candidates.append((len(a)+len(b)-2*len(am),f,a.iloc[[i for i in range(len(a)) if i not in am]],b.iloc[[i for i in range(len(b)) if i not in bm]]))
        selected=sorted(candidates,key=lambda x:(-x[0],x[1]))[:6]
        fig,axes=plt.subplots(2,3,figsize=(15,12))
        manifest=[]
        for ax,(errors,f,a,b) in zip(axes.flat,selected):
            image=self.make_cache(split).get(f).copy()
            for boxes,col in [(a,(255,255,0)),(b,(0,0,255))]:
                for r in boxes.itertuples():
                    cv2.rectangle(image,(int(r.x1-ROI[0]),int(r.y1-ROI[1])),(int(r.x2-ROI[0]),int(r.y2-ROI[1])),col,3)
            ax.imshow(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
            ax.set_title(f"Frame {f}: {len(a)} missed / {len(b)} unmatched")
            ax.axis("off")
            manifest.append(dict(frame=f,missed=len(a),unmatched=len(b),matching="pseudo-box IoU 0.5"))
        fig.suptitle("Cyan: missed pseudo-reference; red: unmatched prediction")
        fig.tight_layout()
        fig.savefig(self.out/f"{split}_failure_grid.png",dpi=120)
        plt.close(fig)
        pd.DataFrame(manifest).to_csv(self.out/f"{split}_failure_grid.csv",index=False)

    def reference_speed(self,row,params):
        import torch
        detector=Detector(row["weight"],imgsz=row["imgsz"],conf=self.cfg["min_conf"])
        cache=self.make_cache("validation")
        frames=self.frames("validation")[:self.cfg["speed_frames"]]
        for f in frames[:3]: detector(cache.get(f))
        torch.cuda.synchronize()
        measurements=[]
        for stride in [1,2,3]:
            for rep in range(self.cfg["speed_repeats"]):
                torch.cuda.synchronize()
                start=time.perf_counter()
                rows=[]
                det_wall=0.
                for f in frames[::stride]:
                    im=cache.get(f)
                    a=time.perf_counter()
                    boxes=detector(im)
                    torch.cuda.synchronize()
                    det_wall+=time.perf_counter()-a
                    rows.extend((f,*b) for b in boxes)
                a=time.perf_counter()
                track(pd.DataFrame(rows,columns=DET),frames,self.coef,params,stride)
                tracking_wall=time.perf_counter()-a
                wall=time.perf_counter()-start
                calls=len(frames[::stride])
                measurements.append(dict(device=torch.cuda.get_device_name(0),scope="cached ROI to trajectories; excludes decode/cache creation and writing",
                   stride=stride,repeat=rep,source_frames=len(frames),detector_calls=calls,detector_wall_s=det_wall,
                   tracking_interpolation_s=tracking_wall,wall_s=wall,detector_fps=calls/det_wall,
                   output_fps=len(frames)/wall,rtf=len(frames)/25/wall))
        pd.DataFrame(measurements).to_csv(self.out/"gpu_reference_speed.csv",index=False)
        return pd.DataFrame(measurements)

    def export(self,row):
        from ultralytics import YOLO
        folder=self.out/"deployment"
        folder.mkdir()
        pt=folder/"selected.pt"
        shutil.copy2(row["weight"],pt)
        outputs=[]
        for fmt in ["onnx","openvino"]:
            try:
                file=YOLO(str(pt)).export(format=fmt,imgsz=row["imgsz"],batch=1,dynamic=False,device="cpu",simplify=False,nms=False)
                other=Detector(file,row["imgsz"],device="cpu",conf=self.cfg["min_conf"],batch_tiles=False)
                original=Detector(pt,row["imgsz"],device="cpu",conf=self.cfg["min_conf"],batch_tiles=False)
                pairs=[]
                for f in self.sampled("validation")[:3]:
                    im=self.make_cache("validation").get(f)
                    a,b=original(im),other(im)
                    z=iou(a[:,:4],b[:,:4])
                    ia,ib=linear_sum_assignment(1-z) if z.size else (np.array([],int),np.array([],int))
                    hits=z[ia,ib]>=.9
                    pairs.append(dict(format=fmt,frame=f,pt_count=len(a),export_count=len(b),matched_iou90=int(hits.sum()),
                                         mean_iou=float(z[ia,ib][hits].mean()) if hits.any() else np.nan,
                                         mean_conf_delta=float(np.abs(a[ia[hits],4]-b[ib[hits],4]).mean()) if hits.any() else np.nan))
                pd.DataFrame(pairs).to_csv(folder/f"{fmt}_parity.csv",index=False)
                outputs.append(dict(format=fmt,path=str(file),status="exported; consult parity rows, not CPU benchmark"))
            except Exception as exc:
                outputs.append(dict(format=fmt,status="not verified",error=repr(exc)))
        pd.DataFrame(outputs).to_csv(folder/"export_status.csv",index=False)
        save_json(folder/"deployment_config.json",row|{"pt_sha256":sha(pt),"roi":ROI,"tiles":TILES,"nms_iou":.5,
            "position_gate_m":MATCH_DISTANCE_M,"min_conf":self.cfg["min_conf"]})
        return pd.DataFrame(outputs)


def result_zip(out):
    out=Path(out)
    dest=out.with_suffix(".zip")
    with zipfile.ZipFile(dest,"x",zipfile.ZIP_DEFLATED,compresslevel=3,allowZip64=True) as z:
        for p in out.rglob("*"):
            if not p.is_file(): continue
            rel=p.relative_to(out)
            if rel.parts[0]=="training" and p.suffix not in {".csv",".png",".jpg",".yaml",".json"}: continue
            z.write(p,rel.as_posix())
    with zipfile.ZipFile(dest) as z:
        if z.testzip() is not None: raise OSError("Output ZIP CRC failed")
    return dest

class TinyLensDetector:
    def __init__(self, root, conf=.02):
        import onnxruntime as ort
        from huggingface_hub import HfApi,hf_hub_download
        repo="tinylens/head-detector-base"
        self.revision=HfApi().model_info(repo).sha
        self.path=hf_hub_download(repo_id=repo,filename="onnx/model_quantized.onnx",revision=self.revision,cache_dir=Path(root)/"weights_cache")
        opts=ort.SessionOptions()
        opts.intra_op_num_threads=min(4,os.cpu_count() or 1)
        self.session=ort.InferenceSession(str(self.path),sess_options=opts,providers=["CPUExecutionProvider"])
        self.conf=conf
        assert self.session.get_inputs()[0].name=="pixel_values"
        assert {o.name for o in self.session.get_outputs()}=={"scores","boxes"}

    def __call__(self,im):
        rows=[]
        for x,y,x2,y2 in TILES:
            crop=im[y-ROI[1]:y2-ROI[1],x-ROI[0]:x2-ROI[0]]
            rgb=cv2.cvtColor(cv2.resize(crop,(640,640)),cv2.COLOR_BGR2RGB)
            data=np.ascontiguousarray((rgb.astype(np.float32)/255).transpose(2,0,1)[None])
            scores,boxes=self.session.run(["scores","boxes"],{"pixel_values":data})
            assert scores.shape==(1,300,1) and boxes.shape==(1,300,4)
            scores=scores[0,:,0]
            box=boxes[0][scores>=self.conf]
            lo=np.clip(box[:,:2]-box[:,2:]/2,0,1)*[x2-x,y2-y]+[x,y]
            hi=np.clip(box[:,:2]+box[:,2:]/2,0,1)*[x2-x,y2-y]+[x,y]
            rows.extend(np.column_stack([lo,hi,scores[scores>=self.conf]]))
        return nms(rows)


def make_plots(study,ranking):
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(10,5))
    ordered=ranking.sort_values("val_f1_mean")
    ax.barh(ordered.name,ordered.val_f1_mean,xerr=ordered.val_f1_sd.fillna(0))
    ax.set(xlabel="Validation position F1 (%) at 0.50 m",xlim=(0,100))
    fig.tight_layout()
    fig.savefig(study.out/"validation_config_comparison.png",dpi=150)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,5))
    for row in study.trained:
        path=Path(row["weight"]).parents[1]/"results.csv"
        if not path.exists(): continue
        runs=pd.read_csv(path)
        runs.columns=runs.columns.str.strip()
        c=next((c for c in runs.columns if "train/box_loss" in c),None)
        if c: ax.plot(runs["epoch"],runs[c],label=row["run"],alpha=.75)
    ax.set(xlabel="Epoch",ylabel="Train box loss")
    ax.legend(fontsize=7,ncol=2)
    fig.tight_layout()
    fig.savefig(study.out/"training_box_loss.png",dpi=150)
    plt.close(fig)
    detections=pd.DataFrame(study.results)
    test=detections.loc[(detections.split=="test")&(detections.colour=="original")].sort_values("f1_pct")
    if len(test):
        fig,ax=plt.subplots(figsize=(10,6))
        ax.barh(test.name,test.f1_pct)
        ax.set(xlabel="Held-out position F1 (%) at 0.50 m",xlim=(0,100))
        fig.tight_layout()
        fig.savefig(study.out/"heldout_detection_comparison.png",dpi=150)
        plt.close(fig)
    tracking=pd.DataFrame(study.tracking)
    test=tracking.loc[tracking.split=="test"].copy() if len(tracking) else pd.DataFrame()
    if len(test):
        test["method_stride"]=test.name+" s"+test.stride.astype(str)
        fig,ax=plt.subplots(figsize=(10,6))
        ax.barh(test.method_stride,test.idf1*100)
        ax.set(xlabel="Held-out IDF1 (%) at 0.50 m",xlim=(0,100))
        fig.tight_layout()
        fig.savefig(study.out/"heldout_tracking_comparison.png",dpi=150)
        plt.close(fig)
