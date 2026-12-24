"""Prepare local recording-disjoint pseudo-labels and visual-review evidence.

Raw video is decoded once per recording. Every fifth usable source frame is
cached at native resolution; the training-only camera fit uses green hat
components from those same cached samples. No training or external transfer.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from evaluate_unified import ROOT, OUT, APPROACH, MATCH_DISTANCE_M, SPLITS, load_ground_truth, write_new
from mapping import features, rough_world_to_pixel, pixels_to_world, MAPPING

SPLIT_PATH = ROOT / "data/splits/recordings.csv"
STRIDE = 5
HEAD_M = 0.24
FULL_W, FULL_H = 960, 720
TILE = 960
OVERLAP = 192
QUALITY = 92


def component_boxes(image):
    """Same colour filter as the historical detector; retain component bounds."""
    mask = cv2.inRange(cv2.cvtColor(image, cv2.COLOR_BGR2HSV), (35, 70, 70), (80, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    _, _, stats, centres = cv2.connectedComponentsWithStats(mask)
    keep = (stats[:, cv2.CC_STAT_AREA] > 600) & (stats[:, cv2.CC_STAT_AREA] < 8000)
    keep[0] = False
    x, y, w, h, _ = stats[keep].T
    return np.column_stack([x, y, x+w, y+h]).astype(float), centres[keep]


def save_image(path, image, quality=QUALITY):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, quality]):
        raise OSError(f"Could not write new image {path}")


def relative(path):
    return Path(path).relative_to(ROOT).as_posix()


def pairs(a, b, gate):
    if not len(a) or not len(b):
        return np.array([], dtype=int), np.array([], dtype=int)
    d = cdist(a, b)
    penalty = (min(d.shape) + 1) * (gate + 1)
    r, c = linear_sum_assignment(np.where(d <= gate, d, penalty))
    valid = d[r, c] <= gate
    return r[valid], c[valid]


def cache_recording(spec, cache, stride):
    gt = load_ground_truth(ROOT / spec.trajectory_path)
    groups = {int(f): g[["id", "x", "y"]].to_numpy() for f, g in gt.groupby("frame")}
    cap = cv2.VideoCapture(str(ROOT / spec.video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {spec.recording}")
    fps, width, height, reported = cap.get(5), int(cap.get(3)), int(cap.get(4)), int(cap.get(7))
    if (width, height, fps) != (4000, 3000, 25.0):
        raise ValueError(f"Unexpected source geometry {spec.recording}: {width}x{height} at {fps}")
    rows, components, frame = [], [], 0
    while cap.grab():
        if frame % stride == 0 and frame in groups:
            ok, image = cap.retrieve()
            if not ok:
                print(f"Skipped undecodable sampled frame {spec.recording} {frame}", flush=True)
            else:
                path = cache / spec.recording / f"{frame:06d}.jpg"
                save_image(path, image, 95)
                bounds, centres = component_boxes(image)
                for box, centre in zip(bounds, centres):
                    components.append([spec.recording, frame, *box, *centre])
                people = groups[frame]
                approach = ((people[:, 1] >= APPROACH[0]) & (people[:, 1] <= APPROACH[1])
                            & (people[:, 2] >= APPROACH[2]) & (people[:, 2] <= APPROACH[3]))
                rows.append({"recording": spec.recording, "split": spec.split, "frame": frame,
                             "native_path": relative(path), "gt_count": len(people),
                             "approach_count": int(approach.sum()), "hat_count": len(centres)})
        frame += 1
        if frame % 250 == 0:
            print(f"Decode {spec.recording}: {frame}/{reported}, {len(rows)} cached frames", flush=True)
    cap.release()
    stats = {"recording": spec.recording, "split": spec.split, "reported_video_frames": reported,
             "decodable_video_frames": frame, "gt_last_frame": int(gt.frame.max()),
             "usable_last_frame": min(frame - 1, int(gt.frame.max())), "sampled_images": len(rows),
             "stride": stride, "width_px": width, "height_px": height, "fps": fps,
             "partial_video": frame < reported}
    print(stats, flush=True)
    return pd.DataFrame(rows), pd.DataFrame(components, columns=["recording", "frame", "x1", "y1", "x2", "y2", "cx", "cy"]), stats


def fit_train(frames, components, train_gt):
    """Fit only from the training recording; rough initial camera guess."""
    ids = sorted(frames.loc[frames.frame % 40 == 0, "frame"].tolist())
    samples = []
    for f in ids:
        hats = components.loc[components.frame.eq(f), ["cx", "cy"]].to_numpy()
        world = train_gt.loc[train_gt.frame.eq(f), ["x", "y"]].to_numpy()
        samples.append((hats, world))
    assigned = []
    for hats, world in samples:
        i, j = pairs(hats, rough_world_to_pixel(world), 40)
        assigned.append((hats[i], world[j]))
    stages = []
    for gate in (0.30, 0.20, 0.15, 0.12, 0.12):
        px = np.vstack([p[0] for p in assigned])
        world = np.vstack([p[1] for p in assigned])
        coef, _, rank, _ = np.linalg.lstsq(features(px), world, rcond=None)
        if rank != 10:
            raise RuntimeError("Training-only calibration lacks full polynomial rank")
        assigned = []
        for hats, people in samples:
            i, j = pairs(pixels_to_world(hats, coef), people, gate)
            assigned.append((hats[i], people[j]))
        stages.append({"gate_m": gate, "pairs": int(sum(len(p[0]) for p in assigned)), "rank": int(rank)})
    px = np.vstack([p[0] for p in assigned])
    world = np.vstack([p[1] for p in assigned])
    coef, _, rank, _ = np.linalg.lstsq(features(px), world, rcond=None)
    if rank != 10:
        raise RuntimeError("Final training-only calibration rank deficient")
    residual = np.linalg.norm(pixels_to_world(px, coef) - world, axis=1)
    details = {"recording": SPLIT_TRAIN, "fit_frames": ids, "pairs_used": len(px),
               "people_in_fit_frames": int(sum(len(w) for _, w in samples)), "stages": stages,
               "median_training_fit_residual_m": float(np.median(residual)),
               "p95_training_fit_residual_m": float(np.quantile(residual, .95)),
               "coefficients": coef.tolist(),
               "initialisation": "existing rough camera estimate; no old polynomial coefficients used for fitting"}
    return coef, details


SPLIT_TRAIN = next(k for k, v in SPLITS.items() if v == "train")


def inverse(xy, coef):
    """Vectorized Newton inverse; report residual and reject non-convergence."""
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    if not len(xy):
        return xy.copy(), np.empty(0, dtype=bool)
    px = rough_world_to_pixel(xy)
    active = np.isfinite(px).all(axis=1)
    for _ in range(16):
        current = np.where(active[:, None], px, 0.0)
        err = pixels_to_world(current, coef) - xy
        j = np.stack([(pixels_to_world(current + q, coef) - pixels_to_world(current - q, coef)) / 2
                      for q in (np.array([1., 0.]), np.array([0., 1.]))], axis=-1)
        det = j[:, 0, 0]*j[:, 1, 1] - j[:, 0, 1]*j[:, 1, 0]
        valid = active & np.isfinite(det) & (np.abs(det) > 1e-10)
        delta = np.zeros_like(px)
        delta[valid, 0] = (j[valid, 1, 1]*err[valid, 0] - j[valid, 0, 1]*err[valid, 1]) / det[valid]
        delta[valid, 1] = (-j[valid, 1, 0]*err[valid, 0] + j[valid, 0, 0]*err[valid, 1]) / det[valid]
        px[valid] -= np.clip(delta[valid], -200, 200)
        active &= valid
    error = np.linalg.norm(pixels_to_world(np.where(active[:, None], px, 0.0), coef) - xy, axis=1)
    return px, active & (error < 0.05)


def projected_boxes(xy, coef, width, height):
    centre, ok = inverse(xy, coef)
    corner_pixels = []
    for dx in (-HEAD_M/2, HEAD_M/2):
        for dy in (-HEAD_M/2, HEAD_M/2):
            projected, valid = inverse(xy + [dx, dy], coef)
            ok &= valid
            corner_pixels.append(projected)
    corners = np.stack(corner_pixels)
    lo, hi = corners.min(axis=0), corners.max(axis=0)
    boxes = np.column_stack([lo, hi])
    inside = ((centre[:, 0] >= 0) & (centre[:, 0] < width) &
              (centre[:, 1] >= 0) & (centre[:, 1] < height))
    clipped = boxes.copy()
    clipped[:, [0, 2]] = np.clip(clipped[:, [0, 2]], 0, width)
    clipped[:, [1, 3]] = np.clip(clipped[:, [1, 3]], 0, height)
    valid = ok & inside & np.isfinite(clipped).all(axis=1) & (clipped[:, 2] > clipped[:, 0]) & (clipped[:, 3] > clipped[:, 1])
    return clipped[valid], centre[valid], valid


def camera_roi(coef):
    """Bounding pixel rectangle for the train-declared approach plus neck."""
    grid = np.stack(np.meshgrid(np.linspace(APPROACH[0], 1.1, 31),
                                np.linspace(APPROACH[2], APPROACH[3], 31)), -1).reshape(-1, 2)
    px, valid = inverse(grid, coef)
    if not valid.all():
        raise RuntimeError("Training ROI does not invert reliably")
    lo = np.maximum(np.floor(px.min(axis=0) - 80), [0, 0]).astype(int)
    hi = np.minimum(np.ceil(px.max(axis=0) + 80), [4000, 3000]).astype(int)
    return int(lo[0]), int(lo[1]), int(hi[0]), int(hi[1])


def anchors(start, end, image_size):
    length = end - start
    first = max(0, min(start, image_size - TILE))
    last = max(first, min(end - TILE, image_size - TILE))
    if length <= TILE:
        return [first]
    return sorted(set(list(range(first, last, TILE - OVERLAP)) + [last]))


def tile_rectangles(roi):
    x0, y0, x1, y1 = roi
    return [(x, y, x + TILE, y + TILE)
            for y in anchors(y0, y1, 3000) for x in anchors(x0, x1, 4000)]


def crop_boxes(boxes, rect):
    """Keep boxes with >=35% of their original area visible in the crop."""
    x0, y0, x1, y1 = rect
    if not len(boxes):
        return boxes.copy().reshape(0, 4)
    b = boxes - np.array([x0, y0, x0, y0])
    clipped = b.copy()
    clipped[:, [0, 2]] = np.clip(clipped[:, [0, 2]], 0, x1-x0)
    clipped[:, [1, 3]] = np.clip(clipped[:, [1, 3]], 0, y1-y0)
    old_area = (b[:, 2]-b[:, 0])*(b[:, 3]-b[:, 1])
    new_area = (clipped[:, 2]-clipped[:, 0])*(clipped[:, 3]-clipped[:, 1])
    keep = (new_area >= 0.35 * old_area) & (clipped[:, 2]-clipped[:, 0] >= 8) & (clipped[:, 3]-clipped[:, 1] >= 8)
    return clipped[keep]


def save_labels(path, boxes, w, h):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        for x1, y1, x2, y2 in boxes:
            f.write(f"0 {(x1+x2)/(2*w):.8f} {(y1+y2)/(2*h):.8f} {(x2-x1)/w:.8f} {(y2-y1)/h:.8f}\n")


def write_form(base, form, sample, image, primary, secondary, rect, key, full=False):
    x0, y0, x1, y1 = rect
    cropped = image[y0:y1, x0:x1]
    labels = crop_boxes(primary, rect)
    hats = crop_boxes(secondary, rect)
    w, h = x1-x0, y1-y0
    if full:
        cropped = cv2.resize(cropped, (FULL_W, FULL_H), interpolation=cv2.INTER_AREA)
        scale = np.array([FULL_W/w, FULL_H/h, FULL_W/w, FULL_H/h])
        labels, hats = labels*scale, hats*scale
        w, h = FULL_W, FULL_H
    name = f"{sample.recording}_{sample.frame:06d}_{key}"
    ip = base / form / "images" / sample.split / f"{name}.jpg"
    lp = base / form / "labels" / sample.split / f"{name}.txt"
    hp = base / form / "secondary_labels" / sample.split / f"{name}.txt"
    save_image(ip, cropped)
    save_labels(lp, labels, w, h)
    save_labels(hp, hats, w, h)
    return {"recording": sample.recording, "split": sample.split, "frame": sample.frame,
            "form": form, "tile": key, "source_x0": x0, "source_y0": y0, "source_x1": x1, "source_y1": y1,
            "image_width": w, "image_height": h, "image_path": relative(ip),
            "petrack_label_path": relative(lp), "hat_label_path": relative(hp),
            "petrack_boxes": len(labels), "hat_boxes": len(hats)}


def label_proxy(primary, hat_centres):
    """Visual-review proxy: count projected boxes containing any hat centre."""
    if not len(primary) or not len(hat_centres):
        return 0, 0
    inside = ((hat_centres[None, :, 0] >= primary[:, None, 0]) &
              (hat_centres[None, :, 0] <= primary[:, None, 2]) &
              (hat_centres[None, :, 1] >= primary[:, None, 1]) &
              (hat_centres[None, :, 1] <= primary[:, None, 3]))
    return int(inside.any(axis=1).sum()), int(inside.any(axis=0).sum())


def choose_review(frames):
    rows = []
    for recording, group in frames.groupby("recording", sort=False):
        sorted_frames = group.sort_values(["approach_count", "frame"])
        for bucket, indices, count in zip(("low", "medium", "high"), np.array_split(np.arange(len(sorted_frames)), 3), (3,4,3)):
            if len(indices) < count:
                raise ValueError("Insufficient samples for 30-frame review")
            for i in np.linspace(0, len(indices)-1, count, dtype=int):
                sample = sorted_frames.iloc[int(indices[i])]
                rows.append({"recording": recording, "split": sample.split, "frame": int(sample.frame),
                             "density_bucket": bucket, "approach_count": int(sample.approach_count)})
    return pd.DataFrame(rows)


def annotated(image, boxes, hats, roi, title):
    x0,y0,x1,y1 = roi
    crop = image[y0:y1,x0:x1].copy()
    for group, colour in ((hats, (0, 190, 255)), (boxes, (255, 190, 30))):
        for ax,ay,bx,by in crop_boxes(group, roi).astype(int):
            cv2.rectangle(crop,(ax,ay),(bx,by),colour,2,cv2.LINE_AA)
    scale = 1150 / max(crop.shape[:2])
    crop = cv2.resize(crop, (round(crop.shape[1]*scale), round(crop.shape[0]*scale)), interpolation=cv2.INTER_AREA)
    header = np.full((70,crop.shape[1],3), 22, dtype=np.uint8)
    cv2.putText(header,title,(12,28),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2,cv2.LINE_AA)
    cv2.putText(header,"Cyan: PeTrack  |  Amber: green component",(12,56),cv2.FONT_HERSHEY_SIMPLEX,.58,(255,255,255),1,cv2.LINE_AA)
    return np.vstack([header,crop])


def sheets(review, checks):
    for (recording, split), group in review.groupby(["recording","split"],sort=False):
        panels = []
        for row in group.itertuples():
            image = cv2.imread(str(ROOT / row.review_path))
            h,w = image.shape[:2]
            factor = min(700/w, 700/h)
            thumb = cv2.resize(image,(round(w*factor),round(h*factor)),interpolation=cv2.INTER_AREA)
            panel = np.full((720,720,3), 25, dtype=np.uint8)
            panel[:thumb.shape[0],:thumb.shape[1]] = thumb
            panels.append(panel)
        while len(panels) % 2:
            panels.append(np.full((720,720,3),25,dtype=np.uint8))
        sheet = np.vstack([np.hstack(panels[i:i+2]) for i in range(0,len(panels),2)])
        save_image(checks / f"{split}_{recording}_grid.jpg", sheet, 94)


def run(output):
    if not output.resolve().is_relative_to(OUT.resolve()):
        raise ValueError("Output must be below verified_dec20")
    data = output / "label_data"
    checks = output / "label_checks"
    data.mkdir(parents=True, exist_ok=False)
    checks.mkdir(exist_ok=False)
    split = pd.read_csv(SPLIT_PATH)
    if dict(zip(split.recording,split.split)) != SPLITS:
        raise ValueError("Recording split differs from the frozen protocol")
    cv2.setNumThreads(4)
    all_frames, all_components, stats = [], [], []
    for row in split.itertuples():
        f, c, state = cache_recording(row, data / "native", STRIDE)
        all_frames.append(f)
        all_components.append(c)
        stats.append(state)
    frames = pd.concat(all_frames,ignore_index=True)
    components = pd.concat(all_components,ignore_index=True)
    write_new(pd.DataFrame(stats), output / "recording_decode_counts.csv")
    write_new(frames, output / "sampled_frames.csv")
    write_new(components, data / "hat_components.csv")
    gt = {r.recording: load_ground_truth(ROOT / r.trajectory_path) for r in split.itertuples()}
    coef, details = fit_train(frames.loc[frames.recording.eq(SPLIT_TRAIN)],
                             components.loc[components.recording.eq(SPLIT_TRAIN)],gt[SPLIT_TRAIN])
    roi = camera_roi(coef)
    rects = tile_rectangles(roi)
    old = np.asarray(json.loads(MAPPING.read_text(encoding="utf-8"))["coefficients"])
    x0,y0,x1,y1 = roi
    grid = np.stack(np.meshgrid(np.linspace(x0,x1,31),np.linspace(y0,y1,31)), -1).reshape(-1,2)
    change = np.linalg.norm(pixels_to_world(grid,coef)-pixels_to_world(grid,old),axis=1)
    details.update(roi_xyxy=roi, crop_size=TILE, overlap=OVERLAP, tile_rectangles=rects,
                   fixed_pixel_grid_points=len(grid), mapping_change_median_m=float(np.median(change)),
                   mapping_change_p95_m=float(np.quantile(change,.95)), mapping_change_max_m=float(change.max()))
    with (output / "mapping_train_only.json").open("x",encoding="utf-8") as f:
        json.dump(details,f,indent=2)
    write_new(pd.DataFrame([{k:v for k,v in details.items() if np.isscalar(v)}]),output / "mapping_fit_summary.csv")
    print("Training-only mapping", details["pairs_used"],"ROI",roi,"tiles",len(rects),"change",details["mapping_change_median_m"],flush=True)
    review = choose_review(frames)
    review_lookup = {(r.recording,r.frame):r for r in review.itertuples()}
    diagnostics, images, review_rows, mapping_diagnostics = [], [], [], []
    frame_groups = {stem:{int(f):g[["x","y"]].to_numpy() for f,g in t.groupby("frame")} for stem,t in gt.items()}
    comp_groups = {(s,int(f)):g for (s,f),g in components.groupby(["recording","frame"])}
    for idx, sample in enumerate(frames.itertuples()):
        image = cv2.imread(str(ROOT / sample.native_path))
        if image is None:
            raise RuntimeError("Cache unreadable")
        xy = frame_groups[sample.recording][sample.frame]
        primary, centers, valid = projected_boxes(xy,coef,4000,3000)
        comp = comp_groups.get((sample.recording,sample.frame),pd.DataFrame(columns=["x1","y1","x2","y2","cx","cy"]))
        hats = comp[["x1","y1","x2","y2"]].to_numpy(dtype=float)
        hat_centres = comp[["cx","cy"]].to_numpy(dtype=float)
        contains, contained = label_proxy(primary,hat_centres)
        dims = primary[:,2:] - primary[:,:2]
        diagnostics.append({"recording":sample.recording,"split":sample.split,"frame":sample.frame,
                            "petrack_positions":len(xy),"petrack_projected_boxes":len(primary),
                            "positions_rejected":int((~valid).sum()),"hat_component_boxes":len(hats),
                            "petrack_boxes_containing_hat_center":contains,"hat_centers_inside_petrack_box":contained,
                            "median_box_width_px":float(np.median(dims[:,0])) if len(dims) else None,
                            "median_box_height_px":float(np.median(dims[:,1])) if len(dims) else None})
        if sample.frame % 40 == 20:
            for name, c in [("train_only",coef),("historical_all_three",old)]:
                world = pixels_to_world(hat_centres,c)
                i,j = pairs(world,xy,MATCH_DISTANCE_M)
                errors = np.linalg.norm(world[i]-xy[j],axis=1)
                mapping_diagnostics.append({"recording":sample.recording,"split":sample.split,"frame":sample.frame,
                                            "mapping":name,"gt_positions":len(xy),"components":len(world),
                                            "matches_0p5m":len(i),"mean_error_m":float(errors.mean()) if len(errors) else None})
        images.append(write_form(data,"full",sample,image,primary,hats,(0,0,4000,3000),"full",True))
        for tile_id,rect in enumerate(rects):
            images.append(write_form(data,"crops",sample,image,primary,hats,rect,f"t{tile_id:02}"))
        key = (sample.recording,sample.frame)
        if key in review_lookup:
            pick = review_lookup[key]
            annotated_image = annotated(image,primary,hats,roi,f"{sample.split} | frame {sample.frame} | {pick.density_bucket} density | {pick.approach_count} approach")
            path = checks / f"{sample.split}_{pick.density_bucket}_{sample.frame:06d}.jpg"
            save_image(path,annotated_image,95)
            review_rows.append({**pick._asdict(),"review_path":relative(path),"petrack_boxes":len(primary),
                                "hat_components":len(hats),"petrack_boxes_containing_hat_center":contains})
        if (idx+1)%50==0:
            print(f"Labels and crops: {idx+1}/{len(frames)} source frames; {len(images)} images",flush=True)
    label_table = pd.DataFrame(diagnostics)
    image_table = pd.DataFrame(images)
    review_table = pd.DataFrame(review_rows).drop(columns=["Index"],errors="ignore")
    # Preserve prescribed density order rather than chronological source order.
    order = {"low":0,"medium":1,"high":2}
    review_table = review_table.assign(order=review_table.density_bucket.map(order)).sort_values(["split","order","frame"]).drop(columns="order")
    write_new(label_table, output/"label_quality_by_frame.csv")
    write_new(image_table, output/"training_image_manifest.csv")
    write_new(review_table, output/"label_review_manifest.csv")
    write_new(pd.DataFrame(mapping_diagnostics),output/"mapping_diagnostics.csv")
    summary = label_table.groupby(["recording","split"],as_index=False).agg(
        source_frames=("frame","count"),petrack_positions=("petrack_positions","sum"),
        projected_boxes=("petrack_projected_boxes","sum"),rejected_positions=("positions_rejected","sum"),
        hat_components=("hat_component_boxes","sum"),boxes_containing_hat_center=("petrack_boxes_containing_hat_center","sum"),
        hat_centers_inside_box=("hat_centers_inside_petrack_box","sum"))
    write_new(summary, output/"label_quality_summary.csv")
    write_new(image_table.groupby(["split","form"],as_index=False).agg(images=("image_path","count"),petrack_boxes=("petrack_boxes","sum"),hat_boxes=("hat_boxes","sum")),output/"training_data_counts.csv")
    sheets(review_table,checks)
    with (checks/"index.html").open("x",encoding="utf-8") as f:
        f.write("<!doctype html><meta charset='utf-8'><title>VisionEvac label review</title><style>body{font:16px Arial;background:#111;color:white;margin:25px}img{width:100%;max-width:1440px}a{color:#6de3ff}</style><h1>VisionEvac: 30-frame label review</h1><p>Cyan: PeTrack pseudo-label. Amber: green-hat component. Click a grid to zoom. The labels are not hand annotations.</p>")
        for stem, sp in review_table[["recording","split"]].drop_duplicates().itertuples(index=False,name=None):
            name=f"{sp}_{stem}_grid.jpg"
            f.write(f"<h2>{sp}: {stem}</h2><a href='{name}'><img src='{name}'></a><p>")
            for row in review_table.loc[review_table.recording.eq(stem)].itertuples():
                f.write(f"<a href='{Path(row.review_path).name}'>{row.density_bucket} {row.frame}</a> &nbsp; ")
            f.write("</p>")
    print("Review and data generation complete. No training was run.",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUT)
    args=parser.parse_args()
    run(args.output.resolve())
