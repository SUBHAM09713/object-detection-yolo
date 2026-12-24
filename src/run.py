"""Fine-tune YOLO11 on the African Wildlife dataset and evaluate on its held-out test split.

Dataset (downloaded by Ultralytics on first use): 1,463 photos with boxes for 4 animals -
buffalo, elephant, rhino, zebra - split 1,027 train / 220 val / 216 test.
COCO, the dataset the pretrained weights come from, has elephant and zebra classes but no
buffalo or rhino, so this also shows how much pretraining helps for classes it never saw.

Experiments (all 640 px, same epochs, the epoch kept is the one with the best validation mAP):
  n_pretrained     YOLO11n from COCO weights, all training images
  n_scratch        YOLO11n from random weights, all training images
  n_pretrained_25  YOLO11n from COCO weights, a random 25% of training images
  s_pretrained     YOLO11s (3.5x larger) from COCO weights, all training images

Usage:  python -m src.run          (SMOKE=1: 2 epochs, n_pretrained only)
Writes results/metrics.json and the charts in assets/.
"""

import json
import os
import random
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SMOKE = os.environ.get("SMOKE") == "1"
EPOCHS = 2 if SMOKE else 60
CLASSES = ["buffalo", "elephant", "rhino", "zebra"]
EXPERIMENTS = {
    "n_pretrained": ("yolo11n.pt", 1.0),
    "n_scratch": ("yolo11n.yaml", 1.0),
    "n_pretrained_25": ("yolo11n.pt", 0.25),
    "s_pretrained": ("yolo11s.pt", 1.0),
}


def dataset_root():
    """Make Ultralytics download the dataset (if needed) and return its folder."""
    from ultralytics.data.utils import check_det_dataset
    info = check_det_dataset("african-wildlife.yaml")
    return Path(info["path"]), info


def subset_yaml(fraction, seed=0):
    """A data.yaml whose training list is a random fraction of the training images
    (val and test unchanged)."""
    root, info = dataset_root()
    if fraction >= 1.0:
        return "african-wildlife.yaml"
    imgs = sorted((root / "images" / "train").glob("*.jpg"))
    random.Random(seed).shuffle(imgs)
    keep = imgs[: int(len(imgs) * fraction)]
    out = ROOT / "data"
    out.mkdir(exist_ok=True)
    lst = out / f"train_{int(fraction * 100)}.txt"
    lst.write_text("\n".join(str(p) for p in keep))
    y = out / f"african-wildlife-{int(fraction * 100)}.yaml"
    y.write_text(f"path: {root}\ntrain: {lst}\nval: images/val\ntest: images/test\n"
                 f"names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES)))
    return str(y)


def evaluate(model, data):
    m = model.val(data=data, split="test", imgsz=640, batch=16, conf=0.001, iou=0.6, plots=False, verbose=False)
    per_class = {CLASSES[c]: {"map50_95": round(float(m.box.maps[c]), 4)} for c in range(len(CLASSES))}
    for i, c in enumerate(m.box.ap_class_index):
        per_class[CLASSES[int(c)]].update({"map50": round(float(m.box.ap50[i]), 4),
                                           "precision": round(float(m.box.p[i]), 4),
                                           "recall": round(float(m.box.r[i]), 4)})
    return {"map50_95": round(float(m.box.map), 4), "map50": round(float(m.box.map50), 4),
            "precision": round(float(m.box.mp), 4), "recall": round(float(m.box.mr), 4),
            "per_class": per_class,
            "speed_ms_per_image": {k: round(float(v), 2) for k, v in m.speed.items()}}


def main():
    from ultralytics import YOLO
    root, info = dataset_root()
    counts = {s: len(list((root / "images" / s).glob("*.jpg"))) for s in ["train", "val", "test"]}
    res = {"images": counts, "epochs": EPOCHS, "experiments": {}}
    print(res, flush=True)
    names = ["n_pretrained"] if SMOKE else list(EXPERIMENTS)
    for name in names:
        weights, frac = EXPERIMENTS[name]
        done = ROOT / "results" / f"exp_{name}.json"
        if done.exists() and not SMOKE:          # finished in an earlier session
            res["experiments"][name] = json.loads(done.read_text())
            continue
        data = subset_yaml(frac)
        run_dir = ROOT / "runs" / name
        log = run_dir / "results.csv"
        epochs_done = max(0, len(log.read_text().splitlines()) - 1) if log.exists() else 0
        if not SMOKE and (run_dir / "weights" / "last.pt").exists() and 0 < epochs_done < EPOCHS:
            # interrupted (laptop restart): carry on from the last saved epoch
            print(f"resuming {name} from epoch {epochs_done}", flush=True)
            YOLO(str(run_dir / "weights" / "last.pt")).train(resume=True)
        else:
            model = YOLO(weights)
            model.train(data=data, epochs=EPOCHS, imgsz=640, batch=16 if "11n" in weights else 8, seed=0,
                        deterministic=True, workers=2,  # 2, not 4: the laptop has 7.6 GB RAM shared with other services
                        project=str(ROOT / "runs"), name=name, exist_ok=True,
                        plots=False, verbose=False, patience=0)
        # ultralytics logs cumulative training seconds per epoch, which survives a resume
        train_min = round(float(log.read_text().splitlines()[-1].split(",")[1]) / 60, 1)
        best = YOLO(str(ROOT / "runs" / name / "weights" / "best.pt"))
        r = evaluate(best, "african-wildlife.yaml")
        r.update({"train_minutes": train_min, "train_images": int(counts["train"] * frac) if frac < 1 else counts["train"],
                  "parameters_m": round(sum(p.numel() for p in best.model.parameters()) / 1e6, 2)})
        res["experiments"][name] = r
        if not SMOKE:
            done.parent.mkdir(exist_ok=True)
            done.write_text(json.dumps(r, indent=2))
        print(name, {k: v for k, v in r.items() if k != "per_class"}, flush=True)
        if name == "n_pretrained" and not SMOKE:
            # a few test images with predictions, for the README
            out = ROOT / "assets" / "examples"
            out.mkdir(parents=True, exist_ok=True)
            imgs = sorted((root / "images" / "test").glob("*.jpg"))[::45][:4]
            for p in imgs:
                best.predict(str(p), conf=0.25, save=True, project=str(ROOT / "runs"), name="examples",
                             exist_ok=True, verbose=False)
            for f in (ROOT / "runs" / "examples").glob("*.jpg"):
                shutil.copy(f, out / f.name)

    d = ROOT / "results"
    d.mkdir(exist_ok=True)
    (d / ("metrics_smoke.json" if SMOKE else "metrics.json")).write_text(json.dumps(res, indent=2))
    if not SMOKE:
        from src.plots import experiments_chart
        experiments_chart(res, ROOT / "assets" / "map_by_experiment.png")
    print("YOLO_DONE", flush=True)


if __name__ == "__main__":
    main()
