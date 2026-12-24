# Object detection with YOLO11: African wildlife

[![tests](https://github.com/SUBHAM09713/object-detection-yolo/actions/workflows/tests.yml/badge.svg)](https://github.com/SUBHAM09713/object-detection-yolo/actions/workflows/tests.yml)

Fine-tuning YOLO11 to find **buffalo, elephants, rhinos and zebras** in 1,463 photos, the [African Wildlife dataset](https://docs.ultralytics.com/datasets/detect/african-wildlife/) (1,027 train / 220 val / 216 test). Four controlled experiments ask: how much does COCO pretraining help, does it matter whether COCO has seen the animal, how little data is enough, and is a bigger model worth it?

![example predictions](assets/examples/example_2.jpg)

## Results (216 held-out test images, 60 epochs each, same seed)

| Model | Training images | Params | mAP50-95 | mAP50 | Precision | Recall |
|---|---|---|---|---|---|---|
| YOLO11n from scratch | 1,027 | 2.6 M | 0.661 | 0.889 | 0.918 | 0.812 |
| YOLO11n, COCO-pretrained | **256 (25%)** | 2.6 M | 0.740 | 0.920 | 0.923 | 0.864 |
| **YOLO11n, COCO-pretrained** | 1,027 | 2.6 M | **0.806** | **0.961** | 0.952 | 0.908 |
| YOLO11s, COCO-pretrained | 1,027 | 9.4 M | 0.817 | 0.969 | 0.957 | 0.926 |

![mAP by experiment](assets/map_by_experiment.png)

1. **Pretraining is worth more than 4× the data.** With 256 training images the pretrained model (0.740) beats the from-scratch model trained on all 1,027 (0.661).
2. **It helps even for animals COCO has never seen.** COCO's 80 classes include elephant and zebra but not buffalo or rhino. The pretraining gain is the same for both groups:

   | Class | in COCO? | scratch | pretrained | gain |
   |---|---|---|---|---|
   | elephant | yes | 0.629 | 0.784 | +0.155 |
   | zebra | yes | 0.573 | 0.732 | +0.159 |
   | buffalo | **no** | 0.668 | 0.814 | +0.146 |
   | rhino | **no** | 0.773 | 0.895 | +0.122 |

   What transfers is the general skill of finding a large animal against savanna and putting a tight box around it, not knowledge of particular classes.
3. **The bigger model is barely better.** YOLO11s has 3.6× the parameters and adds +0.011 mAP50-95. For four classes and about 1,000 images, the nano model is the sensible choice.
4. **Zebras are the hardest** (0.73 mAP50-95), probably because they often stand in tight, overlapping herds, where tight boxes are hard to place.

Errors worth knowing about: in the example above the model also draws a **low-confidence (0.33) "buffalo" box** on the left edge. At the default 0.25 confidence threshold, partial animals at the edge of the frame can produce boxes like this. A higher threshold would drop them at some cost in recall. I didn't tune it here.

| | | |
|---|---|---|
| ![](assets/examples/example_1.jpg) | ![](assets/examples/example_3.jpg) | ![](assets/examples/example_4.jpg) |

## How it was run

* **Ultralytics YOLO11**, 640 px, 60 epochs, batch 16 (n) or 8 (s), seed 0, no early stopping. Training used the default Ultralytics augmentation (mosaic, HSV, flips, scale).
* The 25% subset is a fixed random sample of training images. Validation and test sets are identical for all runs.
* Every number is **test split, read once at the end**. The validation split was used only to pick the best epoch.
* Hardware: RTX 3050 laptop GPU (4 GB). The nano model trains in about 17 minutes, the small model in about 49.
* Inference time isn't compared here: other jobs were sharing the laptop during evaluation, so the per-image timings (6–11 ms) aren't a fair speed benchmark.

```bash
pip install -r requirements.txt
python -m src.run            # all four experiments (downloads the 100 MB dataset)
SMOKE=1 python -m src.run    # 2 epochs, to check the setup
pytest -q
```

Interrupted runs resume from their last epoch (`runs/<name>/weights/last.pt`), and finished experiments are skipped, because the laptop's Linux environment restarted twice during these runs.

**License.** Ultralytics YOLO is AGPL-3.0. This repo imports it, so if you build on this code, the AGPL applies to your project too.
