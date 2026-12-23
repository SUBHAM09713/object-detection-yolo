import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LABELS = {"n_scratch": "YOLO11n\nfrom scratch", "n_pretrained_25": "YOLO11n pretrained\n25% of data",
          "n_pretrained": "YOLO11n pretrained\nall data", "s_pretrained": "YOLO11s pretrained\nall data"}
CLASSES = ["buffalo", "elephant", "rhino", "zebra"]
COLORS = {"buffalo": "#8c6d46", "elephant": "#7f7f7f", "rhino": "#4a6f8a", "zebra": "#222222"}


def experiments_chart(res, path):
    path.parent.mkdir(exist_ok=True)
    exps = [e for e in LABELS if e in res["experiments"]]
    x = np.arange(len(exps))
    w = 0.18
    fig, ax = plt.subplots(figsize=(7.6, 4), dpi=120)
    for i, c in enumerate(CLASSES):
        ax.bar(x + (i - 1.5) * w, [res["experiments"][e]["per_class"][c]["map50_95"] for e in exps], w,
               color=COLORS[c], label=c + (" (in COCO)" if c in ("elephant", "zebra") else " (not in COCO)"))
    for xi, e in zip(x, exps):
        v = res["experiments"][e]["map50_95"]
        ax.plot([xi - 2 * w, xi + 2 * w], [v, v], color="#c0392b", lw=2)
        ax.annotate(f"{v:.2f}", (xi + 2 * w, v), xytext=(3, 0), textcoords="offset points", fontsize=8,
                    color="#c0392b", va="center")
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[e] for e in exps], fontsize=8)
    ax.set_ylabel("test mAP@0.5:0.95")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=.3)
    ax.legend(frameon=False, fontsize=7, ncol=4, loc="upper left")
    ax.set_title("Bars: per class.  Red line: mean over classes.", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
