# A 몫(depth, cues) 결과 그림 2장. results/runs.csv만 읽는다.  python 결과정리/그림.py
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
R = list(csv.DictReader(open(HERE.parent / "results" / "runs.csv", encoding="utf-8")))
plt.rcParams.update({"font.family": "Malgun Gothic", "font.size": 11, "axes.unicode_minus": False})
T = 4.303  # t(0.975, df=2), seed 3개


def stat(tag, p, k):
    x = np.array([float(r[k]) for r in R if r["tag"] == tag and r["p"] == p])
    return x.mean(), T * x.std(ddof=1) / np.sqrt(len(x))


# 그림 1: 블록 하나만 풀었을 때 p=.99 보정 follow와 패치 없는 정확도
blocks = ["conv1", "layer1", "layer2", "layer3", "layer4"]
labels = ["첫 층", "layer1", "layer2", "layer3", "layer4"]
fol = [stat(f"part-{b}", "0.99", "follow_excess") for b in blocks]
acc = [stat(f"part-{b}", "0.99", "acc_none") for b in blocks]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
x = np.arange(len(blocks))
for a, vals, ref, title in ((ax[0], fol, (0.085, 0.364), "틀린 색을 따라간 비율 (보정)"),
                            (ax[1], acc, (0.762, 0.858), "패치 없는 사진 정확도")):
    a.bar(x, [v[0] for v in vals], yerr=[v[1] for v in vals], color="#2a4fa8", capsize=4, width=0.6)
    a.axhline(ref[0], color="#c0392b", ls="--", lw=1.4)
    a.axhline(ref[1], color="#555", ls=":", lw=1.6)
    a.text(len(blocks) - 0.45, ref[0], "LP", color="#c0392b", va="center", ha="left",
           bbox=dict(fc="white", ec="none", pad=1))
    a.text(len(blocks) - 0.45, ref[1], "전체 FT", color="#555", va="center", ha="left",
           bbox=dict(fc="white", ec="none", pad=1))
    a.set_xticks(x, labels)
    a.set_title(title)
    a.set_xlim(-0.6, len(blocks) + 0.6)
    a.spines[["top", "right"]].set_visible(False)
ax[0].set_ylim(0, 0.5)
ax[1].set_ylim(0.5, 0.92)
fig.tight_layout()
fig.savefig(HERE / "그림1_블록하나.png", dpi=160)

# 그림 2: 단서 종류별 LP vs FT (p=.99 보정 follow)
cues = [("색 패치", None), ("흑백 무늬 패치", "pattern"), ("전체 옅은 색조", "tint"), ("전체 옅은 줄무늬", "grating")]
lp = [(0.085, 0)] + [stat(f"lp-{c}", "0.99", "follow_excess") for _, c in cues[1:]]
ft = [(0.364, 0)] + [stat(f"ft-{c}", "0.99", "follow_excess") for _, c in cues[1:]]
fig, a = plt.subplots(figsize=(8, 3.8))
x = np.arange(len(cues))
a.bar(x - 0.2, [v[0] for v in lp], 0.38, yerr=[v[1] for v in lp], capsize=4, color="#c0392b", label="LP (몸통 얼림)")
a.bar(x + 0.2, [v[0] for v in ft], 0.38, yerr=[v[1] for v in ft], capsize=4, color="#2a4fa8", label="FT (전부 학습)")
for i, (l, f) in enumerate(zip(lp, ft)):
    a.text(i - 0.2, l[0] + l[1] + 0.015, f"{l[0]:.2f}", ha="center", fontsize=10)
    a.text(i + 0.2, f[0] + f[1] + 0.015, f"{f[0]:.2f}", ha="center", fontsize=10)
a.set_xticks(x, [c for c, _ in cues])
a.set_ylim(0, 0.85)
a.set_title("p=.99에서 틀린 단서를 따라간 비율 (보정)")
a.legend(frameon=False, loc="upper left")
a.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(HERE / "그림2_단서종류.png", dpi=160)
print("그림 2장 저장")
