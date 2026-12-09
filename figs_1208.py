# 12/8 새벽 실험 그림 1장. results/intervene.json, results/freeze_depth.json만 읽는다.  python figs_1208.py
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
I = json.loads((HERE / "results" / "intervene.json").read_text())
D = json.loads((HERE / "results" / "freeze_depth.json").read_text())
plt.rcParams.update({"font.family": "Malgun Gothic", "font.size": 11, "axes.unicode_minus": False})
m = lambda xs: float(np.mean(xs))

fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))

# (가) FT p=.99에서 색 방향을 k개 지울 때
E = [I[f"ft_p0.99_s{s}"]["erase"] for s in range(3)]
ks = [0, 1, 3, 9]
key = lambda k: "base" if k == 0 else f"color{k}"
for name, col, ls, lab in (("follow", "#c0392b", "-", "틀린 색 따라감"), ("acc_wrong", "#2a4fa8", "-", "틀린 색 붙인 사진 정확도"),
                           ("acc_none", "#555", "--", "패치 없는 사진 정확도")):
    ax[0].plot(ks, [m([e[key(k)][name] for e in E]) for k in ks], ls, color=col, marker="o", label=lab)
ax[0].plot(9, m([e["rand9"]["follow"] for e in E]), "x", color="#c0392b", ms=10, mew=2, label="무작위 방향 9개 (따라감)")
ax[0].set_xticks(ks)
ax[0].set_xlabel("지운 색 방향 수")
ax[0].set_ylim(0, 1)
ax[0].set_title("① 색 방향 지우기 (FT p=.99)")
ax[0].legend(frameon=False, fontsize=9, loc="lower left", bbox_to_anchor=(0.2, 0.27))

# (나) head 다시 맞추기: 패치 없는 정확도
labels = ["ImageNet 몸통\n+ 새 head", "FT p=.99\n원래", "FT p=.99 몸통\n+ 새 head", "FT p=.10 몸통\n+ 새 head"]
vals = [m([I[f"imagenet_refit_s{s}"]["refit"]["acc_none"] for s in range(3)]),
        m([I[f"ft_p0.99_s{s}"]["orig"]["acc_none"] for s in range(3)]),
        m([I[f"ft_p0.99_s{s}"]["refit"]["acc_none"] for s in range(3)]),
        m([I[f"ft_p0.10_s{s}"]["refit"]["acc_none"] for s in range(3)])]
wr = [m([I[f"imagenet_refit_s{s}"]["refit"]["acc_wrong"] for s in range(3)]),
      m([I[f"ft_p0.99_s{s}"]["orig"]["acc_wrong"] for s in range(3)]),
      m([I[f"ft_p0.99_s{s}"]["refit"]["acc_wrong"] for s in range(3)]),
      m([I[f"ft_p0.10_s{s}"]["refit"]["acc_wrong"] for s in range(3)])]
x = np.arange(4)
ax[1].bar(x - 0.2, vals, 0.38, color="#555", label="패치 없음")
ax[1].bar(x + 0.2, wr, 0.38, color="#2a4fa8", label="틀린 색 붙임")
for i in range(4):
    ax[1].text(i - 0.2, vals[i] + 0.01, f"{vals[i]:.3f}", ha="center", fontsize=9)
    ax[1].text(i + 0.2, wr[i] + 0.01, f"{wr[i]:.3f}", ha="center", fontsize=9)
ax[1].set_xticks(x, labels, fontsize=8.5)
ax[1].set_ylim(0.5, 1.02)
ax[1].set_title("② head만 p=.10 자료로 다시 맞추기")
ax[1].legend(frameon=False, fontsize=9, loc="upper left")

# (다) 얼리는 깊이
conds = [("lp", "LP\n(head, lr 0.1)"), ("head", "head만\n(lr 0.03)"), ("l4", "layer4\n+ head"), ("ft", "전체 FT")]
fo = [m([D[f"{c}_p0.99_s{s}"]["beh"]["follow_corrected"] for s in range(3)]) for c, _ in conds]
dh = [m([D[f"{c}_p0.99_s{s}"]["dec"]["dh_rel"] for s in range(3)]) for c, _ in conds]
x = np.arange(4)
ax[2].bar(x - 0.2, fo, 0.38, color="#c0392b", label="틀린 색 따라감")
ax[2].bar(x + 0.2, dh, 0.38, color="#8e9aaf", label="특징 이동 |dh|/|h|")
for i in range(4):
    ax[2].text(i - 0.2, fo[i] + 0.01, f"{fo[i]:.3f}", ha="center", fontsize=9)
    ax[2].text(i + 0.2, dh[i] + 0.01, f"{dh[i]:.3f}", ha="center", fontsize=9)
ax[2].set_xticks(x, [l for _, l in conds], fontsize=9)
ax[2].set_ylim(0, 0.55)
ax[2].set_title("③ 얼리는 깊이 (p=.99)")
ax[2].legend(frameon=False, fontsize=9, loc="upper left")

for a in ax:
    a.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
out = HERE / "results" / "fig_1208.png"
fig.savefig(out, dpi=150)
print(out)
