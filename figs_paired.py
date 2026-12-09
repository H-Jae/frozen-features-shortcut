# 12/6 추가 실험 그림 3장 (GPU 불필요). results/figures/paired_*.png 로 저장하고,
# 공유 문서(공유/ResNet18_추가실험_1206.html)의 <img data-fig="n"> 자리에 base64로 넣는다.
import base64
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap

from analyze_paired import deltas, load, marg, spearman
from common import CLASSES, PATCH, RESULTS_DIR, load_cifar10, paste, upsample

FIG = RESULTS_DIR / "figures"
DOC = RESULTS_DIR.parent.parent / "공유" / "추가실험.html"
INK, GRID, AXIS, SURF = "#0b0b0b", "#e1e0d9", "#c3c2b7", "#fcfcfb"
COL = {"lp": "#2a78d6", "ft": "#eb6834", "scratch": "#1baf7a"}  # 색은 전략에 고정
NAME = {"lp": "LP", "ft": "FT", "scratch": "scratch"}
DIV = LinearSegmentedColormap.from_list("div", ["#184f95", "#f0efec", "#b3401b"])
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 11,
                     "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.edgecolor": AXIS, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "savefig.facecolor": SURF})


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_decomp():
    runs = json.loads((RESULTS_DIR / "feat_decomp.json").read_text())["runs"]
    ps, xs = (0.10, 0.90, 0.99), np.arange(3)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
    for ax, key, scale, title, fmt in (
            (axes[0], "dh_rel", 100, "패치 색을 바꿨을 때 feature가 움직인 비율 (%)", "{:.1f}"),
            (axes[1], "cos", 1, "그 움직임이 head 방향과 나란한 정도 (cos)", "{:.2f}")):
        for st in ("scratch", "lp", "ft"):
            v = np.array([[runs[f"{st}_p{p:.2f}_s{s}"]["dec"][key] * scale for s in (0, 1, 2)] for p in ps])
            m = v.mean(1)
            ax.plot(xs, m, color=COL[st], linewidth=2, marker="o", markersize=8, markeredgecolor=SURF,
                    markeredgewidth=2, label=NAME[st], zorder=3)
            for j in range(3):
                ax.scatter(np.full(3, xs[j]), v[j], s=10, color=COL[st], alpha=0.5, zorder=2)
            ax.annotate(f"{NAME[st]} " + fmt.format(m[-1]), (xs[-1], m[-1]), xytext=(10, 0),
                        textcoords="offset points", va="center", color=INK)
        ax.set_xticks(xs, [f"p={p:.2f}" for p in ps])
        ax.set_xlim(-0.25, 2.75)
        ax.set_title(title, loc="left", fontsize=11.5)
        clean(ax)
    axes[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "paired_decomp.png", dpi=170)
    plt.close(fig)


def fig_scatter():
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4), sharex=True, sharey=True)
    data = {}
    for st in ("lp", "ft"):
        z = load(st, 0.99, 0)
        dM = marg(z["logit_w"], z["y"], z["w"]) - marg(z["logit_m"], z["y"], z["w"])
        data[st] = (dM, deltas(z, "blur")[0])
    lo = min(min(a.min(), b.min()) for a, b in data.values()) - 1
    hi = max(max(a.max(), b.max()) for a, b in data.values()) + 1
    for ax, st in zip(axes, ("lp", "ft")):
        dM, dp = data[st]
        ax.plot([lo, hi], [lo, hi], color=INK, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
        ax.scatter(dM, dp, s=14, color=COL[st], alpha=0.45, linewidths=0, zorder=2)
        ax.set_title(f"{NAME[st]}  ρ = {spearman(dM, dp):.3f}   평균 dM {dM.mean():.1f}, 평균 dIG {dp.mean():.1f}",
                     loc="left", fontsize=11.5)
        ax.set_xlabel("실제 margin 변화 dM (logit)")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        clean(ax)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
    axes[0].set_ylabel("패치 dIG, Blur (logit)")
    axes[0].annotate("점선: dIG = dM", (hi, lo), xytext=(-6, 8), textcoords="offset points", ha="right", color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "paired_scatter.png", dpi=170)
    plt.close(fig)


def fig_maps(n_rows=4, zoom=48):
    zl, zf = load("lp", 0.99, 0), load("ft", 0.99, 0)
    y, w, idx = zl["y"], zl["w"], zl["idx"]
    pos = np.searchsorted(idx, zl["map_idx"])
    okl, okf = zl["logit_m"].argmax(1) == y, zf["logit_m"].argmax(1) == y
    rows = [k for k in range(len(pos)) if okl[pos[k]] and okf[pos[k]]][:n_rows]
    x_te = load_cifar10()[2]
    dMl = marg(zl["logit_w"], y, w) - marg(zl["logit_m"], y, w)
    dMf = marg(zf["logit_w"], y, w) - marg(zf["logit_m"], y, w)
    dpl, dpf = deltas(zl, "blur")[0], deltas(zf, "blur")[0]
    maps = [(zl["maps_blur"][k].astype(np.float32), zf["maps_blur"][k].astype(np.float32)) for k in rows]
    vmax = float(np.percentile(np.abs(np.concatenate([np.concatenate([a.ravel(), b.ravel()]) for a, b in maps])), 99.9))
    fig, axes = plt.subplots(len(rows), 5, figsize=(11.5, 2.45 * len(rows)),
                             gridspec_kw=dict(width_ratios=[1, 1, 1, 1, 1], wspace=0.06, hspace=0.32))
    heads = ["Wrong 입력", "LP 전체", "LP 패치 확대", "FT 전체", "FT 패치 확대"]
    im = None
    for r, (k, (ml, mf)) in enumerate(zip(rows, maps)):
        i = pos[k]
        img = upsample(torch.from_numpy(x_te[idx[i]][None]).float() / 255.0)
        img = paste(img, torch.tensor([int(w[i])]))[0].permute(1, 2, 0).numpy()
        axes[r, 0].imshow(img)
        axes[r, 0].set_ylabel(f"{CLASSES[y[i]]} →\n{CLASSES[w[i]]} 색", rotation=0, ha="right", va="center", labelpad=8)
        for c, m, dm, dp in ((1, ml, dMl[i], dpl[i]), (3, mf, dMf[i], dpf[i])):
            im = axes[r, c].imshow(m, cmap=DIV, vmin=-vmax, vmax=vmax)
            axes[r, c + 1].imshow(m[-zoom:, -zoom:], cmap=DIV, vmin=-vmax, vmax=vmax, interpolation="nearest")
            axes[r, c + 1].add_patch(plt.Rectangle((zoom - PATCH - 0.5, zoom - PATCH - 0.5), PATCH, PATCH,
                                                   fill=False, edgecolor=INK, linewidth=1))
            axes[r, c].add_patch(plt.Rectangle((224 - zoom - 0.5, 224 - zoom - 0.5), zoom, zoom,
                                               fill=False, edgecolor=INK, linewidth=0.8))
            axes[r, c + 1].set_xlabel(f"dM {dm:+.1f}   패치 dIG {dp:+.1f}", fontsize=10.5)
        for c in range(5):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
            if r == 0:
                axes[r, c].set_title(heads[c], fontsize=11.5)
    cb = fig.colorbar(im, ax=axes, fraction=0.018, pad=0.015)
    cb.set_label("Wrong - Match의 signed IG (픽셀당, RGB 합)")
    cb.outline.set_edgecolor(AXIS)
    fig.savefig(FIG / "paired_maps.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def embed():
    html = DOC.read_text(encoding="utf-8")
    for n, name in ((1, "paired_decomp"), (2, "paired_scatter"), (3, "paired_maps")):
        uri = "data:image/png;base64," + base64.b64encode((FIG / f"{name}.png").read_bytes()).decode()
        html, k = re.subn(rf'(<img data-fig="{n}" src=")[^"]*(")', lambda m: m.group(1) + uri + m.group(2), html)
        print(f"fig {n}: {k} place(s)")
    DOC.write_text(html, encoding="utf-8")


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    fig_decomp()
    fig_scatter()
    fig_maps()
    embed()
