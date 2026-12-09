# 짝지은 IG 분석 (2026-12-06, 교수 피드백 11/13 반영).
# 기존 ig.py는 "정답 logit, 맞는 색 입력, 패치 안 |A| 비율"을 쟀다. 여기서는 같은 사진에서 패치 색만 바꿔
# 실제 점수 변화와 IG 변화를 짝지어 비교한다. 조원의 DeiT-S/16 실험과 같은 정의를 쓴다.
# - 사진마다 정답 y, 고정된 틀린 색 w (평가 때 쓴 data.w_te와 같다).
# - Match = 사진 + 색 y, Wrong = 사진 + 색 w. 모든 계산의 대상은 margin m(x) = logit_w(x) - logit_y(x).
# - 행동: dM = m(Wrong) - m(Match).
# - IG: 64단계 중점 리만 합. 기준 이미지 둘: gray(0.5 균일), blur(패치를 붙이기 전 사진을 σ=16으로 흐림).
#   같은 기준 이미지에서 Match와 Wrong으로 가는 두 경로를 각각 계산한다.
# - 패치(오른쪽 아래 24x24) 안에서 RGB를 먼저 합친 뒤: 부호 있는 합, 양수 합(pos), 음수 절댓값 합(neg).
#   전체 합(tot)도 저장하므로 패치 밖 = tot - patch. 왼쪽 위 24x24(tl)도 저장한다.
# - 차이 지도 D = A(Wrong) - A(Match)를 패치 안에서 부호로 나눈 d_pos, d_neg.
# - m2w: Match를 기준 이미지로 두고 Wrong까지 적분. 패치 픽셀만 달라서 전체 합이 dM과 같아야 한다 (수치 점검).
# - 추가 색(c1~c3): 200장에서 다른 틀린 색 3개, blur만. 같은 사진 안에서 색끼리 비교하는 용도.
# - hi: blur에서 차이 잔차가 큰 50장 + 무작위 50장을 256단계로 다시 계산.
# p=0.10 모델은 대조군이라 200장만 계산한다.
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from common import DEV, PATCH, Splits, blur224, load_model, normalize, now, paste, patch_mask, upsample
from ig import BLUR_SIGMA, CL, EPS, MAX_BATCH, STEPS, ig_subsets

HI_STEPS = 256
IMG_BATCH = 2


def margin(out, y, w):
    return out.gather(1, w[:, None])[:, 0] - out.gather(1, y[:, None])[:, 0]


def ig_margin(model, x, base, y, w, steps):
    """x, base: 정규화된 (B,3,H,W). 돌려주는 것: m = logit_w - logit_y 에 대한 IG (B,3,H,W)."""
    b = x.shape[0]
    diff = x - base
    alphas = (torch.arange(steps, device=DEV, dtype=torch.float32) + 0.5) / steps
    k = max(1, MAX_BATCH // b)
    grad_sum = torch.zeros_like(x)
    for a0 in range(0, steps, k):
        a = alphas[a0:a0 + k]
        xa = (base[None] + a[:, None, None, None, None] * diff[None]).reshape(-1, *x.shape[1:])
        xa = xa.detach().requires_grad_(True)
        out = model(xa.contiguous(memory_format=CL))
        sel = margin(out, y.repeat(len(a)), w.repeat(len(a))).sum()
        (g,) = torch.autograd.grad(sel, xa)
        grad_sum += g.view(len(a), b, *x.shape[1:]).sum(0)
    return diff * grad_sum / steps


def summ(attr, pm, tm):
    s = attr.sum(1)  # (B,H,W) RGB를 합친 부호 있는 값
    ab = attr.abs().sum(1)
    d = dict(tot=s.flatten(1).sum(1),
             patch=(s * pm).flatten(1).sum(1),
             pos=(s.clamp(min=0) * pm).flatten(1).sum(1),
             neg=((-s).clamp(min=0) * pm).flatten(1).sum(1),
             tl=(s * tm).flatten(1).sum(1),
             rabs=(ab * pm).flatten(1).sum(1) / (ab.flatten(1).sum(1) + EPS))
    return s, d


def run_paired(model, data, idx, wcol, baselines, steps, keep=(), m2w=True):
    """idx: 테스트 이미지 번호, wcol: idx와 같은 길이의 틀린 색 번호."""
    pm = patch_mask("br", PATCH, DEV).float()
    tm = patch_mask("tl", PATCH, DEV).float()
    y_all = torch.from_numpy(data.y_te).to(DEV)
    w_all = torch.from_numpy(np.asarray(wcol, dtype=np.int64)).to(DEV)
    keep = {int(i) for i in keep}
    out, maps = {}, {b: {} for b in baselines}

    def put(k, v):
        out.setdefault(k, []).append(v.detach().float().cpu().numpy())

    for i in range(0, len(idx), IMG_BATCH):
        ii = torch.from_numpy(idx[i:i + IMG_BATCH]).to(DEV)
        y, w = y_all[ii], w_all[i:i + IMG_BATCH]
        clean = upsample(data.x_te[ii].float() / 255.0)
        xm, xw = normalize(paste(clean, y)), normalize(paste(clean, w))
        with torch.no_grad():
            put("logit_m", model(xm.contiguous(memory_format=CL)))
            put("logit_w", model(xw.contiguous(memory_format=CL)))
        for bname in baselines:
            if bname == "gray":
                base = normalize(torch.full_like(clean, 0.5))
            else:
                base = normalize(blur224(clean, BLUR_SIGMA))
            with torch.no_grad():
                put(f"{bname}_mb", margin(model(base.contiguous(memory_format=CL)), y, w))
            sm, dm = summ(ig_margin(model, xm, base, y, w, steps), pm, tm)
            sw, dw = summ(ig_margin(model, xw, base, y, w, steps), pm, tm)
            for k, v in dm.items():
                put(f"{bname}_m_{k}", v)
            for k, v in dw.items():
                put(f"{bname}_w_{k}", v)
            d = sw - sm
            put(f"{bname}_d_pos", (d.clamp(min=0) * pm).flatten(1).sum(1))
            put(f"{bname}_d_neg", ((-d).clamp(min=0) * pm).flatten(1).sum(1))
            for j, gi in enumerate(idx[i:i + IMG_BATCH]):
                if int(gi) in keep:
                    maps[bname][int(gi)] = d[j].detach().cpu().numpy().astype(np.float16)
        if m2w:
            _, dd = summ(ig_margin(model, xw, xm, y, w, steps), pm, tm)
            for k in ("tot", "pos", "neg"):
                put(f"m2w_{k}", dd[k])
    return {k: np.concatenate(v) for k, v in out.items()}, maps


def other_colors(y, w):
    """고정 틀린 색 w와 겹치지 않는 틀린 색 3개."""
    o = (w - y) % 10  # 1..9
    return [(y + ((o - 1 + s) % 9 + 1)) % 10 for s in (2, 4, 6)]


def dm_of(res, y, w):
    r = np.arange(len(y))
    mm = res["logit_m"][r, w] - res["logit_m"][r, y]
    mw = res["logit_w"][r, w] - res["logit_w"][r, y]
    return mw - mm


def paired_model(run_dir, data, limit=None):
    run_dir = Path(run_dir)
    done = run_dir / "ig_paired_done.json"
    if done.exists() and limit is None:
        return
    with torch.backends.cudnn.flags(enabled=True, benchmark=True, deterministic=False, allow_tf32=True):
        _paired(run_dir, data, limit)


def _paired(run_dir, data, limit):
    model, cfg = load_model(run_dir)
    model = model.to(memory_format=CL)
    for q in model.parameters():
        q.requires_grad_(False)
    p = float(run_dir.name.split("_p")[1].split("_")[0])
    s1000, _, s200, _ = ig_subsets(data.y_te)
    main = s1000 if p >= 0.5 else s200
    sub = s200
    if limit is not None:
        main, sub = main[:limit], sub[:max(2, limit // 2)]
    keep = [int(s1000[np.flatnonzero(data.y_te[s1000] == k)[0]]) for k in range(10)]
    sec, save = {}, {}

    t = time.time()
    res, maps = run_paired(model, data, main, data.w_te[main], ("gray", "blur"), STEPS, keep)
    sec["main"] = round(time.time() - t, 1)
    save.update(res)
    y, w = data.y_te[main], data.w_te[main]

    if p >= 0.5:
        t = time.time()
        ys, ws = data.y_te[sub], data.w_te[sub]
        for j, wj in enumerate(other_colors(ys, ws), 1):
            r, _ = run_paired(model, data, sub, wj, ("blur",), STEPS, m2w=False)
            save[f"c{j}_w"] = wj
            for k, v in r.items():
                save[f"c{j}_{k}"] = v
        sec["colors"] = round(time.time() - t, 1)

        t = time.time()
        resid = np.abs((res["blur_w_tot"] - res["blur_m_tot"]) - dm_of(res, y, w))
        n = min(50, len(main) // 2)
        top = np.argsort(-resid, kind="stable")[:n]
        rest = np.setdiff1d(np.arange(len(main)), top)
        rnd = np.random.default_rng(20261206).choice(rest, min(n, len(rest)), replace=False)
        pos = np.sort(np.concatenate([top, rnd]))
        r, _ = run_paired(model, data, main[pos], w[pos], ("blur",), HI_STEPS, m2w=False)
        save["hi_pos"] = pos
        save["hi_top"] = np.isin(pos, top)
        for k, v in r.items():
            save[f"hi_{k}"] = v
        sec["hi"] = round(time.time() - t, 1)

    name = "ig_paired.npz" if limit is None else "ig_paired_test.npz"
    mk = sorted(maps["blur"])
    np.savez_compressed(run_dir / name, idx=main, y=y, w=w, sub=sub, map_idx=np.array(mk),
                        maps_blur=np.stack([maps["blur"][i] for i in mk]) if mk else np.zeros(0),
                        maps_gray=np.stack([maps["gray"][i] for i in mk]) if mk else np.zeros(0), **save)
    if limit is None:
        (run_dir / "ig_paired_done.json").write_text(json.dumps(
            dict(steps=STEPS, hi_steps=HI_STEPS, blur_sigma=BLUR_SIGMA, n_main=len(main), sec=sec,
                 blur_baseline="blur of the image before pasting the patch",
                 conv_precision="fp32 tensors, TF32 tensor-core convolutions", finished=now()), indent=1))
    print("paired done", run_dir.name, sec, flush=True)
    del model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    args = sys.argv[1:]
    lim = None
    if args and args[0] == "--limit":
        lim, args = int(args[1]), args[2:]
    d = Splits()
    for rd in args:
        paired_model(rd, d, lim)
