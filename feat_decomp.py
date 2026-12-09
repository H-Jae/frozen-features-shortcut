# 왜 FT가 틀린 색을 더 따라가나: 점수 변화를 몸통(특징)과 분류기(head)로 나눠 본다 (2026-12-06).
# 마지막 층이 선형이라 다음 식이 정확히 성립한다 (bias는 빼면 사라진다).
#   dM = m(Wrong) - m(Match) = (W_w - W_y) · (h_wrong - h_match) = |v| * |dh| * cos
#   v = W_w - W_y (분류기가 w와 y를 가르는 방향), dh = 패치 색을 바꿨을 때 512차원 특징이 움직인 양.
# - |dh|, |dh|/|h_match| : 몸통이 패치 색에 얼마나 반응하나
# - cos                  : 그 움직임이 분류기가 보는 방향과 얼마나 나란한가
# - |v|                  : 분류기 가중치 크기
# - gap = -m(Match)      : 뒤집히려면 넘어야 하는 출발 격차
# LP는 몸통이 ImageNet 그대로라 |dh|가 모든 LP 모델에서 같다. LP끼리의 차이는 분류기에서만 나온다.
# 같이 계산: 저장된 test_logits.npz(10,000장)로 scratch·LP·FT 세 방식의 행동 지표 (GPU 불필요).
import json
from pathlib import Path

import numpy as np
import torch

from common import DEV, RESULTS_DIR, RUNS_DIR, Splits, backbone_features, load_model, normalize, paste, upsample
from ig import ig_subsets

T2 = 4.302653
PS, SEEDS, STRATS = (0.10, 0.90, 0.99), (0, 1, 2), ("scratch", "lp", "ft")


def behavior(run_dir, y, w):
    z = np.load(run_dir / "test_logits.npz")
    pm, pw, pn = (z[k].argmax(1) for k in ("match", "wrong", "none"))
    return dict(acc_match=float((pm == y).mean()), acc_wrong=float((pw == y).mean()), acc_none=float((pn == y).mean()),
                psr=float((pm != pw).mean()), to_wrong_class=float(((pm != pw) & (pw == w)).mean()),
                to_other=float(((pm != pw) & (pw != w)).mean()),
                follow_corrected=float((pw == w).mean() - (pn == w).mean()))


@torch.no_grad()
def decomp(run_dir, data, idx):
    model, _ = load_model(run_dir)
    W = model.fc.weight.detach()
    y = torch.from_numpy(data.y_te[idx]).to(DEV)
    w = torch.from_numpy(data.w_te[idx]).to(DEV)
    hm, hw, lm, lw = [], [], [], []
    for i in range(0, len(idx), 250):
        ii = torch.from_numpy(idx[i:i + 250]).to(DEV)
        clean = upsample(data.x_te[ii].float() / 255.0)
        for col, hs, ls in ((y[i:i + 250], hm, lm), (w[i:i + 250], hw, lw)):
            h = backbone_features(model, normalize(paste(clean, col)))
            hs.append(h)
            ls.append(model.fc(h))
    hm, hw, lm, lw = (torch.cat(a) for a in (hm, hw, lm, lw))
    r = torch.arange(len(idx), device=DEV)
    v = W[w] - W[y]
    dh = hw - hm
    dM = (lw[r, w] - lw[r, y]) - (lm[r, w] - lm[r, y])
    gap = -(lm[r, w] - lm[r, y])
    nv, ndh, nh = v.norm(dim=1), dh.norm(dim=1), hm.norm(dim=1)
    cos = (v * dh).sum(1) / (nv * ndh + 1e-12)
    check = ((v * dh).sum(1) - dM).abs().max().item()
    ok = lm.argmax(1) == y
    out = dict(dM=dM.mean().item(), dh=ndh.mean().item(), h=nh.mean().item(), dh_rel=(ndh / nh).mean().item(),
               v=nv.mean().item(), cos=cos.mean().item(), gap=gap.mean().item(), gap_ok=gap[ok].mean().item(),
               over=(dM > gap).float().mean().item(), identity_err=check,
               W_norm=W.norm().item())
    del model
    torch.cuda.empty_cache()
    return out


def ci(d):
    d = np.asarray(d, float)
    hw = T2 * d.std(ddof=1) / np.sqrt(len(d))
    return [float(d.mean()), float(d.mean() - hw), float(d.mean() + hw)]


def main():
    data = Splits()
    s1000 = ig_subsets(data.y_te)[0]
    runs = {}
    for st in STRATS:
        for p in PS:
            for s in SEEDS:
                rd = RUNS_DIR / "final" / f"{st}_p{p:.2f}_s{s}"
                runs[rd.name] = dict(beh=behavior(rd, data.y_te, data.w_te), dec=decomp(rd, data, s1000))
                print("done", rd.name, flush=True)
    mean, contrast = {}, {}
    for p in PS:
        for st in STRATS:
            rs = [runs[f"{st}_p{p:.2f}_s{s}"] for s in SEEDS]
            mean[f"{st}_p{p:.2f}"] = {f"{g}.{k}": float(np.mean([r[g][k] for r in rs]))
                                      for g in ("beh", "dec") for k in rs[0][g]}
        for a, b, name in (("ft", "lp", "freeze: FT-LP"), ("ft", "scratch", "pretrain: FT-scratch")):
            contrast[f"p{p:.2f} {name}"] = {
                f"{g}.{k}": ci([runs[f"{a}_p{p:.2f}_s{s}"][g][k] - runs[f"{b}_p{p:.2f}_s{s}"][g][k] for s in SEEDS])
                for g, k in (("beh", "psr"), ("beh", "to_wrong_class"), ("beh", "follow_corrected"), ("beh", "acc_wrong"),
                             ("dec", "dM"), ("dec", "dh_rel"), ("dec", "cos"), ("dec", "v"), ("dec", "gap"))}
    (RESULTS_DIR / "feat_decomp.json").write_text(json.dumps(dict(runs=runs, mean=mean, contrast=contrast), indent=1))
    names = list(mean)
    print(f"\n{'':22s}" + "".join(f"{n:>14s}" for n in names))
    for k in mean[names[0]]:
        print(f"{k:22s}" + "".join(f"{mean[n][k]:14.3f}" for n in names))
    print()
    for name, d in contrast.items():
        for k, (m, lo, hi) in d.items():
            print(f"{name:28s} {k:22s} {m:+8.3f} [{lo:+8.3f}, {hi:+8.3f}]")


if __name__ == "__main__":
    main()
