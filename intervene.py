# 개입 실험 두 가지 (2026-12-08). 몸통(backbone)은 새로 학습하지 않는다.
# [erase] 색 방향 지우기: 학습 이미지 2,000장에 색 10개를 모두 붙여 512차원 특징을 뽑고,
#   이미지별 평균을 뺀 차이를 모아 SVD한 위쪽 k개 방향(k=1,3,9)을 테스트 특징에서 뺀다. head는 그대로.
#   h' = h - (h - mu) V V^T, mu는 그 학습 특징의 평균.
#   대조: 무작위 직교 방향 k개(5번 평균), 전체 분산이 큰 방향 k개(PCA).
# [refit] head 다시 맞추기: 몸통을 얼린 채 p=0.10 학습 45,000장(원본 + 좌우 뒤집기)의 특징으로
#   Linear(512,10)을 새로 학습한다. LP와 같은 설정(SGD nesterov, lr 0.1, wd 5e-4, 15 epoch, warmup + cosine),
#   p=0.10 검증 5,000장으로 epoch를 고른다. 원래 LP 학습과 다른 점: 특징을 미리 뽑아 두므로
#   random crop이 없고 한 epoch가 90,000개다. ImageNet 몸통에 같은 절차를 돌린 imagenet_refit이
#   기존 LP p=0.10과 얼마나 다른지로 이 차이를 가늠한다.
# 지표 (테스트 10,000장): Match/Wrong/패치 없음 정확도, follow = P(Wrong에서 w 예측) - P(패치 없음에서 w 예측),
#   follow9 = 틀린 색 9개 평균(테스트 1,000장), dM, |v|, cos, |dh|/|h|.
import json
import math
import sys

import numpy as np
import torch
import torch.nn.functional as F

from common import DEV, RESULTS_DIR, RUNS_DIR, Splits, backbone_features, load_model, normalize, paste, upsample
from ig import ig_subsets

CL = torch.channels_last
SMOKE = "--smoke" in sys.argv
N_TE = 500 if SMOKE else 10000
N_DIR = 200 if SMOKE else 2000
N_TR = 2000 if SMOKE else 45000
SEEDS = (0,) if SMOKE else (0, 1, 2)
KS = (1, 3, 9)
FINAL = RUNS_DIR / "final"


@torch.no_grad()
def feats(model, x_u8, colors=None, flip=False, bs=500):
    out = []
    for i in range(0, len(x_u8), bs):
        x = upsample(x_u8[i:i + bs].float() / 255.0)
        if flip:
            x = x.flip(-1)
        if colors is not None:
            x = paste(x, colors[i:i + bs])
        out.append(backbone_features(model, normalize(x).contiguous(memory_format=CL)).float())
    return torch.cat(out)


def extract(model, data, seed):
    t = lambda a: torch.from_numpy(np.asarray(a)).to(DEV)
    y, w, x_te = t(data.y_te[:N_TE]), t(data.w_te[:N_TE]), data.x_te[:N_TE]
    c = dict(y=y, w=w, te_m=feats(model, x_te, y), te_w=feats(model, x_te, w), te_n=feats(model, x_te))
    idx = t(np.sort(np.random.default_rng(20261208).choice(len(data.y_tr), N_DIR, replace=False)))
    xd = data.x_tr[idx]
    c["dir"] = torch.stack([feats(model, xd, torch.full((N_DIR,), k, device=DEV)) for k in range(10)], 1)
    s = ig_subsets(data.y_te)[0]
    s = t(s[:100] if SMOKE else s)
    xa = data.x_te[s]
    c["all_y"] = t(data.y_te)[s]
    c["all"] = torch.stack([feats(model, xa, torch.full((len(s),), k, device=DEV)) for k in range(10)], 1)
    c["all_n"] = feats(model, xa)
    s_tr, x_tr = t(data.train_patches(0.10, seed)[:N_TR]), data.x_tr[:N_TR]
    c["tr"] = torch.cat([feats(model, x_tr, s_tr), feats(model, x_tr, s_tr, flip=True)])
    c["tr_y"] = t(data.y_tr[:N_TR]).repeat(2)
    c["va"] = feats(model, data.x_va, t(data.val_patches(0.10, seed)))
    c["va_y"] = t(data.y_va)
    return c


def metrics(c, W, b, P=None, mu=None):
    def lg(h):
        if P is not None:
            h = h - (h - mu) @ P
        return h @ W.T + b
    y, w = c["y"], c["w"]
    r = torch.arange(len(y), device=DEV)
    lm, lw, ln = lg(c["te_m"]), lg(c["te_w"]), lg(c["te_n"])
    pm, pw, pn = lm.argmax(1), lw.argmax(1), ln.argmax(1)
    dM = (lw[r, w] - lw[r, y]) - (lm[r, w] - lm[r, y])
    ya = c["all_y"]
    cols = torch.arange(10, device=DEV)[None].expand(len(ya), 10)
    wrong = cols != ya[:, None]
    pa = lg(c["all"].reshape(-1, 512)).reshape(len(ya), 10, 10).argmax(2)
    pna = lg(c["all_n"]).argmax(1)
    f9 = (((pa == cols) & wrong).float().sum() - ((pna[:, None] == cols) & wrong).float().sum()) / wrong.sum()
    v, dh = W[w] - W[y], c["te_w"] - c["te_m"]
    if P is not None:
        dh = dh - dh @ P
    cos = (v * dh).sum(1) / (v.norm(dim=1) * dh.norm(dim=1) + 1e-12)
    f = lambda z: float(z.float().mean())
    return dict(acc_match=f(pm == y), acc_wrong=f(pw == y), acc_none=f(pn == y),
                follow=f(pw == w) - f(pn == w), follow9=float(f9), dM=f(dM),
                v=f(v.norm(dim=1)), cos=f(cos), dh_rel=f(dh.norm(dim=1) / c["te_m"].norm(dim=1)))


def directions(c):
    H = c["dir"]
    D = (H - H.mean(1, keepdim=True)).reshape(-1, 512)
    _, S, Vc = torch.linalg.svd(D, full_matrices=False)
    mu = H.reshape(-1, 512).mean(0)
    _, _, Vg = torch.linalg.svd(H.reshape(-1, 512) - mu, full_matrices=False)
    energy = (S ** 2).cumsum(0) / (S ** 2).sum()
    return Vc, Vg, mu, energy


def erase(c, W, b):
    Vc, Vg, mu, energy = directions(c)
    out = dict(base=metrics(c, W, b))
    gen = torch.Generator(device=DEV)
    gen.manual_seed(20261208)
    for k in KS:
        out[f"color{k}"] = metrics(c, W, b, Vc[:k].T @ Vc[:k], mu)
        out[f"var{k}"] = metrics(c, W, b, Vg[:k].T @ Vg[:k], mu)
        rs = []
        for _ in range(5):
            Q, _ = torch.linalg.qr(torch.randn(512, k, device=DEV, generator=gen))
            rs.append(metrics(c, W, b, Q @ Q.T, mu))
        out[f"rand{k}"] = {m: float(np.mean([r[m] for r in rs])) for m in rs[0]}
        out[f"energy{k}"] = float(energy[k - 1])
    return out


def refit(c, seed, lr=0.1, wd=5e-4, epochs=15, bs=256):
    torch.manual_seed(seed)
    fc = torch.nn.Linear(512, 10).to(DEV)
    X, Y = c["tr"], c["tr_y"]
    n = len(Y)
    opt = torch.optim.SGD(fc.parameters(), lr=lr, momentum=0.9, nesterov=True, weight_decay=wd)
    steps = math.ceil(n / bs)
    total, warm = epochs * steps, steps
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda t: (t + 1) / warm if t < warm else 0.5 * (1 + math.cos(math.pi * (t - warm) / max(1, total - warm))))
    gen = torch.Generator(device=DEV)
    gen.manual_seed(seed)
    best, state = -1.0, None
    for _ in range(epochs):
        perm = torch.randperm(n, device=DEV, generator=gen)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            loss = F.cross_entropy(fc(X[idx]), Y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        with torch.no_grad():
            va = float((fc(c["va"]).argmax(1) == c["va_y"]).float().mean())
        if va >= best:
            best, state = va, (fc.weight.detach().clone(), fc.bias.detach().clone())
    return state[0], state[1], best


def head_of(name):
    m, _ = load_model(FINAL / name)
    return m.to(memory_format=CL), m.fc.weight.detach(), m.fc.bias.detach()


def main():
    data = Splits()
    out = {}
    m, _, _ = head_of("lp_p0.99_s0")  # LP의 몸통은 ImageNet 그대로다
    c = extract(m, data, 0)
    for s in SEEDS:
        _, W, b = head_of(f"lp_p0.99_s{s}")
        out[f"lp_p0.99_s{s}"] = dict(erase=erase(c, W, b))
        _, W, b = head_of(f"lp_p0.10_s{s}")
        out[f"lp_p0.10_s{s}"] = dict(orig=metrics(c, W, b))
        W2, b2, va = refit(c, s)
        out[f"imagenet_refit_s{s}"] = dict(refit=dict(metrics(c, W2, b2), val=va))
        print("done imagenet backbone, head seed", s, flush=True)
    del c, m
    for grp in ("ft_p0.99", "ft_p0.10"):
        for s in SEEDS:
            m, W, b = head_of(f"{grp}_s{s}")
            c = extract(m, data, s)
            W2, b2, va = refit(c, s)
            out[f"{grp}_s{s}"] = dict(orig=metrics(c, W, b), erase=erase(c, W, b),
                                      refit=dict(metrics(c, W2, b2), val=va))
            print("done", grp, s, flush=True)
            del c, m
            torch.cuda.empty_cache()
    name = "intervene_smoke.json" if SMOKE else "intervene.json"
    (RESULTS_DIR / name).write_text(json.dumps(out, indent=1))

    cols = ("acc_none", "acc_wrong", "acc_match", "follow", "follow9", "dM", "cos", "v")

    def row(label, ds):
        print(f"  {label:14s}" + "".join(f"{np.mean([d[k] for d in ds]):10.3f}" for k in cols))

    print(f"\n{'':16s}" + "".join(f"{k:>10s}" for k in cols))
    for grp in ("lp_p0.99", "ft_p0.99", "ft_p0.10"):
        print(grp)
        rs = [out[f"{grp}_s{s}"]["erase"] for s in SEEDS]
        row("원래", [r["base"] for r in rs])
        for k in KS:
            for kind in ("color", "rand", "var"):
                row(f"{kind} k={k}", [r[f"{kind}{k}"] for r in rs])
        print(f"  색 방향 k개가 차지하는 색 변동 비율: " + ", ".join(
            f"k={k} {np.mean([r[f'energy{k}'] for r in rs]):.3f}" for k in KS))
    print("head 다시 맞추기")
    row("LP p=.10 기존", [out[f"lp_p0.10_s{s}"]["orig"] for s in SEEDS])
    row("ImageNet 재학습", [out[f"imagenet_refit_s{s}"]["refit"] for s in SEEDS])
    for grp in ("ft_p0.10", "ft_p0.99"):
        row(f"{grp} 원래", [out[f"{grp}_s{s}"]["orig"] for s in SEEDS])
        row(f"{grp} 재학습", [out[f"{grp}_s{s}"]["refit"] for s in SEEDS])


if __name__ == "__main__":
    main()
