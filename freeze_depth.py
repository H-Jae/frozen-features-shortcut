# 얼리는 깊이 바꾸기 (2026-12-08). p=0.99, FT 설정(lr 0.03, wd 5e-4, 10 epoch) 그대로, 푸는 범위만 바꾼다.
#   head : fc만 학습 (나머지는 얼리고 eval 모드)            <- 점검용. 몸통이 ImageNet과 같아야 한다.
#   l4   : layer4 + fc만 학습 (conv1~layer3은 얼리고 eval 모드, BatchNorm 통계도 고정)
#   전체 : 기존 runs/final/ft_p0.99_s* (다시 학습하지 않는다)
# 결과: runs/depth/<cond>_p0.99_s<seed>/, results/freeze_depth.json
# 점검: 얼린 부분의 모든 텐서(BatchNorm running 통계 포함)가 torchvision ImageNet 가중치와 완전히 같은지 비교한다.
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
import torchvision

from common import DEV, RESULTS_DIR, RUNS_DIR, Splits, build_model, load_model, make_train_batch, normalize, now, paste, upsample
from feat_decomp import decomp
from ig import ig_subsets
from train import CL, val_metrics

COND = {"head": ("fc.",), "l4": ("layer4.", "fc.")}
P, LR, WD, EPOCHS, BATCH, SEEDS = 0.99, 0.03, 5e-4, 10, 256, (0, 1, 2)


def set_mode(model, cond):
    model.eval()
    if cond == "l4":
        model.layer4.train()


def forward(model, x, cond):
    with torch.no_grad():
        x = model.maxpool(model.relu(model.bn1(model.conv1(x))))
        x = model.layer3(model.layer2(model.layer1(x)))
        if cond == "head":
            x = torch.flatten(model.avgpool(model.layer4(x)), 1)
    if cond == "l4":
        x = torch.flatten(model.avgpool(model.layer4(x)), 1)
    return model.fc(x)


def train_depth(cond, seed, data):
    out_dir = RUNS_DIR / "depth" / f"{cond}_p{P:.2f}_s{seed}"
    if (out_dir / "done.json").exists():
        return out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(dict(
        strategy="ft", cond=cond, trainable=COND[cond], p=P, seed=seed, lr=LR, wd=WD, epochs=EPOCHS, batch=BATCH,
        optimizer="SGD(momentum=0.9, nesterov=True)", schedule="1-epoch linear warmup + cosine to 0",
        precision="bf16 autocast", frozen="eval mode, no grad", started=now()), indent=1))
    torch.manual_seed(seed)
    np.random.seed(seed)
    n = len(data.y_tr)
    s_tr = torch.from_numpy(data.train_patches(P, seed)).to(DEV)
    s_va = torch.from_numpy(data.val_patches(P, seed)).to(DEV)
    y_tr = torch.from_numpy(data.y_tr).to(DEV)
    y_va = torch.from_numpy(data.y_va).to(DEV)
    model = build_model("ft", seed).to(DEV).to(memory_format=CL)
    for name, q in model.named_parameters():
        q.requires_grad = name.startswith(COND[cond])
    opt = torch.optim.SGD([q for q in model.parameters() if q.requires_grad], lr=LR, momentum=0.9,
                          nesterov=True, weight_decay=WD)
    steps = math.ceil(n / BATCH)
    total, warm = EPOCHS * steps, steps
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda t: (t + 1) / warm if t < warm else 0.5 * (1 + math.cos(math.pi * (t - warm) / max(1, total - warm))))
    gen = torch.Generator(device=DEV)
    gen.manual_seed(seed)
    log, best, best_ep, t0 = [], -1.0, 0, time.time()
    for ep in range(1, EPOCHS + 1):
        set_mode(model, cond)
        perm = torch.randperm(n, device=DEV, generator=gen)
        for i in range(0, n, BATCH):
            idx = perm[i:i + BATCH]
            x = make_train_batch(data.x_tr[idx], s_tr[idx], gen).contiguous(memory_format=CL)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = forward(model, x, cond)
            loss = F.cross_entropy(logits.float(), y_tr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        va_acc, va_loss = val_metrics(model, data, s_va, y_va)
        log.append(dict(epoch=ep, val_acc=va_acc, val_loss=va_loss))
        if va_acc >= best:
            best, best_ep = va_acc, ep
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, out_dir / "best.pt")
        print(f"[{now()}] {out_dir.name} ep{ep}/{EPOCHS} val_acc={va_acc:.4f}", flush=True)
    (out_dir / "log.json").write_text(json.dumps(log, indent=1))
    (out_dir / "done.json").write_text(json.dumps(dict(best_val_acc=best, best_epoch=best_ep, epochs=EPOCHS,
                                                       total_sec=round(time.time() - t0, 1), finished=now()), indent=1))
    del model, opt
    torch.cuda.empty_cache()
    return out_dir


def frozen_check(run_dir, cond):
    ref = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1).state_dict()
    st = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
    bad = [k for k in ref if not k.startswith(COND[cond]) and not torch.equal(ref[k], st[k])]
    changed = [k for k in ref if k.startswith(COND[cond]) and not k.startswith("fc.") and not torch.equal(ref[k], st[k])]
    return dict(frozen_tensors=sum(not k.startswith(COND[cond]) for k in ref), frozen_changed=len(bad),
                frozen_changed_names=bad[:5], trainable_changed=len(changed))


@torch.no_grad()
def behavior(run_dir, data):
    model, _ = load_model(run_dir)
    model = model.to(memory_format=CL)
    y = torch.from_numpy(data.y_te).to(DEV)
    w = torch.from_numpy(data.w_te).to(DEV)
    outs = {k: [] for k in "mwn"}
    for i in range(0, len(y), 500):
        clean = upsample(data.x_te[i:i + 500].float() / 255.0)
        for k, x in (("m", paste(clean, y[i:i + 500])), ("w", paste(clean, w[i:i + 500])), ("n", clean)):
            outs[k].append(model(normalize(x).contiguous(memory_format=CL)).argmax(1))
    pm, pw, pn = (torch.cat(outs[k]) for k in "mwn")
    f = lambda z: float(z.float().mean())
    del model
    torch.cuda.empty_cache()
    return dict(acc_match=f(pm == y), acc_wrong=f(pw == y), acc_none=f(pn == y), psr=f(pm != pw),
                to_wrong_class=f((pm != pw) & (pw == w)), follow_corrected=f(pw == w) - f(pn == w))


def main():
    data = Splits()
    s1000 = ig_subsets(data.y_te)[0]
    runs = {}
    for cond in ("head", "l4"):
        for s in SEEDS:
            rd = train_depth(cond, s, data)
            runs[rd.name] = dict(check=frozen_check(rd, cond), beh=behavior(rd, data), dec=decomp(rd, data, s1000),
                                 val=json.loads((rd / "done.json").read_text()))
            print("evaluated", rd.name, runs[rd.name]["check"], flush=True)
    old = json.loads((RESULTS_DIR / "feat_decomp.json").read_text())["runs"]
    for st in ("lp", "ft"):
        for s in SEEDS:
            runs[f"{st}_p0.99_s{s}"] = old[f"{st}_p0.99_s{s}"]
    (RESULTS_DIR / "freeze_depth.json").write_text(json.dumps(runs, indent=1))
    keys = [("beh", "acc_none"), ("beh", "acc_wrong"), ("beh", "follow_corrected"), ("beh", "psr"),
            ("dec", "dh_rel"), ("dec", "cos"), ("dec", "v"), ("dec", "dM"), ("dec", "gap")]
    print(f"\n{'':22s}" + "".join(f"{k:>18s}" for _, k in keys))
    for label, pre in (("LP (기존, lr 0.1)", "lp"), ("head만 (lr 0.03)", "head"), ("layer4 + head", "l4"), ("전체 FT (기존)", "ft")):
        rs = [runs[f"{pre}_p0.99_s{s}"] for s in SEEDS]
        print(f"{label:22s}" + "".join(f"{np.mean([r[g][k] for r in rs]):18.3f}" for g, k in keys))


if __name__ == "__main__":
    main()
