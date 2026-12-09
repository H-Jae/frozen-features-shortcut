# ig_paired.npz 집계 (GPU 불필요, numpy만 쓴다). 결과: results/ig_paired_summary.json + 화면 표.
# 용어: dM = m(Wrong) - m(Match), m = logit_w - logit_y. dIG = 패치 안 부호 있는 IG 합의 (Wrong - Match).
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
FINAL = ROOT / "runs" / "final"
OUT = ROOT / "results" / "ig_paired_summary.json"
T2 = 4.302653  # t(0.975, 자유도 2): seed 3개의 짝지은 차이용
PS, SEEDS, STRATS = (0.10, 0.90, 0.99), (0, 1, 2), ("lp", "ft")


def rank(a):
    order = np.argsort(a, kind="stable")
    r = np.empty(len(a))
    r[order] = np.arange(len(a))
    return r


def spearman(a, b):
    ra, rb = rank(np.asarray(a, float)), rank(np.asarray(b, float))
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def marg(logit, y, w):
    r = np.arange(len(y))
    return logit[r, w] - logit[r, y]


def load(st, p, s):
    f = FINAL / f"{st}_p{p:.2f}_s{s}" / "ig_paired.npz"
    if not f.exists():
        return None
    z = np.load(f)
    return {k: z[k] for k in z.files}


def deltas(z, b, pre=""):
    dp = z[f"{pre}{b}_w_patch"] - z[f"{pre}{b}_m_patch"]
    dt = z[f"{pre}{b}_w_tot"] - z[f"{pre}{b}_m_tot"]
    return dp, dt


def per_run(z):
    y, w = z["y"], z["w"]
    mm, mw = marg(z["logit_m"], y, w), marg(z["logit_w"], y, w)
    dM = mw - mm
    ok = z["logit_m"].argmax(1) == y
    sw = z["logit_w"].argmax(1) == w
    o = dict(n=int(len(y)), acc_match=float(ok.mean()), dM_mean=float(dM.mean()), dM_median=float(np.median(dM)),
             start_gap_mean=float((-mm).mean()),  # Match에서 정답이 틀린 색 클래스보다 앞선 정도
             switch_among_ok=float((sw & ok).sum() / max(1, ok.sum())), n_ok=int(ok.sum()))
    for b in ("gray", "blur"):
        dp, dt = deltas(z, b)
        dout = dt - dp
        dtl = z[f"{b}_w_tl"] - z[f"{b}_m_tl"]
        dpos = z[f"{b}_w_pos"] - z[f"{b}_m_pos"]
        dneg = z[f"{b}_w_neg"] - z[f"{b}_m_neg"]
        o[b] = dict(
            rho_patch=spearman(dM, dp), rho_out=spearman(dM, dout), rho_tl=spearman(dM, dtl),
            dIG_mean=float(dp.mean()), out_mean=float(dout.mean()),
            bias=float((dp - dM).mean()), med_abs_err=float(np.median(np.abs(dp - dM))),
            share=float(dp.sum() / dM.sum()),
            pos_match=float(z[f"{b}_m_pos"].mean()), neg_match=float(z[f"{b}_m_neg"].mean()),
            pos_wrong=float(z[f"{b}_w_pos"].mean()), neg_wrong=float(z[f"{b}_w_neg"].mean()),
            dpos_mean=float(dpos.mean()), dneg_mean=float(dneg.mean()),
            rho_dpos=spearman(dM, dpos), rho_dneg_drop=spearman(dM, -dneg),
            Dpos_mean=float(z[f"{b}_d_pos"].mean()), Dneg_mean=float(z[f"{b}_d_neg"].mean()),
            rabs_match=float(z[f"{b}_m_rabs"].mean()), rabs_wrong=float(z[f"{b}_w_rabs"].mean()),
            rho_rabs_wrong=spearman(dM, z[f"{b}_w_rabs"]),
            resid_d_mean=float(np.abs(dt - dM).mean()), resid_d_max=float(np.abs(dt - dM).max()),
            resid_d_gt1=float((np.abs(dt - dM) > 1).mean()))
    o["m2w"] = dict(resid_mean=float(np.abs(z["m2w_tot"] - dM).mean()), resid_max=float(np.abs(z["m2w_tot"] - dM).max()),
                    pos_mean=float(z["m2w_pos"].mean()), neg_mean=float(z["m2w_neg"].mean()))
    if "c1_w" in z:  # 같은 사진, 틀린 색 4개 (blur)
        pos = np.searchsorted(z["idx"], z["sub"])
        ys = y[pos]
        dms, dps = [dM[pos]], [deltas(z, "blur")[0][pos]]
        for j in (1, 2, 3):
            wj = z[f"c{j}_w"]
            dms.append(marg(z[f"c{j}_logit_w"], ys, wj) - marg(z[f"c{j}_logit_m"], ys, wj))
            dps.append(deltas(z, "blur", f"c{j}_")[0])
        dms, dps = np.stack(dms), np.stack(dps)  # (4, n)
        cm, cp = dms - dms.mean(0), dps - dps.mean(0)
        o["colors"] = dict(n_img=int(len(pos)), rho_pooled=spearman(dms.ravel(), dps.ravel()),
                           rho_within=spearman(cm.ravel(), cp.ravel()),
                           r_within=float(np.corrcoef(cm.ravel(), cp.ravel())[0, 1]))
    if "hi_pos" in z:  # 256단계 재계산
        hp = z["hi_pos"]
        dp64, dt64 = (a[hp] for a in deltas(z, "blur"))
        dp256, dt256 = deltas(z, "blur", "hi_")
        top = z["hi_top"]
        o["hi"] = dict(n=int(len(hp)), rho_64_256=spearman(dp64, dp256),
                       max_change=float(np.abs(dp64 - dp256).max()), mean_change=float(np.abs(dp64 - dp256).mean()),
                       resid64_top_mean=float(np.abs(dt64 - dM[hp])[top].mean()),
                       resid256_top_mean=float(np.abs(dt256 - dM[hp])[top].mean()),
                       resid256_max=float(np.abs(dt256 - dM[hp]).max()),
                       rho_dM_64=spearman(dM[hp], dp64), rho_dM_256=spearman(dM[hp], dp256))
    return o, dM, ok


def flat(d, pre=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, f"{pre}{k}."))
        else:
            out[f"{pre}{k}"] = v
    return out


def ci(d):
    d = np.asarray(d, float)
    h = T2 * d.std(ddof=1) / np.sqrt(len(d))
    return [float(d.mean()), float(d.mean() - h), float(d.mean() + h)]


def main():
    runs, raw = {}, {}
    for p in PS:
        for s in SEEDS:
            for st in STRATS:
                z = load(st, p, s)
                if z is None:
                    continue
                o, dM, ok = per_run(z)
                runs[f"{st}_p{p:.2f}_s{s}"] = o
                raw[(st, p, s)] = (z, dM, ok)
    summary = dict(runs=runs, mean={}, ft_minus_lp={}, same_image={})
    for p in PS:
        fl = {st: [flat(runs[f"{st}_p{p:.2f}_s{s}"]) for s in SEEDS if f"{st}_p{p:.2f}_s{s}" in runs] for st in STRATS}
        if not all(len(v) == len(SEEDS) for v in fl.values()):
            continue
        keys = [k for k in fl["lp"][0] if k not in ("n", "n_ok")]
        for st in STRATS:
            summary["mean"][f"{st}_p{p:.2f}"] = {k: float(np.mean([f[k] for f in fl[st]])) for k in keys}
        summary["ft_minus_lp"][f"p{p:.2f}"] = {
            k: ci([fl["ft"][i][k] - fl["lp"][i][k] for i in range(len(SEEDS))]) for k in keys}
        same = []
        for s in SEEDS:
            (zl, dl, okl), (zf, df, okf) = raw[("lp", p, s)], raw[("ft", p, s)]
            both = okl & okf
            r = dict(seed=s, n_both_ok=int(both.sum()), ddM_mean=float((df - dl)[both].mean()))
            for b in ("gray", "blur"):
                ddp = (deltas(zf, b)[0] - deltas(zl, b)[0])[both]
                ddm = (df - dl)[both]
                r[b] = dict(ddIG_mean=float(ddp.mean()), rho=spearman(ddm, ddp),
                            sign_agree=float((np.sign(ddm) == np.sign(ddp)).mean()),
                            ft_larger_dIG=float((ddp > 0).mean()), ft_larger_dM=float((ddm > 0).mean()))
            same.append(r)
        summary["same_image"][f"p{p:.2f}"] = same
    OUT.write_text(json.dumps(summary, indent=1))

    cols = ["acc_match", "switch_among_ok", "dM_mean", "start_gap_mean",
            "gray.rho_patch", "blur.rho_patch", "blur.rho_out", "blur.rho_tl",
            "gray.dIG_mean", "blur.dIG_mean", "blur.share", "blur.med_abs_err",
            "blur.pos_match", "blur.neg_match", "blur.pos_wrong", "blur.neg_wrong",
            "blur.rho_dpos", "blur.rho_dneg_drop", "gray.rho_rabs_wrong", "blur.rho_rabs_wrong",
            "gray.rabs_wrong", "blur.resid_d_mean", "blur.resid_d_max", "gray.resid_d_max", "m2w.resid_max",
            "colors.rho_within", "colors.rho_pooled", "hi.rho_64_256", "hi.max_change", "hi.resid256_max"]
    names = list(summary["mean"])
    print(f"{'metric':24s}" + "".join(f"{n:>12s}" for n in names))
    for c in cols:
        print(f"{c:24s}" + "".join(f"{summary['mean'][n].get(c, float('nan')):12.3f}" for n in names))
    print("\nFT - LP (seed 평균, 95% CI)")
    for pk, d in summary["ft_minus_lp"].items():
        for c in ("switch_among_ok", "dM_mean", "gray.rho_patch", "blur.rho_patch", "gray.dIG_mean", "blur.dIG_mean",
                  "blur.share", "blur.dpos_mean", "blur.dneg_mean"):
            m, lo, hi = d[c]
            print(f"  {pk} {c:20s} {m:+8.3f} [{lo:+8.3f}, {hi:+8.3f}]")
    print("\n같은 사진 (LP·FT 둘 다 Match에서 맞힌 사진)")
    for pk, rows in summary["same_image"].items():
        for r in rows:
            print(f"  {pk} s{r['seed']} n={r['n_both_ok']} ddM={r['ddM_mean']:+.2f} "
                  f"blur ddIG={r['blur']['ddIG_mean']:+.2f} rho={r['blur']['rho']:.3f} "
                  f"gray ddIG={r['gray']['ddIG_mean']:+.2f} rho={r['gray']['rho']:.3f}")


if __name__ == "__main__":
    main()
