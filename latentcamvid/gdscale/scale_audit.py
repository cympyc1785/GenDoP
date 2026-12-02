"""(gdscale) GenDoP 판별 v6 test 채점 폴더의 pred 궤적 크기 (rmax) 가 GT 와 얼마나 다른가, scale 토큰을 쓰면/고치면 어떻게 되나?
rmax = max_f |inv(P0)@P_f translation| (첫 카메라 기준, 같은 scene 단위). 출력: 요약 + per-entry csv.
사용: python scale_audit.py <label> <eval_dir> <pred_npz_dir> <n> <out_csv>"""
import glob, json, os, random, sys
import numpy as np

lab, ev, pd, n, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
mats = lambda p: np.array([f["transform_matrix"] for f in json.load(open(p))["frames"]], dtype=np.float64)
rmax = lambda M: np.linalg.norm((np.linalg.inv(M[0]) @ M)[:, :3, 3], axis=1).max()
fs = sorted(glob.glob(f"{ev}/test/*_transforms_pred.json")); random.seed(42); fs = random.sample(fs, min(n, len(fs)))
rows = []
for f in fs:
    nm = os.path.basename(f)[:-len("_transforms_pred.json")]; v, k = nm[len("dynpose_"):].rsplit("_", 1)
    z = np.load(f"{pd}/latentcam__{v}__{k}.npz", allow_pickle=True)
    s_dec = float(z["scale"]); s_fix = 10 ** np.log(s_dec)
    P = np.asarray(z["c2w"], dtype=np.float64); r_npz_unscaled = rmax(P) / s_dec   # c2w 에 이미 exp-scale 이 곱해져 있음
    rp, rg = rmax(mats(f)), rmax(mats(f"{ev}/test/{nm}_transforms_ref.json"))
    rows.append((nm, s_dec, s_fix, r_npz_unscaled, rp, rg))
import csv
with open(out, "w") as fh:
    w = csv.writer(fh); w.writerow(["name", "s_dec", "s_fix", "rmax_npz_noscale", "rmax_pred_evaldir", "rmax_gt"]); w.writerows(rows)
a = np.array([r[1:] for r in rows]); sd, sf, rn, rp, rg = a.T
q = [5, 25, 50, 75, 95]; P = lambda x: " ".join(f"{v:.4g}" for v in np.percentile(x, q))
m = rg > 0.05
print(f"[{lab}] n={len(rows)}  (pct {q})")
print(f"  s_dec (npz scale = exp)     : {P(sd)}  n_unique {len(np.unique(sd.round(6)))}")
print(f"  s_fix (=10^ln s_dec)        : {P(sf)}")
print(f"  rmax pred evaldir (채점용)  : {P(rp)}")
print(f"  rmax npz/s_dec (토큰 원출력): {P(rn)}   |evaldir-npz| max {np.abs(rp-rn).max():.3g}")
print(f"  rmax GT                     : {P(rg)}   GT<=0.05 n={int((~m).sum())}")
for nm_, x in (("현재 (scale 미사용)", rp), ("exp scale (s_dec)", rp * sd), ("보정 scale (s_fix)", rp * sf)):
    r = x[m] / rg[m]; lr = np.abs(np.log(r))
    print(f"  pred/GT {nm_:20s} n={m.sum()}: {P(r)}  median|log ratio| {np.median(lr):.4f}  within x2 {(lr < np.log(2)).mean():.3f}")
