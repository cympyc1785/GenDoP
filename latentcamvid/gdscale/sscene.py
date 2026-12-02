"""(gdscale) GenDoP 학습/test 궤적 rmax 를 우리 S_scene (da3/avg_scale_context_first_cam) 으로 나누면 scale 토큰 분포가 어떻게 되나?"""
import json, random, sys, os
import numpy as np
C = "/data1/cympyc1785/data/DynPose-LBM/latentcam_dynpose_v6_full/dynpose"
GD = "/data1/cympyc1785/data/DynPose-LBM/gendop_dynpose_v6_full_vlm/train"
rmax = lambda M: np.linalg.norm((np.linalg.inv(M[0]) @ M)[:, :3, 3], axis=1).max() + 1e-5
tok = lambda s: np.clip((np.log10(s) + 2) / 4 * 256, 0, 256).astype(int)
q = [5, 25, 50, 75, 95]; P = lambda x: " ".join(f"{v:.4g}" for v in np.percentile(x, q))
def report(lab, R, S):
    R, S = np.array(R), np.array(S); x = R / S
    print(f"[{lab}] n={len(R)}  S_scene {P(S)}\n  T_norm(scene단위) {P(R)}  tok {P(tok(R))}\n  T_norm/S_scene {P(x)}  tok {P(tok(x))}  tok0(clip) {(tok(x)==0).mean():.3f}  tok>=256 {(tok(x)>=256).mean():.3f}")
names = [l.strip() for l in open(GD + "/../train_valid_v6only.txt") if l.strip()]; random.seed(42); names = random.sample(names, 1000)
R, S = [], []
for nm in names:
    v, k = nm.split("/"); p = f"{C}/{v}/da3/avg_scale_context_first_cam/{k}.json"
    if not os.path.isfile(p): continue
    j = json.load(open(f"{GD}/{nm}_transforms_cleaning.json")); M = np.array([f["transform_matrix"] for f in j["frames"]])
    R.append(rmax(M)); S.append(float(json.load(open(p))))
report("train v6only 표본", R, S)
import csv
rows = list(csv.DictReader(open(sys.argv[1]))); R, S, SD = [], [], []
for r in rows:
    v, k = r["name"][len("dynpose_"):].rsplit("_", 1); p = f"{C}/{v}/da3/avg_scale_context_first_cam/{k}.json"
    if not os.path.isfile(p): continue
    R.append(float(r["rmax_gt"]) + 1e-5); S.append(float(json.load(open(p)))); SD.append(float(r["s_dec"]))
report("v6 test 표본 (GT)", R, S)
S, SD, R = map(np.array, (S, SD, R)); m = R > 0.05; sp = 10 ** np.log(SD)
for nm_, pr in (("현재 asis (rmax≈1)", np.ones_like(S)), ("목표: s_fix × S_scene (토큰이 scene 단위로 학습된 현 ckpt 에 S 곱하면 이중)", sp * S)):
    r = pr[m] / R[m]; print(f"  pred/GT {nm_} n={m.sum()}: {P(r)}  med|log| {np.median(np.abs(np.log(r))):.4f}")
