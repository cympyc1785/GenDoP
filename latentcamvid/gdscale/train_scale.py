"""(gdscale) GenDoP 학습 json 의 provider.py 정규화 scale (T_norm) 과 scale 토큰 분포는? — provider.py:168-185 그대로 재현 (numpy)."""
import json, random, sys
import numpy as np

D = sys.argv[1]; lst = sys.argv[2]; n = int(sys.argv[3]); pose_length = int(sys.argv[4]) if len(sys.argv) > 4 else 30
frames_exact = len(sys.argv) > 5 and sys.argv[5] == "1"
names = [l.strip() for l in open(lst) if l.strip()]
random.seed(42); names = random.sample(names, min(n, len(names)))
S, TOK = [], []
for nm in names:
    j = json.load(open(f"{D}/{nm}_transforms_cleaning.json"))
    fr = j["frames"]; idx = np.arange(len(fr))
    sel = idx if frames_exact else idx[:120:120 // pose_length][:pose_length]
    c = np.stack([np.array(fr[i]["transform_matrix"], dtype=np.float64) for i in sel])
    if c.shape[1] == 3: c = np.concatenate([c, np.tile([[[0, 0, 0, 1.]]], (len(c), 1, 1))], 1)
    rel = np.linalg.inv(c[0]) @ c
    s = np.linalg.norm(rel[:, :3, 3], axis=1).max() + 1e-5
    S.append(s); TOK.append(int(np.clip((np.log10(s) + 2) / 4 * 256, 0, 256)))
S = np.array(S); TOK = np.array(TOK)
print("n", len(S), "nframes(last)", len(fr), "sel", len(sel))
q = [0, 1, 5, 25, 50, 75, 95, 99, 100]
print("T_norm pct", dict(zip(q, np.percentile(S, q).round(5).tolist())))
print("token pct", dict(zip(q, np.percentile(TOK, q).tolist())), "n_unique", len(np.unique(TOK)))
print("decoded exp-scale pct", dict(zip(q, np.percentile(np.exp(TOK / 256 * 4 - 2), q).round(5).tolist())))
print("frac T_norm<0.01 (clip 0)", (S < 0.01).mean(), "frac token==128", (TOK == 128).mean())
