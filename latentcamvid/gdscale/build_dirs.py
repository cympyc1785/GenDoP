"""(gdscale) 표본 eval 폴더 만들기: 같은 500 세그 (scale_audit csv) 에 대해 pred 이동량을 k 배 (첫 카메라 기준) 한 판 3 개.
asis = 채점에 쓴 그대로 (k=1) · exp = k=s_dec (현재 디코드 scale) · fix = k=10^ln s_dec.
사용: python build_dirs.py <label> <src_eval_dir> <csv> <out_root>"""
import csv, json, os, sys
import numpy as np

lab, src, cs, root = sys.argv[1:5]
rows = list(csv.DictReader(open(cs)))
for var in ("asis", "exp", "fix"):
    o = f"{root}/{lab}_{var}/test"; os.makedirs(o, exist_ok=True)
    for r in rows:
        nm = r["name"]; k = {"asis": 1.0, "exp": float(r["s_dec"]), "fix": float(r["s_fix"])}[var]
        js = json.load(open(f"{src}/test/{nm}_transforms_pred.json"))
        P = np.array([f["transform_matrix"] for f in js["frames"]], dtype=np.float64)
        rel = np.linalg.inv(P[0]) @ P; rel[:, :3, 3] *= k; Q = P[0][None] @ rel
        for f, m in zip(js["frames"], Q): f["transform_matrix"] = m.tolist()
        json.dump(js, open(f"{o}/{nm}_transforms_pred.json", "w"))
        for s in ("transforms_ref", "caption"):
            d = f"{o}/{nm}_{s}.json"
            if not os.path.lexists(d): os.symlink(os.path.realpath(f"{src}/test/{nm}_{s}.json"), d)
    open(f"{root}/{lab}_{var}/test_valid.txt", "w").write("\n".join(r["name"] for r in rows) + "\n")
    print(lab, var, len(rows))
