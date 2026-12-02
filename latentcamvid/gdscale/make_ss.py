"""(gdscale) 이 코드가 답하는 질문: GenDoP CineSync 학습/val 데이터를 scene scale (S_scene) 로 나눈 판 (_ss) 은 어떻게 만드나, 그 scale 토큰 분포는?

사용자 11-12: "scene scale 로 normalize → GenDoP 식 첫캠 max 정규화로 학습, 추론은 ×s_pred×S_scene".
S_scene = <C6>/dynpose/<v>/da3/avg_scale_context_first_cam/<k>.json — main 모델 config (scale_mode=avg_scale,
avg_scale_ref=context_first_cam) 과 같은 정의 (dataset_dl3dv._avg_scale).
변환 = tmp/r883/run.py layout_one (train) · tmp/r937/prep.py layout_val (val500) 와 **같은 원천·같은 resample**
(r883.resample import) 뒤 translation 만 ÷S_scene. 첫캠 상대화·max 정규화·log10 토큰은 GenDoP provider.py 가 그대로 한다.
rgb/depth/intrinsics/traj/caption 은 원본 폴더에서 hardlink (원본은 읽기 전용, inode 추가 없음). json 만 새로 쓴다.
CLIP 캐시 (clip8x8_r945 · clip16x16_f13_r996) 는 영상 id 키 (`video_cond.py:47` basename(dirname(path))) 라
새 폴더 구조 <root>/<v>/<k> 에서 env R945_CLIP_CACHE 로 그대로 재사용한다 (복사 안 함).

실행 (GenDoP python, scipy 필요):
  PG=/data1/cympyc1785/miniconda3/envs/GenDoP/bin/python
  $PG tmp/gdscale/make_ss.py --stage train,val,stats [--workers 16] [--limit N]
"""
import argparse, importlib.util, json, os, random, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np

R = "/data1/cympyc1785/LatentCamVid"; DL = "/data1/cympyc1785/data/DynPose-LBM"
spec = importlib.util.spec_from_file_location("r883", f"{R}/tmp/r883/run.py"); r883 = importlib.util.module_from_spec(spec)
sys.modules["r883"] = r883; spec.loader.exec_module(r883)
SRC = r883.GD                                   # = {DL}/gendop_dynpose_v6_full_vlm (읽기 전용)
DST = f"{DL}/gendop_dynpose_v6_full_vlm_ss"
SIDE = (("rgb", "png"), ("depth", "npy"), ("intrinsics", "txt"), ("traj", "txt"), ("caption", "json"))


def s_scene(v, k):
    return float(json.load(open(f"{r883.C6}/dynpose/{v}/da3/avg_scale_context_first_cam/{k}.json")))


def one(job):
    """job = (split_src_json, src_dir, dst_dir, v, k). r883.layout_one 과 같은 resample → ÷S_scene → json 쓰기 + 옆 파일 hardlink."""
    src_json, sd, dd, v, k = job
    b, sb = f"{dd}/{v}/{k}", f"{sd}/{v}/{k}"
    if os.path.isfile(f"{b}_transforms_cleaning.json") and all(os.path.exists(f"{b}_{n}.{e}") for n, e in SIDE):
        return "skip"
    if not os.path.isfile(f"{sb}_caption.json"):
        return "no_src"                          # 원본에서 빠진 세그 (caption 없음 등) 는 새 판에서도 뺀다
    p = f"{r883.C6}/dynpose/{v}/da3/avg_scale_context_first_cam/{k}.json"
    if not os.path.isfile(p):
        return "no_scale"
    S = s_scene(v, k)
    J = json.load(open(src_json)); P = np.array([f["transform_matrix"] for f in J["frames"]], dtype=np.float64)
    Q = r883.resample(P); Q[:, :3, 3] /= S
    J2 = {kk: vv for kk, vv in J.items() if kk != "frames"}; J2["frames"] = [{"transform_matrix": m.tolist()} for m in Q]
    J2["scene_scale"] = S; J2["scene_scale_def"] = "da3/avg_scale_context_first_cam"
    os.makedirs(f"{dd}/{v}", exist_ok=True)
    json.dump(J2, open(f"{b}_transforms_cleaning.json", "w"))
    for n, e in SIDE:
        if not os.path.exists(f"{b}_{n}.{e}"):
            os.link(f"{sb}_{n}.{e}", f"{b}_{n}.{e}")
    return "ok"


def run(jobs, workers):
    import collections
    with ProcessPoolExecutor(workers) as ex:
        c = collections.Counter(ex.map(one, jobs, chunksize=64))
    return dict(c)


def stage_train(a):
    names = [l.strip() for l in open(f"{SRC}/train_valid_v6only.txt") if l.strip()]
    if a.limit: names = names[:a.limit]
    jobs = [(f"{r883.CLV}/train/{v}__{k}_transforms_cleaning.json", f"{SRC}/train", f"{DST}/train", v, k)
            for v, k in (n.split("/") for n in names)]
    print("train", run(jobs, a.workers), flush=True)
    ok = [n for n in names if os.path.isfile(f"{DST}/train/{n}_transforms_cleaning.json")]
    if not a.limit:
        open(f"{DST}/train_valid_v6only.txt", "w").write("\n".join(ok) + "\n")
    print("train_valid_v6only", len(ok), "/", len(names), flush=True)


def stage_val(a):
    V = f"{SRC}/val500_r937"; names = [l.strip() for l in open(f"{V}/valid.txt") if l.strip()]
    jobs = [(f"{r883.CLV}/test/{v}__{k}_transforms_cleaning.json", f"{V}/data", f"{DST}/val500_r937/data", v, k)
            for v, k in (n.split("/") for n in names)]
    print("val", run(jobs, a.workers), flush=True)
    ok = [n for n in names if os.path.isfile(f"{DST}/val500_r937/data/{n}_transforms_cleaning.json")]
    open(f"{DST}/val500_r937/valid.txt", "w").write("\n".join(ok) + "\n"); print("val valid", len(ok), "/", len(names))


def stage_stats(a):
    """provider.py:168-185 그대로 (frames_exact) 토큰 분포 + 원본 json ÷S 와의 일치 (resample 동일성) 검사."""
    q = [5, 25, 50, 75, 95]
    for lab, root, lst in (("train", f"{DST}/train", f"{DST}/train_valid_v6only.txt"),
                           ("val500", f"{DST}/val500_r937/data", f"{DST}/val500_r937/valid.txt"),
                           ("orig_train", f"{SRC}/train", f"{SRC}/train_valid_v6only.txt")):
        if not os.path.isfile(lst): continue
        names = [l.strip() for l in open(lst) if l.strip()]; random.seed(42); names = random.sample(names, min(1000, len(names)))
        T, tok, dmax = [], [], 0.0
        for n in names:
            J = json.load(open(f"{root}/{n}_transforms_cleaning.json")); c = np.array([f["transform_matrix"] for f in J["frames"]])
            rel = np.linalg.inv(c[0]) @ c; s = np.linalg.norm(rel[:, :3, 3], axis=1).max() + 1e-5
            T.append(s); tok.append(int(np.clip((np.log10(s) + 2) / 4 * 256, 0, 256)))
            if lab == "train":
                o = np.array([f["transform_matrix"] for f in json.load(open(f"{SRC}/train/{n}_transforms_cleaning.json"))["frames"]])
                o[:, :3, 3] /= J["scene_scale"]; dmax = max(dmax, float(np.abs(o - c).max()))
        T, tok = np.array(T), np.array(tok)
        print(f"[{lab}] n={len(T)} T_norm p{q} {np.percentile(T, q).round(5).tolist()}  tok {np.percentile(tok, q).tolist()}"
              f"  tok0 {(tok == 0).mean():.3f}  tok>=256 {(tok >= 256).mean():.3f}" + (f"  max|orig/S - new| {dmax:.3g}" if lab == "train" else ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", default="train,val,stats")
    ap.add_argument("--workers", type=int, default=16); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    for s in a.stage.split(","):
        {"train": stage_train, "val": stage_val, "stats": stage_stats}[s](a)
