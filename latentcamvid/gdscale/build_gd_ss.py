"""(gdscale) 이 코드가 답하는 질문: scene-scale 규약 GenDoP (_ss 데이터로 학습한 ckpt) 의 추론 npz 를 채점 폴더로 어떻게 바꾸나 (크기 = 10^s_pred × S_scene)?

tmp/r960/run.py adapt_gd + build_gd (= tmp/r905 gdwd_diff 의 gendop 분기) 와 같은 두 판을 만들되 크기 규약만 다르다:
  anc : eval/gendop_preds_to_eval_dir.py --scene_scale --no_rescale --keep_static (gendop_slerp 30→49, caption ref)
        → pred = GT_c2w[0] @ rel, rel 이동 = 단위 궤적 × 10^s_pred × S_scene
  raw : r960 build_gd 와 같은 식 (GenDoP 자기 첫 카메라 P0 를 살림, Rw = ref0 @ D @ inv(ref0) @ A) — 단 P 의 이동도
        같은 배율 (s_pred / s_store × S_scene) 로 맞춘다 (r960 은 /= scale 로 단위 궤적).
기존 r960·r905 는 수정하지 않는다. release ckpt (DataDoP 학습) 는 이 규약을 쓰지 않는다 (현행 raw 유지).
사용 (GenDoP python — gendop_slerp 가 GenDoP core 를 import):
  PG=/data1/cympyc1785/miniconda3/envs/GenDoP/bin/python
  $PG tmp/gdscale/build_gd_ss.py --pred_dir <npz> --ref_eval_dir tmp/r974/ref_v6test --out <dir> [--stage anc,raw]
산출: <out>_anc/test · <out>_raw/test"""
import argparse, glob, json, os, subprocess
import numpy as np

R = "/data1/cympyc1785/LatentCamVid"; DS = f"{R}/camera_generation/dataset"
PG = "/data1/cympyc1785/miniconda3/envs/GenDoP/bin/python"
GL = np.diag([1.0, -1.0, -1.0, 1.0])
mats = lambda js: np.array([f["transform_matrix"] for f in js["frames"]], dtype=np.float64)


def link_side(src_test, out_test, nm):   # = tmp/r960/run.py link_side
    for suf in ("_transforms_ref.json", "_caption.json"):
        q = f"{out_test}/{nm}{suf}"
        if not os.path.lexists(q) and os.path.exists(f"{src_test}/{nm}{suf}"):
            os.symlink(os.path.realpath(f"{src_test}/{nm}{suf}"), q)


def gain(z, v, k, root):
    """c2w(npz) 에 곱할 배율: 저장 scale 을 되나누고 × s_pred(log10) × S_scene. adapter --scene_scale 과 같은 식."""
    s_store = float(z["scale"]); dec = str(z["scale_decode"]) if "scale_decode" in z.files else "exp"
    s_pred = s_store if dec == "log10" else float(10 ** np.log(s_store))
    return s_pred / s_store * float(json.load(open(f"{root}/{v}/da3/avg_scale_context_first_cam/{k}.json")))


def anc(a):
    subprocess.check_call([PG, "eval/gendop_preds_to_eval_dir.py", "--pred_dir", a.pred_dir, "--ref_eval_dir", a.ref_eval_dir,
                           "--out_dir", f"{a.out}_anc", "--prefix", "dynpose", "--npz_kind", "latentcam", "--src_poses", "30",
                           "--n_poses", "49", "--resample", "gendop_slerp", "--caption_from", "ref", "--scene_scale",
                           "--scene_scale_root", a.scene_scale_root, "--no_rescale", "--keep_static"], cwd=DS)


def raw(a):
    src, out = f"{a.out}_anc", f"{a.out}_raw"; os.makedirs(f"{out}/test", exist_ok=True); n = 0
    for f in sorted(glob.glob(f"{src}/test/*_transforms_pred.json")):
        nm = os.path.basename(f)[:-len("_transforms_pred.json")]; v, k = nm[len("dynpose_"):].rsplit("_", 1)
        z = np.load(f"{a.pred_dir}/latentcam__{v}__{k}.npz", allow_pickle=True); P = np.asarray(z["c2w"], dtype=np.float64)
        P[:, :3, 3] *= gain(z, v, k, a.scene_scale_root); P0 = (P @ GL)[0]
        A = mats(json.load(open(f))) @ GL; ref = mats(json.load(open(f"{src}/test/{nm}_transforms_ref.json"))) @ GL
        D = np.linalg.inv(GL) @ P0; Rw = ref[0] @ D @ np.linalg.inv(ref[0]) @ A
        js = json.load(open(f))
        for fr, m in zip(js["frames"], Rw @ GL):
            fr["transform_matrix"] = m.tolist()
        json.dump(js, open(f"{out}/test/{nm}_transforms_pred.json", "w")); link_side(f"{src}/test", f"{out}/test", nm); n += 1
    print(f"raw {n} -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_dir", required=True); ap.add_argument("--ref_eval_dir", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--stage", default="anc,raw")
    ap.add_argument("--scene_scale_root", default="/data1/cympyc1785/data/DynPose-LBM/latentcam_dynpose_v6_full/dynpose")
    a = ap.parse_args(); a.pred_dir, a.ref_eval_dir, a.out = (os.path.abspath(x) for x in (a.pred_dir, a.ref_eval_dir, a.out))
    for s in a.stage.split(","):
        {"anc": anc, "raw": raw}[s](a)
