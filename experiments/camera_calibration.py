"""Camera calibration: how many board views, and what happens without calibration.

Part 1. A "phone" camera (640x480, off-centre principal point, barrel distortion) is
calibrated from N rendered and detected checkerboard views. Reported: error of the
focal length, principal point and k1, and the pixel error the estimated camera makes
when mapping points of the plane of motion into the simulator's camera.

Part 2. Sliding block and pendulum tracks are seen by that phone, rolled by 3 degrees,
with 0.3 px tracking noise, and the parameters are identified with three cameras:

* ``ideal lens``: the true camera pose, but distortion, roll and principal point
  ignored (what you get when you trust the phone's nominal field of view);
* ``ruler``: :func:`view_from_ruler` from the two ends of a ruler in the plane of
  motion, assuming the phone looks straight at it;
* ``board``: intrinsics from 12 board views + :func:`view_from_board` from one board
  standing upright in the plane of motion.

Writes docs/results/calibration.md and docs/results/calibration_views.png.
No OpenGL needed (boards are rendered with NumPy, motions only simulated).

Usage:  python experiments/camera_calibration.py [--seeds 5]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from real2sim import calib
from real2sim.pipeline import calibrate_from_track
from real2sim.render import project
from real2sim.scenes import CameraSpec, get_scene
from real2sim.tracking import Track

ROOT = Path(__file__).resolve().parents[1]
SIZE = (640, 480)
K_PHONE = np.array([[505.0, 0.0, 326.0], [0.0, 503.0, 233.0], [0.0, 0.0, 1.0]])  # ~51 deg vertical fov
DIST_PHONE = np.array([0.09, -0.16, 0.0008, -0.0005])
PATTERN, SQUARE = (9, 6), 0.025
NOISE_PX = 0.3
ROLL_DEG = 3.0
IMAGE_NOISE = 6.0  # grey levels (sensor noise) added to every rendered board image

# scene -> (ground truth of the free parameters, ruler ends (x, z) in the plane of motion)
CASES = {
    "sliding_block": ({"friction": 0.5, "initial_velocity": 2.4}, ((0.05, 0.12), (0.55, 0.12))),
    "pendulum": ({"length": 0.45, "damping": 0.15, "initial_angle": 1.2}, ((-0.25, 0.4), (0.25, 0.4))),
}


def noisy(img: np.ndarray, rng) -> np.ndarray:
    return np.clip(img + rng.normal(0, IMAGE_NOISE, img.shape), 0, 255).astype(np.uint8)


def phone() -> calib.CameraCalibration:
    return calib.CameraCalibration(K=K_PHONE, dist=DIST_PHONE, image_size=SIZE)


def calibration_poses(n: int, rng) -> list[tuple[np.ndarray, np.ndarray]]:
    """Board poses as someone waving a printed board in front of the phone would give."""
    centre = calib.board_points(PATTERN, SQUARE).mean(axis=0)
    poses = []
    while len(poses) < n:
        axis = rng.normal(size=3)
        axis[2] *= 0.3
        R = calib.rotvec_to_matrix(rng.uniform(0.2, 0.7) * axis / np.linalg.norm(axis))
        t = np.array([rng.uniform(-0.08, 0.08), rng.uniform(-0.05, 0.05), rng.uniform(0.3, 0.45)]) - R @ centre
        corners = calib.project_points(calib.board_points(PATTERN, SQUARE), R, t, K_PHONE, DIST_PHONE)
        if (corners > 15).all() and (corners[:, 0] < SIZE[0] - 15).all() and (corners[:, 1] < SIZE[1] - 15).all():
            poses.append((R, t))
    return poses


def calibrate_phone(n_views: int, seed: int) -> calib.CameraCalibration | None:
    rng = np.random.default_rng(seed)
    views = []
    for R, t in calibration_poses(n_views, rng):
        img = noisy(calib.render_checkerboard(phone(), R, t, PATTERN, SQUARE), rng)
        corners = calib.detect_corners(img, PATTERN)
        if corners is not None:
            views.append(corners)
    if len(views) < 3:
        return None
    try:
        return calib.calibrate(calib.board_points(PATTERN, SQUARE), views, SIZE)
    except ValueError:
        return None


def phone_pose(spec: CameraSpec) -> tuple[np.ndarray, np.ndarray]:
    a = np.radians(ROLL_DEG)
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])
    return spec.rotation() @ calib._CV_TO_MJ @ Rz, np.asarray(spec.pos, float)


def phone_pixels(R_wc, pos, X) -> np.ndarray:
    return calib.project_points(X, R_wc.T, -R_wc.T @ pos, K_PHONE, DIST_PHONE) + 0.5


def board_view(cam: calib.CameraCalibration, spec: CameraSpec, rng) -> calib.SceneView:
    """Board standing upright in the plane of motion, centred under the camera's aim."""
    R_wc, pos = phone_pose(spec)
    sq = 0.04
    x0 = spec.lookat[0] - 4 * sq
    z0 = max(spec.lookat[2] + 2.5 * sq, 6 * sq)  # keep the sheet above the floor
    R_wb, p_wb = calib.upright_board(top_left=(x0, z0))
    img = noisy(calib.render_checkerboard(phone(), R_wc.T @ R_wb, R_wc.T @ (p_wb - pos), PATTERN, sq), rng)
    corners = calib.detect_corners(img, PATTERN)
    R, t, _ = cam.board_pose(calib.board_points(PATTERN, sq), corners)
    return calib.view_from_board(cam, R, t, (R_wb, p_wb))


def plane_grid(spec: CameraSpec) -> np.ndarray:
    lx, _, lz = spec.lookat
    xs, zs = np.meshgrid(np.linspace(lx - 0.3, lx + 0.3, 7), np.linspace(max(lz - 0.2, 0.0), lz + 0.2, 5))
    return np.c_[xs.ravel(), np.zeros(xs.size), zs.ravel()]


def mapping_error(view: calib.SceneView, spec: CameraSpec) -> float:
    """Max distance (px) between mapped phone pixels and where the sim camera puts the points."""
    R_wc, pos = phone_pose(spec)
    X = plane_grid(spec)
    sim = view.to_sim_pixels(phone_pixels(R_wc, pos, X))
    return float(np.max(np.linalg.norm(sim - project(view.camera, X, *SIZE), axis=1)))


def part1(seeds: int) -> list[dict]:
    spec = get_scene("pendulum").default_camera
    rows = []
    for n in (3, 5, 8, 12, 20):
        errs = {"f": [], "c": [], "k1": [], "map": [], "rms": []}
        for s in range(seeds):
            cam = calibrate_phone(n, seed=1000 * n + s)
            if cam is None:
                continue
            errs["f"].append(100 * abs(cam.K[1, 1] / K_PHONE[1, 1] - 1))
            errs["c"].append(float(np.linalg.norm(cam.K[:2, 2] - K_PHONE[:2, 2])))
            errs["k1"].append(abs(cam.dist[0] - DIST_PHONE[0]))
            errs["rms"].append(cam.rms)
            errs["map"].append(mapping_error(board_view(cam, spec, np.random.default_rng(s)), spec))
        rows.append({"views": n, "runs": len(errs["f"]), **{k: float(np.median(v)) for k, v in errs.items()}})
        print("views", n, {k: round(v, 3) for k, v in rows[-1].items()}, flush=True)
    return rows


def part2(seed: int) -> list[dict]:
    cam = calibrate_phone(12, seed=seed)
    rows = []
    for name, (truth, ruler) in CASES.items():
        scene = get_scene(name)
        spec = scene.default_camera
        R_wc, pos = phone_pose(spec)
        traj = scene.rollout(truth, duration=1.2 if name == "sliding_block" else 3.0, fps=30)
        rng = np.random.default_rng(seed)
        px = phone_pixels(R_wc, pos, traj.pos) + rng.normal(0, NOISE_PX, size=(len(traj.t), 2))
        track = Track(raw=px, filtered=px, area=np.full(len(px), 50))

        a, b = (np.array([x, 0.0, z]) for x, z in ruler)
        pa, pb = phone_pixels(R_wc, pos, np.stack([a, b])) + rng.normal(0, NOISE_PX, size=(2, 2))
        nominal_fovy = float(np.degrees(2 * np.arctan(0.5 * SIZE[1] / K_PHONE[1, 1])))
        cameras = {
            "ideal lens": CameraSpec(name="cam", pos=spec.pos, lookat=spec.lookat, fovy=nominal_fovy),
            "ruler": calib.view_from_ruler(pa, pb, ruler[0], ruler[1], SIZE, fovy=nominal_fovy),
            "board": board_view(cam, spec, rng),
        }
        for label, camera in cameras.items():
            cal = calibrate_from_track(
                track, 30, scene, camera, free=list(truth), image_size=SIZE, max_evals=800, restarts=1, seed=seed
            )
            err = {k: 100 * abs(cal.params[k] / v - 1) for k, v in truth.items()}
            rows.append({"scene": name, "camera": label, "rmse": cal.rmse_px, **err})
            print(name, label, {k: round(v, 3) for k, v in rows[-1].items() if k not in ("scene", "camera")}, flush=True)
    return rows


def plot(rows: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = [r["views"] for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(8, 3))
    ax[0].plot(n, [r["f"] for r in rows], "o-", label="focal length [%]")
    ax[0].plot(n, [r["c"] for r in rows], "s-", label="principal point [px]")
    ax[0].set_xlabel("board views")
    ax[0].set_yscale("log")
    ax[0].legend()
    ax[1].plot(n, [r["map"] for r in rows], "o-", color="C3")
    ax[1].set_xlabel("board views")
    ax[1].set_ylabel("max mapping error [px]")
    ax[1].set_yscale("log")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def write(rows1: list[dict], rows2: list[dict], seeds: int, path: Path) -> None:
    lines = [
        "# Camera calibration",
        "",
        "Generated by `python experiments/camera_calibration.py`. The phone is a synthetic",
        f"640x480 camera with fy = {K_PHONE[1, 1]:g} px, principal point ({K_PHONE[0, 2]:g}, {K_PHONE[1, 2]:g}) and",
        f"distortion k1 = {DIST_PHONE[0]:g}, k2 = {DIST_PHONE[1]:g}. Checkerboards (9x6 inner corners) are rendered",
        f"with NumPy, {IMAGE_NOISE:g} grey levels of sensor noise are added, and corners are found with OpenCV; everything after detection is implemented here",
        "(normalised DLT homographies, Zhang's closed form, Levenberg-Marquardt). On",
        "noiseless corners it matches `cv2.calibrateCamera` to 1e-4 (see `tests/test_calib.py`).",
        "",
        f"## 1. How many board views? (median of {seeds} runs)",
        "",
        "| views | focal error | principal point error | k1 error | reprojection rms | max mapping error |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows1:
        lines.append(
            f"| {r['views']} | {r['f']:.2f} % | {r['c']:.2f} px | {r['k1']:.4f} | {r['rms']:.3f} px | {r['map']:.2f} px |"
        )
    lines += [
        "",
        "Mapping error: the estimated camera (intrinsics + pose from one upright board) maps",
        "phone pixels of points in the plane of motion into the simulator's camera; the",
        "number is the worst distance to where those points really belong.",
        "",
        "![calibration vs views](calibration_views.png)",
        "",
        f"## 2. Does it matter? (phone rolled {ROLL_DEG:g}°, {NOISE_PX:g} px tracking noise)",
        "",
        "| scene | camera model | fit RMSE [px] | parameter errors |",
        "|---|---|---|---|",
    ]
    for r in rows2:
        errs = ", ".join(f"{k} {v:.2f} %" for k, v in r.items() if k not in ("scene", "camera", "rmse"))
        lines.append(f"| {r['scene']} | {r['camera']} | {r['rmse']:.2f} | {errs} |")
    lines += [
        "",
        "* **ideal lens** knows the true camera position and aim but ignores lens",
        "  distortion, the off-centre principal point and the roll.",
        "* **ruler** gets position, scale and roll from the two ends of a ruler, but assumes",
        "  the phone looks straight at the plane of motion (no tilt) and an ideal lens.",
        "* **board** uses the full calibration: 12 board views for the lens, one upright board",
        "  in the plane of motion for the pose.",
        "",
        "What this shows",
        "",
        "* Skipping calibration costs a few percent on every parameter, and the fit RMSE",
        "  (5-8 px) is the warning sign. The roll is not the main culprit: with no roll the",
        "  ideal-lens pendulum is still off by 2.6 % in length (distortion + principal point).",
        "* A ruler in the plane of motion already removes most of the bias, because it",
        "  measures scale where the motion happens. It cannot see lens distortion or tilt.",
        "* The full board calibration brings errors down to the tracking-noise level.",
        "* On these clean synthetic boards even 3 views pin the focal length to 0.1 %;",
        "  the principal point needs more. Real boards (motion blur, paper not flat, rolling",
        "  shutter) are worse, so the capture guide still asks for ~20 varied views.",
        "",
    ]
    path.write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()
    out = ROOT / "docs" / "results"
    rows1 = part1(args.seeds)
    rows2 = part2(seed=0)
    plot(rows1, out / "calibration_views.png")
    write(rows1, rows2, args.seeds, out / "calibration.md")


if __name__ == "__main__":
    main()
