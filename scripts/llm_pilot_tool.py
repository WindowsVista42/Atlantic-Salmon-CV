"""Helper for the LLM annotation pilot (see scripts/llm_pilot.py). Needs only numpy and opencv, no project code, so the model doing
the annotating can run it from any python.

    python llm_pilot_tool.py --data DIR crop ID [U0 V0 U1 V1] [--scale S] [--out DIR]
        writes ID_rgb.png and ID_depth.png: the picture (or a crop of it) enlarged, with a grid labelled in ORIGINAL pixel coordinates.
        The depth picture is colour coded: blue = near, red = far, black = no reading.
    python llm_pilot_tool.py --data DIR depth ID U V [--r 3]
        depth under pixel (U, V): median of the valid readings in a (2r+1) square, their spread, and the 3D point it gives (mm).
    python llm_pilot_tool.py --data DIR check ANSWERS.json ID [--out DIR]
        for each fish in your answer: segment lengths, fork length, the surface depth under each point next to your z, and writes
        ID_check.png with your points drawn on the picture.

Pixels are in the 640x360 pictures, (0, 0) top left, u right, v down. z is distance from the camera in millimetres.
3D point: X = (u - cx) z / fx, Y = (v - cy) z / fy, Z = z (mm; x right, y down, z forward).
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

KP_NAMES = ["snout tip", "head/gill cover", "front body", "rear body", "caudal peduncle", "tail fork"]
KP_BGR = [(64, 64, 255), (48, 160, 255), (64, 238, 255), (96, 224, 64), (255, 160, 64), (255, 96, 192)]
NEAR, FAR = 300.0, 3000.0


def load(data: Path, fid: str):
    d = Path(data)
    rgb = cv2.imread(str(d / "frames" / f"{fid}.rgb.png"))
    depth = cv2.imread(str(d / "frames" / f"{fid}.depth.png"), cv2.IMREAD_UNCHANGED).astype(np.float32)
    K = json.loads((d / "frames" / f"{fid}.json").read_text())["K"]
    if rgb is None:
        raise SystemExit(f"no frame {fid} in {d / 'frames'}")
    return rgb, depth, K


def depth_vis(depth):
    t = np.clip((depth - NEAR) / (FAR - NEAR), 0, 1)
    img = cv2.applyColorMap((t * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    img[depth <= 0] = 0
    return img


def grid(img, box, scale, step=None):
    """Draw grid lines and labels in original pixel coordinates on an enlarged crop."""
    u0, v0, u1, v1 = box
    step = step or (10 if (u1 - u0) <= 100 else 25 if (u1 - u0) <= 250 else 50)
    out = img.copy()
    for u in range(int(np.ceil(u0 / step) * step), int(u1) + 1, step):
        x = int(round((u - u0) * scale))
        cv2.line(out, (x, 0), (x, out.shape[0]), (255, 255, 255), 1)
        cv2.putText(out, str(u), (x + 2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    for v in range(int(np.ceil(v0 / step) * step), int(v1) + 1, step):
        y = int(round((v - v0) * scale))
        cv2.line(out, (0, y), (out.shape[1], y), (255, 255, 255), 1)
        cv2.putText(out, str(v), (2, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    return cv2.addWeighted(out, 0.45, img, 0.55, 0)


def crop(rgb, depth, box, scale):
    u0, v0, u1, v1 = [int(round(x)) for x in box]
    u0, v0 = max(u0, 0), max(v0, 0)
    u1, v1 = min(u1, rgb.shape[1]), min(v1, rgb.shape[0])
    size = (int((u1 - u0) * scale), int((v1 - v0) * scale))
    r = cv2.resize(rgb[v0:v1, u0:u1], size, interpolation=cv2.INTER_CUBIC)
    d = cv2.resize(depth_vis(depth)[v0:v1, u0:u1], size, interpolation=cv2.INTER_NEAREST)
    return grid(r, (u0, v0, u1, v1), scale), grid(d, (u0, v0, u1, v1), scale)


def window(depth, u, v, r):
    u, v = int(round(u)), int(round(v))
    w = depth[max(v - r, 0): v + r + 1, max(u - r, 0): u + r + 1]
    w = w[w > 0]
    return w


def xyz(u, v, z, K):
    return np.array([(u - K[2]) * z / K[0], (v - K[3]) * z / K[1], z])


def cmd_crop(a):
    rgb, depth, _ = load(a.data, a.id)
    H, W = rgb.shape[:2]
    box = a.box if a.box else [0, 0, W, H]
    scale = a.scale or max(1.0, min(8.0, 1280 / max(box[2] - box[0], 1)))
    r, d = crop(rgb, depth, box, scale)
    out = Path(a.out or ".")
    out.mkdir(parents=True, exist_ok=True)
    tag = "" if not a.box else "_" + "_".join(str(int(x)) for x in box)
    cv2.imwrite(str(out / f"{a.id}{tag}_rgb.png"), r)
    cv2.imwrite(str(out / f"{a.id}{tag}_depth.png"), d)
    print(out / f"{a.id}{tag}_rgb.png")
    print(out / f"{a.id}{tag}_depth.png")
    print(f"image {W}x{H}; depth colours: blue {NEAR:.0f} mm .. red {FAR:.0f} mm, black = no reading")


def cmd_depth(a):
    _, depth, K = load(a.data, a.id)
    w = window(depth, a.u, a.v, a.r)
    if not len(w):
        print("no valid depth readings there")
        return
    z = float(np.median(w))
    print(f"median {z:.0f} mm  (min {w.min():.0f}, max {w.max():.0f}, {len(w)} of {(2 * a.r + 1) ** 2} pixels valid)")
    print("3D (mm): x %.0f  y %.0f  z %.0f" % tuple(xyz(a.u, a.v, z, K)))


def cmd_check(a):
    rgb, depth, K = load(a.data, a.id)
    ans = json.loads(Path(a.answers).read_text())
    rec = ans.get(a.id)
    if rec is None:
        raise SystemExit(f"{a.id} is not in {a.answers}")
    fish = rec.get("fish", [])
    print(f"{a.id}: {len(fish)} fish")
    big = cv2.resize(rgb, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    for n, f in enumerate(fish, 1):
        k = np.array(f["kps"], float)
        if k.shape != (6, 3):
            print(f" fish {n}: needs 6 points of [u, v, z], got shape {k.shape}")
            continue
        P = np.array([xyz(*p, K) for p in k])
        seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
        print(f" fish {n}: fork length (snout to tail fork) {np.linalg.norm(P[0] - P[5]) / 10:.1f} cm; segments (cm) "
              + " ".join(f"{s / 10:.1f}" for s in seg))
        for i, (u, v, z) in enumerate(k):
            w = window(depth, u, v, 2)
            surf = f"{np.median(w):.0f}" if len(w) else "none"
            print(f"   {i + 1} {KP_NAMES[i]:16s} u={u:.0f} v={v:.0f} z={z:.0f}  surface depth there {surf}")
        pts = (k[:, :2] * 2).astype(int)
        for i in range(5):
            cv2.line(big, tuple(pts[i]), tuple(pts[i + 1]), (255, 255, 255), 1, cv2.LINE_AA)
        for i, p in enumerate(pts):
            cv2.circle(big, tuple(p), 5, KP_BGR[i], -1, cv2.LINE_AA)
            cv2.circle(big, tuple(p), 6, (0, 0, 0), 1, cv2.LINE_AA)
            cv2.putText(big, str(i + 1), (p[0] + 7, p[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    out = Path(a.out or ".")
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / f"{a.id}_check.png"), big)
    print(out / f"{a.id}_check.png")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("crop")
    c.add_argument("id")
    c.add_argument("box", nargs="*", type=float)
    c.add_argument("--scale", type=float)
    c.add_argument("--out")
    d = sub.add_parser("depth")
    d.add_argument("id")
    d.add_argument("u", type=float)
    d.add_argument("v", type=float)
    d.add_argument("--r", type=int, default=3)
    k = sub.add_parser("check")
    k.add_argument("answers")
    k.add_argument("id")
    k.add_argument("--out")
    a = p.parse_args()
    if a.cmd == "crop" and a.box and len(a.box) != 4:
        raise SystemExit("crop takes either no box or U0 V0 U1 V1")
    {"crop": cmd_crop, "depth": cmd_depth, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    main()
