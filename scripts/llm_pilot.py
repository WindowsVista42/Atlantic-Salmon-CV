"""Pilot: can a vision LLM annotate fish frames from a few examples? Steps:

    prepare   snapshot labels, pick example frames (recording A) and test frames (recording B, human-confirmed), write the pictures
              the model sees to outputs/llm_pilot/data and the ground truth to --truth (keep it out of the model's reach)
    score     compare outputs/llm_pilot/answers/*.json with the truth -> outputs/llm_pilot/results.json
    report    outputs/llm_pilot/report.html (pictures + tables)

The model works from 640x360 pictures (the size the network trains on) plus a depth map, and uses scripts/llm_pilot_tool.py
for crops, depth lookups and self-checks.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from atlantic_salmon_cv.annot_view import KP_RGB, project  # noqa: E402
from atlantic_salmon_cv.fishnet_data import cache_dir, discover_sources, frame_file, read_cache_entry  # noqa: E402
from atlantic_salmon_cv.paths import OUTPUTS_DIR  # noqa: E402
from llm_pilot_tool import depth_vis, window  # noqa: E402

PILOT = OUTPUTS_DIR / "llm_pilot"
KP_BGR = [c[::-1] for c in KP_RGB]
EXAMPLE_REC, TEST_REC = "13-03-34", "13-16-45"


def pick_sources():
    srcs = discover_sources(log=lambda *a: None)
    ex = next(s for s in srcs if EXAMPLE_REC in s.key)
    te = next(s for s in srcs if TEST_REC in s.key)
    return ex, te


def draw_fish(img, uvs, scale=2.0, label=True):
    out = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    for uv in uvs:
        pts = (np.asarray(uv) * scale).astype(int)
        for i in range(5):
            cv2.line(out, tuple(pts[i]), tuple(pts[i + 1]), (255, 255, 255), 1, cv2.LINE_AA)
        for i, p in enumerate(pts):
            cv2.circle(out, tuple(p), 5, KP_BGR[i], -1, cv2.LINE_AA)
            cv2.circle(out, tuple(p), 6, (0, 0, 0), 1, cv2.LINE_AA)
            if label:
                cv2.putText(out, str(i + 1), (p[0] + 7, p[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def write_frame(dst: Path, name: str, rgb, depth, K):
    dst.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst / f"{name}.rgb.png"), rgb)
    cv2.imwrite(str(dst / f"{name}.depth.png"), depth.astype(np.uint16))
    cv2.imwrite(str(dst / f"{name}.depthvis.png"), depth_vis(depth))
    (dst / f"{name}.json").write_text(json.dumps({"K": [float(x) for x in K]}))


def fish_record(P, K, depth):
    """Ground truth fish (6, 3) mm -> [[u, v, z]] * 6 plus the surface depth under each point."""
    uv = project(P, K)
    kps = [[round(float(u), 1), round(float(v), 1), round(float(p[2]))] for (u, v), p in zip(uv, P)]
    surf = []
    for u, v in uv:
        w = window(depth, u, v, 2)
        surf.append(round(float(np.median(w))) if len(w) else None)
    return kps, surf


def cmd_candidates(a):
    """Contact sheet of random labelled frames from the example recording, to choose examples by eye."""
    ex, _ = pick_sources()
    rng = np.random.default_rng(a.seed)
    idx = rng.choice(ex.labeled, size=min(a.n, len(ex.labeled)), replace=False)
    tiles = []
    for i in sorted(idx):
        rgb, depth, K = read_cache_entry(frame_file(ex, int(i)))
        uv = [project(P, K) for P in ex.frames[int(i)]]
        t = draw_fish(rgb, uv, 1.0)
        cv2.putText(t, f"{i} ({len(uv)})", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        tiles.append(t)
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.vstack(rows))
    print(out, sorted(int(i) for i in idx))


def cmd_prepare(a):
    ex, te = pick_sources()
    data = PILOT / "data"
    rng = np.random.default_rng(a.seed)
    truth = {"examples": {}, "test": {}}
    answers = {}
    # examples: chosen by eye from the candidate sheets
    ex_frames = {"labeled": [int(x) for x in a.example_fish.split(",")], "empty": [int(x) for x in a.example_empty.split(",")]}
    n = 0
    for kind in ("labeled", "empty"):
        for i in ex_frames[kind]:
            n += 1
            name = f"ex{n}"
            rgb, depth, K = read_cache_entry(frame_file(ex, i))
            write_frame(data / "examples", name, rgb, depth, K)
            fish = []
            if kind == "labeled":
                for P in ex.frames[i]:
                    kps, surf = fish_record(P, K, depth)
                    fish.append({"kps": kps, "surface_depth_under_each_point": surf})
                uv = [project(P, K) for P in ex.frames[i]]
                cv2.imwrite(str(data / "examples" / f"{name}.annotated.png"), draw_fish(rgb, uv, 2.0))
            answers[name] = {"fish": fish}
    (data / "examples" / "answers.json").write_text(json.dumps(answers, indent=1))

    # test frames: confirmed labelled (stratified by fish count) + confirmed empty, ids shuffled
    cached = lambda i: frame_file(te, i).exists()
    lab = [i for i in te.labeled if cached(i)]
    by_n = {1: [], 2: [], 3: []}
    for i in lab:
        by_n[min(len(te.frames[i]), 3)].append(i)
    chosen = []
    for k, want in zip((1, 2, 3), (a.n1, a.n2, a.n3)):
        pool = by_n[k]
        chosen += [int(x) for x in rng.choice(pool, size=min(want, len(pool)), replace=False)]
    empt = [int(x) for x in rng.choice([i for i in te.empty if cached(i)], size=a.n_empty, replace=False)]
    allf = chosen + empt
    order = rng.permutation(len(allf))
    for rank, j in enumerate(order, 1):
        i = allf[j]
        tid = f"t{rank:02d}"
        rgb, depth, K = read_cache_entry(frame_file(te, i))
        write_frame(data / "frames", tid, rgb, depth, K)
        truth["test"][tid] = {"recording": te.key, "frame": i, "K": [float(x) for x in K],
                              "fish": [np.asarray(P, float).tolist() for P in te.frames[i]]}
    truth["examples"] = {"recording": ex.key, "frames": ex_frames}
    t = Path(a.truth)
    t.parent.mkdir(parents=True, exist_ok=True)
    t.write_text(json.dumps(truth))
    print(f"{len(allf)} test frames ({len(chosen)} with fish, {len(empt)} empty); examples {ex_frames}; truth -> {t}")

# ---- scoring ------------------------------------------------------------------------------------------------------------------
MATCH_PX = 60.0          # a predicted fish is "the same fish" when its keypoints are this close (mean pixels) to a human one


def backproject(kps, K):
    k = np.asarray(kps, float)
    return np.stack([(k[:, 0] - K[2]) * k[:, 2] / K[0], (k[:, 1] - K[3]) * k[:, 2] / K[1], k[:, 2]], 1)


def assign(cost):
    """Minimum-cost one-to-one assignment (brute force; there are only a few fish per frame)."""
    import itertools
    n, m = cost.shape
    if n <= m:
        best = min(itertools.permutations(range(m), n), key=lambda c: sum(cost[i, j] for i, j in enumerate(c)))
        return list(enumerate(best))
    best = min(itertools.permutations(range(n), m), key=lambda c: sum(cost[i, j] for j, i in enumerate(c)))
    return [(i, j) for j, i in enumerate(best)]


def load_answers():
    ans = {}
    for f in sorted((PILOT / "answers").glob("agent*.json")):
        for k, v in json.loads(f.read_text()).items():
            ans[k] = {**v, "agent": f.stem}
    return ans


def lookup_z(depth, kps):
    """Depth-map reading under each predicted pixel (median of a 5x5 window); the predicted z where the map has a hole."""
    out = []
    for u, v, z in kps:
        w = window(depth, u, v, 2)
        out.append(float(np.median(w)) if len(w) else float(z))
    return np.array(out)


def cmd_score(a):
    truth = json.loads(Path(a.truth).read_text())
    ans = load_answers()
    frames, matched = {}, []
    for tid, t in truth["test"].items():
        K = t["K"]
        gt = [np.asarray(P, float) for P in t["fish"]]
        depth = cv2.imread(str(PILOT / "data" / "frames" / f"{tid}.depth.png"), cv2.IMREAD_UNCHANGED).astype(np.float32)
        rec = ans.get(tid)
        pr = []
        if rec is not None:
            for f in rec.get("fish", []):
                k = np.asarray(f["kps"], float)
                if k.shape == (6, 3):
                    pr.append({"kps": k, "conf": f.get("confidence")})
        gt_uv = [project(P, K) for P in gt]
        cost = np.zeros((len(gt), len(pr)))
        for i, g in enumerate(gt_uv):
            for j, p in enumerate(pr):
                d1 = np.linalg.norm(g - p["kps"][:, :2], axis=1).mean()
                d2 = np.linalg.norm(g - p["kps"][::-1, :2], axis=1).mean()
                cost[i, j] = min(d1, d2)
        pairs = []
        if cost.size:
            for i, j in assign(cost):
                if cost[i, j] <= MATCH_PX:
                    pairs.append((i, j))
        used_g = {i for i, _ in pairs}
        used_p = {j for _, j in pairs}
        fr = {"answered": rec is not None, "agent": rec["agent"] if rec else None, "notes": rec.get("notes") if rec else None,
              "n_gt": len(gt), "n_pred": len(pr), "matches": [], "missed": [i for i in range(len(gt)) if i not in used_g],
              "spurious": [j for j in range(len(pr)) if j not in used_p], "conf": [p["conf"] for p in pr],
              "pred": [p["kps"].tolist() for p in pr], "gt": [P.tolist() for P in gt], "K": K,
              "recording": t["recording"], "frame": t["frame"]}
        for i, j in pairs:
            g, p = gt[i], pr[j]["kps"]
            flipped = np.linalg.norm(gt_uv[i] - p[::-1, :2], axis=1).mean() < np.linalg.norm(gt_uv[i] - p[:, :2], axis=1).mean()
            if flipped:
                p = p[::-1]
            zl = lookup_z(depth, p)
            P_a = backproject(p, K)
            P_l = backproject(np.column_stack([p[:, :2], zl]), K)
            m = {"gt": i, "pred": j, "flipped": bool(flipped), "conf": pr[j]["conf"],
                 "px": np.linalg.norm(gt_uv[i] - p[:, :2], axis=1).tolist(),
                 "dz": (p[:, 2] - g[:, 2]).tolist(), "dz_lookup": (zl - g[:, 2]).tolist(),
                 "e3d": np.linalg.norm(P_a - g, axis=1).tolist(), "e3d_lookup": np.linalg.norm(P_l - g, axis=1).tolist(),
                 "fork_gt": float(np.linalg.norm(g[0] - g[5])), "fork_pred": float(np.linalg.norm(P_a[0] - P_a[5])),
                 "fork_pred_lookup": float(np.linalg.norm(P_l[0] - P_l[5]))}
            fr["matches"].append(m)
            matched.append(m)
        frames[tid] = fr
    res = {"frames": frames, "match_px": MATCH_PX}
    (PILOT / "results.json").write_text(json.dumps(res))
    print(summary_text(res))


def summary_text(res):
    fr = res["frames"].values()
    ms = [m for f in fr for m in f["matches"]]
    n_gt = sum(f["n_gt"] for f in fr)
    n_pred = sum(f["n_pred"] for f in fr)
    lines = [f"frames {len(res['frames'])}, answered {sum(f['answered'] for f in fr)}",
             f"fish: human {n_gt}, model-answer {n_pred}, matched {len(ms)}, missed {sum(len(f['missed']) for f in fr)}, "
             f"spurious {sum(len(f['spurious']) for f in fr)}"]
    if ms:
        px = np.array([m["px"] for m in ms])
        for key in ("e3d", "e3d_lookup"):
            e = np.array([m[key] for m in ms])
            lines.append(f"{key}: median {np.median(e):.0f} mm, mean {e.mean():.0f} mm")
        lines.append(f"pixel error: median {np.median(px):.1f}, mean {px.mean():.1f}; flipped {sum(m['flipped'] for m in ms)}")
        fe = np.array([abs(m["fork_pred"] - m["fork_gt"]) / m["fork_gt"] for m in ms])
        lines.append(f"fork length error: median {100 * np.median(fe):.1f}%, mean {100 * fe.mean():.1f}%")
    return "\n".join(lines)

# ---- report -------------------------------------------------------------------------------------------------------------------
import base64  # noqa: E402
import html  # noqa: E402

HUMAN, AGENT = "#2a6f97", "#e07a1f"
KPN = ["snout tip", "head / gill", "front body", "rear body", "caudal peduncle", "tail fork"]


def b64(img, q=82):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return base64.b64encode(buf).decode()


def fig_b64(fig):
    import io
    bio = io.BytesIO()
    fig.savefig(bio, format="png", dpi=110, bbox_inches="tight")
    return base64.b64encode(bio.getvalue()).decode()


def overlay(rgb, gt_uv, pr_uv, scale=1.6):
    out = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    hb, ab = tuple(int(HUMAN[i:i + 2], 16) for i in (5, 3, 1)), tuple(int(AGENT[i:i + 2], 16) for i in (5, 3, 1))
    for uvs, col, dash in ((gt_uv, hb, False), (pr_uv, ab, True)):
        for uv in uvs:
            pts = (np.asarray(uv)[:, :2] * scale).astype(int)
            for i in range(5):
                cv2.line(out, tuple(pts[i]), tuple(pts[i + 1]), (0, 0, 0), 4, cv2.LINE_AA)
                cv2.line(out, tuple(pts[i]), tuple(pts[i + 1]), col, 2, cv2.LINE_AA)
            for i, q in enumerate(pts):
                cv2.circle(out, tuple(q), 6, (0, 0, 0), -1, cv2.LINE_AA)
                cv2.circle(out, tuple(q), 4, col, -1, cv2.LINE_AA)
                if i in (0, 5):
                    cv2.putText(out, "H" if i == 0 else "T", (q[0] + 7, q[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def cmd_report(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res = json.loads((PILOT / "results.json").read_text())
    fr = res["frames"]
    ms = [(tid, m) for tid, f in fr.items() for m in f["matches"]]
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888", "axes.grid": True,
                         "grid.color": "#e6e6e6", "axes.axisbelow": True})
    figs = {}
    if ms:
        px = np.array([m["px"] for _, m in ms])
        e3 = np.array([m["e3d"] for _, m in ms])
        e3l = np.array([m["e3d_lookup"] for _, m in ms])
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
        x = np.arange(6)
        ax[0].bar(x, np.median(px, 0), color=AGENT, width=0.6)
        ax[0].set_xticks(x, KPN, rotation=25, ha="right")
        ax[0].set_ylabel("median pixel error")
        ax[0].set_title("Where the pixel position is off")
        w = 0.38
        ax[1].bar(x - w / 2, np.median(e3, 0), w, color=AGENT, label="z as the model wrote it")
        ax[1].bar(x + w / 2, np.median(e3l, 0), w, color="#9a9a9a", label="z from the depth map under its pixel")
        ax[1].set_xticks(x, KPN, rotation=25, ha="right")
        ax[1].set_ylabel("median 3D error (mm)")
        ax[1].set_title("3D error per keypoint")
        ax[1].legend(frameon=False, fontsize=8)
        figs["kp"] = fig_b64(fig)
        plt.close(fig)

        fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
        fg = np.array([m["fork_gt"] for _, m in ms]) / 10
        fp = np.array([m["fork_pred"] for _, m in ms]) / 10
        ax[0].scatter(fg, fp, color=AGENT, s=22)
        lim = [min(fg.min(), fp.min()) - 5, max(fg.max(), fp.max()) + 5]
        ax[0].plot(lim, lim, color="#888", lw=1)
        ax[0].set_xlabel("human fork length (cm)")
        ax[0].set_ylabel("model fork length (cm)")
        ax[0].set_title("Fork length")
        gz = np.array([[0] * 0 for _ in ms]) if False else None
        dz = np.array([m["dz"] for _, m in ms]).ravel()
        dzl = np.array([m["dz_lookup"] for _, m in ms]).ravel()
        bins = np.linspace(-600, 600, 41)
        ax[1].hist(dz, bins, color=AGENT, alpha=0.6, label="as written")
        ax[1].hist(dzl, bins, color="#6a6a6a", alpha=0.5, label="depth-map lookup")
        ax[1].axvline(0, color="#444", lw=1)
        ax[1].set_xlabel("z error (mm)")
        ax[1].set_ylabel("keypoints")
        ax[1].set_title("Depth error")
        ax[1].legend(frameon=False, fontsize=8)
        ax[2].hist(e3.ravel(), np.linspace(0, 1000, 41), color=AGENT)
        ax[2].set_xlabel("3D error per keypoint (mm)")
        ax[2].set_ylabel("keypoints")
        ax[2].set_title("3D error")
        figs["dist"] = fig_b64(fig)
        plt.close(fig)

    # per-frame cards
    cards = []
    for tid, f in fr.items():
        rgb = cv2.imread(str(PILOT / "data" / "frames" / f"{tid}.rgb.png"))
        K = f["K"]
        gt_uv = [project(np.asarray(P), K) for P in f["gt"]]
        pr_uv = [np.asarray(k) for k in f["pred"]]
        if f["n_gt"] == 0 and f["n_pred"] == 0:
            tag, cls = "both empty", "ok"
        elif f["n_gt"] == 0:
            tag, cls = f"false alarm: {f['n_pred']} fish where the human marked empty", "bad"
        else:
            tag = f"human {f['n_gt']} / model {f['n_pred']}; matched {len(f['matches'])}, missed {len(f['missed'])}, spurious {len(f['spurious'])}"
            cls = "ok" if len(f["matches"]) == f["n_gt"] and not f["spurious"] else "mid"
        rows = ""
        for m in f["matches"]:
            rows += (f"<tr><td>fish {m['gt'] + 1}{' (head/tail swapped)' if m['flipped'] else ''}</td>"
                     f"<td>{np.mean(m['px']):.0f} px</td><td>{np.mean(m['e3d']):.0f} mm</td><td>{np.mean(m['e3d_lookup']):.0f} mm</td>"
                     f"<td>{m['fork_gt'] / 10:.0f} / {m['fork_pred'] / 10:.0f} cm</td></tr>")
        table = ("<table class=t><tr><th></th><th>mean px err</th><th>3D err</th><th>3D err (depth lookup)</th><th>fork human / model</th></tr>" + rows + "</table>") if rows else ""
        cards.append(f"<div class='card {cls}'><h3>{tid} <small>{html.escape(f['recording'][-40:-0][:30])} frame {f['frame']}</small></h3>"
                     f"<p>{tag}</p><img src='data:image/jpeg;base64,{b64(overlay(rgb, gt_uv, pr_uv))}'>{table}"
                     f"<p class=n>{html.escape(f['notes'] or '')}</p></div>")

    summ = html.escape(summary_text(res))
    f_all = list(fr.values())
    empt = [f for f in f_all if f["n_gt"] == 0]
    lab = [f for f in f_all if f["n_gt"] > 0]
    det = (f"Frames the human marked empty: {len(empt)}, model also said empty on {sum(f['n_pred'] == 0 for f in empt)}. "
           f"Frames with fish: {len(lab)}, model found at least one matching fish on {sum(bool(f['matches']) for f in lab)}.")
    page = f"""<!doctype html><meta charset=utf-8><title>LLM annotation pilot</title>
<style>body{{font:15px/1.5 system-ui,sans-serif;max-width:1100px;margin:24px auto;padding:0 16px;color:#222}}
.card{{display:inline-block;vertical-align:top;width:520px;margin:8px;padding:10px;border:1px solid #ddd;border-radius:8px}}
.card.ok{{border-left:6px solid #3b8e5a}}.card.mid{{border-left:6px solid #d9a21b}}.card.bad{{border-left:6px solid #c0392b}}
.card img{{width:100%}}h3{{margin:0}}h3 small{{color:#777;font-weight:400}}.n{{color:#555;font-size:13px}}
.t{{border-collapse:collapse;font-size:13px;width:100%}}.t td,.t th{{border-top:1px solid #eee;padding:2px 6px;text-align:left}}
pre{{background:#f6f6f6;padding:10px;border-radius:6px}}.key span{{display:inline-block;width:14px;height:14px;vertical-align:-2px;border-radius:7px}}</style>
<h1>Can a vision LLM annotate salmon frames?</h1>
<p class=key><span style="background:{HUMAN}"></span> human annotation &nbsp; <span style="background:{AGENT}"></span> Sonnet annotation. H = snout, T = tail fork. Cards are outlined green when every human fish was found and nothing extra was drawn, amber when partly, red for a false alarm.</p>
<pre>{summ}</pre><p>{det}</p>
{"<img src='data:image/png;base64," + figs['kp'] + "'><br><img src='data:image/png;base64," + figs['dist'] + "'>" if figs else ""}
<h2>Every test frame</h2>{''.join(cards)}"""
    out = PILOT / "report.html"
    out.write_text(page, encoding="utf-8")
    print(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("candidates")
    c.add_argument("--n", type=int, default=12)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--out", required=True)
    c.set_defaults(fn=cmd_candidates)
    r = sub.add_parser("prepare")
    r.add_argument("--truth", required=True, help="where to write the ground truth (outside the model's reach while it works)")
    r.add_argument("--example-fish", required=True, help="comma separated frame numbers from the example recording")
    r.add_argument("--example-empty", required=True)
    r.add_argument("--n1", type=int, default=9)
    r.add_argument("--n2", type=int, default=6)
    r.add_argument("--n3", type=int, default=3)
    r.add_argument("--n-empty", type=int, default=6)
    r.add_argument("--seed", type=int, default=1)
    r.set_defaults(fn=cmd_prepare)
    rp = sub.add_parser("report")
    rp.set_defaults(fn=cmd_report)
    sc = sub.add_parser("score")
    sc.add_argument("--truth", required=True)
    sc.set_defaults(fn=cmd_score)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
