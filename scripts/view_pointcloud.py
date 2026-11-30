"""Open a coloured point cloud (.ply, metres, ZED camera frame: x right, y down, z forward) in an Open3D window.

Usage:
    uv run python scripts/view_pointcloud.py outputs/pointclouds/<name>.ply [--point-size 2]
    uv run python scripts/view_pointcloud.py --live outputs/pointclouds/_live.npz     # follows a file that is rewritten

--live is what scripts/pointcloud_viewer.py launches: the window stays open and swaps in each new cloud as the
file changes, keeping whatever view you have rotated/zoomed to.

The view starts at the camera looking along +z. Mouse: left-drag rotate, wheel zoom, right-drag or ctrl+left-drag
pan; press H in the window to print all controls in the terminal. The small axes are at the camera
(red x right, green y down, blue z forward, 10 cm long).
"""

import argparse
import time
from pathlib import Path

import numpy as np
import open3d as o3d

from atlantic_salmon_cv.pointcloud import load_live


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("ply", type=Path, nargs="?")
    p.add_argument("--live", type=Path, default=None, help="npz file to follow (see above)")
    p.add_argument("--point-size", type=float, default=2.0)
    p.add_argument("--dark", action="store_true", help="dark background")
    args = p.parse_args()
    if args.live is None and args.ply is None:
        p.error("give a .ply file or --live <npz>")

    if args.live is not None:
        while not args.live.exists():            # wait for the first cloud
            time.sleep(0.2)
        pts_m, rgb = load_live(args.live)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts_m.astype(np.float64))
        pcd.colors = o3d.utility.Vector3dVector(rgb.astype(np.float64) / 255.0)
        title = f"live: {args.live.name}"
    else:
        pcd = o3d.io.read_point_cloud(str(args.ply))
        title = f"{args.ply.name}   ({len(pcd.points):,} points)"
    pts = np.asarray(pcd.points)
    if len(pts) == 0:
        raise SystemExit("no points")
    axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1)
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=title, width=1400, height=850)
    vis.add_geometry(pcd)
    vis.add_geometry(axes)
    opt = vis.get_render_option()
    opt.point_size = args.point_size
    opt.background_color = np.array([0.08, 0.08, 0.08] if args.dark else [1.0, 1.0, 1.0])
    ctr = vis.get_view_control()
    ctr.set_lookat(np.median(pts, axis=0))
    ctr.set_front([0.0, 0.0, -1.0])      # we sit at the camera (behind the cloud) looking along +z
    ctr.set_up([0.0, -1.0, 0.0])         # y points down in the camera frame
    ctr.set_zoom(0.6)
    if args.live is None:
        vis.run()
    else:
        last = args.live.stat().st_mtime_ns
        while vis.poll_events():
            vis.update_renderer()
            try:
                m = args.live.stat().st_mtime_ns
            except FileNotFoundError:
                m = last
            if m != last:
                last = m
                try:
                    pts_m, rgb = load_live(args.live)
                except Exception:
                    continue
                pcd.points = o3d.utility.Vector3dVector(pts_m.astype(np.float64))
                pcd.colors = o3d.utility.Vector3dVector(rgb.astype(np.float64) / 255.0)
                vis.update_geometry(pcd)         # keeps the camera where you left it
            time.sleep(0.01)
    vis.destroy_window()


if __name__ == "__main__":
    main()
