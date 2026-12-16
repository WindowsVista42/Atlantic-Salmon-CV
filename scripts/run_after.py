"""Run a notebook headless once a file exists. Used to queue one notebook behind another that is running in Jupyter.

    python scripts/run_after.py --wait-for outputs/pose_ae/pose_aeinit_1f.pt --notebook notebooks/rgbd_ae_small.ipynb

The executed copy (with outputs) is written next to the log. The notebook resumes from its own checkpoints, so running this
again after an interruption continues where it stopped."""
import argparse, os, sys, time
from pathlib import Path

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait-for", required=True, help="file whose existence means the earlier notebook is done")
    ap.add_argument("--notebook", required=True)
    ap.add_argument("--out", default=None, help="executed copy (default: <notebook>.executed.ipynb in outputs/)")
    ap.add_argument("--skip-containing", action="append", default=[], help="skip code cells whose source contains this text (repeatable)")
    ap.add_argument("--close-kernel", type=int, default=None, metavar="PID",
                    help="after the file exists and that Jupyter kernel has been idle for a few minutes, shut the kernel down (frees its RAM and GPU memory)")
    ap.add_argument("--poll", type=float, default=30.0, help="seconds between checks")
    a = ap.parse_args()
    import nbformat
    from nbclient import NotebookClient

    wait, nbp = Path(a.wait_for).resolve(), Path(a.notebook).resolve()
    out = Path(a.out) if a.out else Path("outputs") / (nbp.stem + ".executed.ipynb")
    print(f"waiting for {wait}", flush=True)
    while not wait.exists():
        time.sleep(a.poll)
    if a.close_kernel:
        import psutil
        try:
            k = psutil.Process(a.close_kernel)
            assert "ipykernel" in " ".join(k.cmdline()), "not a Jupyter kernel"
            created = k.create_time()
            quiet = 0
            while quiet < 3:                         # idle = no loader workers and under 3 s of CPU in a minute, three minutes running
                t0 = k.cpu_times(); time.sleep(60); t1 = k.cpu_times()
                busy = (t1.user + t1.system) - (t0.user + t0.system) > 3 or k.children()
                quiet = 0 if busy else quiet + 1
            assert k.create_time() == created
            for c in k.children(recursive=True): c.kill()
            k.kill(); k.wait(30)
            print(f"closed kernel {a.close_kernel}", flush=True)
        except psutil.NoSuchProcess:
            print("kernel already gone", flush=True)
    time.sleep(15)                                   # let the earlier notebook finish writing and release the GPU
    print(f"found it, running {nbp.name}", flush=True)
    nb = nbformat.read(nbp, as_version=4)
    for c in nb.cells:
        if c.cell_type == "code" and any(t in c.source for t in a.skip_containing):
            print(f"skipping cell: {c.source.strip()[:60]}", flush=True)
            c.source = ""
    client = NotebookClient(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": str(nbp.parent)}})
    try:
        client.execute()
        print("notebook finished", flush=True)
    except Exception as e:
        print("notebook failed:", str(e)[-3000:], flush=True)
        raise
    finally:
        out.parent.mkdir(parents=True, exist_ok=True)
        nbformat.write(nb, out)
        print(f"wrote {out}", flush=True)
