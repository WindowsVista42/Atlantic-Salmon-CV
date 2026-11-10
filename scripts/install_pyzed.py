"""Install pyzed into this project's .venv using the helper that ships with the ZED SDK.

Usage:
    uv run python scripts/install_pyzed.py

Runs get_python_api.py in a temp directory (it drops the downloaded wheels in the current directory),
then checks that `pyzed.sl` imports. Re-run it after any `uv sync`, which uninstalls pyzed.
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path


def main() -> None:
    sdk = Path(os.environ.get("ZED_SDK_ROOT_DIR", r"C:\Program Files (x86)\ZED SDK"))
    helper = sdk / "get_python_api.py"
    if not helper.exists():
        raise SystemExit(f"{helper} not found. Install the ZED SDK or set ZED_SDK_ROOT_DIR.")
    with tempfile.TemporaryDirectory() as tmp:
        if subprocess.run([sys.executable, str(helper)], cwd=tmp).returncode != 0:
            raise SystemExit("get_python_api.py failed (see output above).")
    check = Path(__file__).with_name("check_env.py")
    sys.exit(subprocess.run([sys.executable, str(check)]).returncode)


if __name__ == "__main__":
    main()
