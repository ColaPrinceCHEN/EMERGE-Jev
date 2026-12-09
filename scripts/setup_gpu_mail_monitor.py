#!/usr/bin/env python3
"""Install the GPU QQ Mail watcher as a user systemd service."""

import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mail-config", type=Path, required=True)
    parser.add_argument("--free-mib", type=int, default=40960)
    parser.add_argument("--interval", type=float, default=5)
    args = parser.parse_args()
    if args.free_mib < 1 or args.interval <= 0:
        parser.error("memory threshold and interval must be positive")
    config = args.mail_config.expanduser().resolve(strict=True)
    if config.stat().st_mode & 0o077:
        parser.error("Set the mail configuration file permissions to 600")
    gpus = subprocess.check_output(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
                                   text=True).split()
    if not gpus or not all(gpu.isdecimal() for gpu in gpus):
        raise RuntimeError("Could not enumerate physical GPUs")

    watcher = Path(__file__).resolve().with_name("watch_gpu_availability.py")
    command = [sys.executable, "-u", str(watcher), "--qq-mail-file", str(config),
               "--free-mib", str(args.free_mib), "--interval", str(args.interval), "--gpus", *gpus]
    # systemd applies its own escaping and specifier expansion to ExecStart.
    arguments = " ".join(json.dumps(value.replace("%", "%%").replace("$", "$$"), ensure_ascii=False)
                         for value in command)
    units = Path.home() / ".config/systemd/user"
    unit = units / "libero-gpu-mail.service"
    content = f"""[Unit]
Description=LIBERO GPU availability email monitor

[Service]
ExecStart={arguments}
Restart=on-failure
RestartSec=5
RestartPreventExitStatus=78

[Install]
WantedBy=default.target
"""
    systemctl = ["systemctl", "--user"]
    subprocess.run([*systemctl, "show-environment"], check=True, stdout=subprocess.DEVNULL)
    if unit.exists() and unit.read_text() != content:
        raise FileExistsError(f"Existing unit preserved; update its ExecStart or migrate it first: {unit}")
    units.mkdir(parents=True, exist_ok=True)
    if not unit.exists():
        unit.write_text(content)
    subprocess.run([*systemctl, "daemon-reload"], check=True)
    subprocess.run([*systemctl, "enable", "--now", unit.name], check=True)
    subprocess.run([*systemctl, "is-active", unit.name], check=True)
    pid = subprocess.check_output([*systemctl, "show", unit.name, "-p", "MainPID", "--value"], text=True).strip()
    running = (Path("/proc") / pid / "cmdline").read_bytes().rstrip(b"\0").decode().split("\0")
    if "--gpus" not in running or running[running.index("--gpus") + 1:] != gpus:
        raise RuntimeError("Running GPU list differs from the server. Inspect existing service overrides.")
    print("Monitored physical GPUs: " + ", ".join(gpus))


if __name__ == "__main__":
    main()
