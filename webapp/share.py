"""Put the web app behind a public link for a limited time.

    python webapp/share.py [--minutes 60] [--threads 4] [--tag v0.1] [--seed 0]

Starts webapp/server.py on this machine only, without the recordings (--no-video: the page
shows keypoint drawings, never a frame of a video), and opens a tunnel to it through the
public relay that Gradio's share links use. The result is one address of the form
https://<random>.gradio.live/?token=<token> that works from any browser until the time is up.
The address is written to logs/webapp_share_link.txt, readable only by the owner, and not to
the job log. Anyone who is given the address can use the page, so keep it to yourself or pass
it on with that in mind, and never put it in a repository.

Only the standard library is used here. The tunnel program is the one Gradio downloads
(frpc); it is fetched once into the cache folder and its checksum is verified every time.
Check that the machine you run this on allows such tunnels before using it.
"""
import argparse
import hashlib
import json
import os
import re
import secrets
import signal
import stat
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from ethsl import paths  # noqa: E402

RELAY = "https://api.gradio.app/v3/tunnel-request"
FRPC_URL = "https://cdn-media.huggingface.co/frpc-gradio-0.3/frpc_linux_amd64"
FRPC_SHA256 = "c791d1f047b41ff5885772fc4bf20b797c6059bbd82abb9e31de15e55d6a57c4"
FRPC = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "gradio" / "frpc" / "frpc_linux_amd64_v0.3"
ADDRESS = "webapp_address_share.txt"
LINK = paths.LOGS / "webapp_share_link.txt"


def tunnel_program():
    if not FRPC.exists():
        FRPC.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(FRPC_URL, timeout=60) as response:
            FRPC.write_bytes(response.read())
        FRPC.chmod(FRPC.stat().st_mode | stat.S_IEXEC)
    if hashlib.sha256(FRPC.read_bytes()).hexdigest() != FRPC_SHA256:
        sys.exit(f"{FRPC} is not the expected tunnel program (checksum differs); delete it and try again")
    return str(FRPC)


def open_tunnel(port, folder):
    """Start the tunnel to 127.0.0.1:port; returns (process, public address)."""
    with urllib.request.urlopen(RELAY, timeout=30) as response:
        relay = json.loads(response.read())[0]
    certificate = Path(folder) / "relay.pem"
    certificate.write_text(relay["root_ca"])
    proc = subprocess.Popen(
        [tunnel_program(), "http", "-n", secrets.token_urlsafe(32), "-l", str(port), "-i", "127.0.0.1", "--uc", "--sd", "random", "--ue",
         "--server_addr", f"{relay['host']}:{int(relay['port'])}", "--disable_log_color", "--tls_enable", "--tls_trusted_ca_file", str(certificate)],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    deadline = time.time() + 40
    while time.time() < deadline:
        line = proc.stdout.readline()
        if not line and proc.poll() is not None:
            break
        found = re.search(r"start proxy success: (https://\S+)", line)
        if found:
            return proc, found.group(1)
        if "login to server failed" in line:
            break
    proc.terminate()
    sys.exit("the public relay did not give an address")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=60, help="how long the public link stays up")
    ap.add_argument("--threads", type=int, default=min(8, len(os.sched_getaffinity(0))))
    ap.add_argument("--tag", default="v0.1")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    address_file = paths.LOGS / ADDRESS
    address_file.unlink(missing_ok=True)
    server = subprocess.Popen([sys.executable, str(CODE / "webapp" / "server.py"), "--host", "127.0.0.1", "--port", "0", "--no-video",
                               "--minutes", str(args.minutes), "--threads", str(args.threads), "--tag", args.tag, "--seed", str(args.seed),
                               "--address-file", ADDRESS])
    tunnel = None

    def stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    try:
        while not address_file.exists():                 # the server writes it when it is ready
            if server.poll() is not None:
                sys.exit("the server did not start")
            time.sleep(1)
        local = re.search(r"http://127\.0\.0\.1:(\d+)/\?token=(\S+)", address_file.read_text())
        port, token = int(local.group(1)), local.group(2)
        with tempfile.TemporaryDirectory(prefix="ethsl_share_") as folder:
            tunnel, public = open_tunnel(port, folder)
            until = datetime.now() + timedelta(minutes=args.minutes)
            LINK.unlink(missing_ok=True)
            fd = os.open(LINK, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w") as f:
                f.write(f"{public}/?token={token}\nworks until {until:%H:%M} (local time of the server); recordings are not served, only keypoint drawings\n")
            print(f"public link is up until {until:%H:%M}; it is written to {LINK.name} in the logs folder", flush=True)
            while server.poll() is None and tunnel.poll() is None:
                time.sleep(2)
            print("the tunnel closed early" if server.poll() is None else "time is up, the server has stopped", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        for proc in (tunnel, server):
            if proc is not None and proc.poll() is None:
                proc.terminate()
        LINK.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
