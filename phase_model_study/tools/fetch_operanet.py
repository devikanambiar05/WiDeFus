"""
Download single OPERAnet WiFi CSI recordings without fetching the whole 36.5 GB archive.

The archive wificsi1.zip (figshare collection 5551209, file 30689729) is read with HTTP range
requests (remotezip), so only the requested recordings are transferred. Python's zip reader
checks each file's CRC while extracting, so a cut-off download raises an error instead of
leaving a silently broken file.

We use figshare's official API download host. It redirects to a signed storage link that is
valid for only about 10 seconds, so every range request goes through the figshare address again
and gets a fresh link (requests keeps the Range header across the redirect). A 1-byte request
gives the archive size, so remotezip never sends the suffix-range or HEAD requests that signed
links refuse. A long download is one streamed request, so the short expiry does not cut it off.

Turn any VPN off first. Figshare answered 403 through a VPN.

Run from phase_model_study/:
    python -m tools.fetch_operanet --list            # show the recordings in the archive
    python -m tools.fetch_operanet 2 3 56            # download exp002, exp003, exp056 into data/
    python -m tools.fetch_operanet 10 --out data
"""

import argparse
import sys
import time
from pathlib import Path

import requests
from remotezip import RemoteFetcher, RemoteZip

URL = "https://ndownloader.figshare.com/files/30689729"   # figshare's official API download host


def archive_size():
    """1-byte range request through figshare's redirect. Returns the archive size in bytes."""
    r = requests.get(URL, headers={"Range": "bytes=0-0"}, stream=True, allow_redirects=True, timeout=60)
    cr = r.headers.get("Content-Range", "")
    r.close()
    if r.status_code != 206 or "/" not in cr:
        sys.exit(f"Range request refused: HTTP {r.status_code}, host {requests.utils.urlparse(r.url).netloc}, "
                 f"Content-Range '{cr}'.")
    return int(cr.split("/")[1])


def open_archive():
    size = archive_size()

    class SizedFetcher(RemoteFetcher):
        def get_file_size(self):
            return size

    # Every range request goes through URL again, so each one gets a fresh signed storage link.
    # timeout: a connection that stops sending for 60 s raises an error instead of hanging forever.
    return RemoteZip(URL, fetcher=SizedFetcher, support_suffix_range=False, timeout=60)


def copy_with_progress(src, dst, total):
    """Copy in 8 MB blocks and print progress and speed every ~100 MB."""
    done, t0, last = 0, time.time(), 0
    while True:
        block = src.read(8 * 1024 * 1024)
        if not block:
            break
        dst.write(block)
        done += len(block)
        if done - last >= 100 * 1024 * 1024:
            last = done
            rate = done / max(time.time() - t0, 1e-6)
            eta_min = (total - done) / max(rate, 1) / 60
            print(f"    {done / 1e9:.2f} / {total / 1e9:.2f} GB, {rate / 1e6:.2f} MB/s, about {eta_min:.0f} min left", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exps", nargs="*", type=int, help="experiment numbers, e.g. 2 3 56")
    ap.add_argument("--list", action="store_true", help="list recordings and sizes, then exit")
    ap.add_argument("--out", default="data")
    args = ap.parse_args()

    if args.list or not args.exps:
        with open_archive() as z:
            infos = sorted((i for i in z.infolist() if i.filename.endswith(".mat")),
                           key=lambda i: i.filename)
            for i in infos:
                print(f"{i.filename:50s} {i.file_size / 1e9:6.2f} GB")
            print(f"{len(infos)} recordings, {sum(i.file_size for i in infos) / 1e9:.1f} GB in total")
        return

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for n in args.exps:
        for attempt in range(1, 4):
            try:
                fetch_one(n, out)
                break
            except Exception as e:  # network drop, timeout, CRC error: start this recording again
                print(f"exp{n:03d}: attempt {attempt} failed ({type(e).__name__}: {e})", flush=True)
                time.sleep(10)
        else:
            print(f"exp{n:03d}: gave up after 3 attempts, moving on", flush=True)


def fetch_one(n, out):
    with open_archive() as z:
        tag = f"_exp{n:03d}.mat"
        match = [i for i in z.infolist() if i.filename.endswith(tag)]
        if not match:
            print(f"exp{n:03d}: not in the archive (use --list)")
            return
        info = match[0]
        dest = out / Path(info.filename).name
        if dest.exists() and dest.stat().st_size == info.file_size:
            print(f"{dest}: already complete, skipping")
            return
        part = dest.with_suffix(".mat.part")
        print(f"{info.filename}: {info.file_size / 1e9:.2f} GB -> {dest}", flush=True)
        with z.open(info) as src, open(part, "wb") as dst:
            copy_with_progress(src, dst, info.file_size)
        part.rename(dest)
        print(f"{dest}: done, CRC ok", flush=True)


if __name__ == "__main__":
    main()
