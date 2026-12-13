"""
Download single OPERAnet WiFi CSI recordings without fetching the whole 36.5 GB archive.

The archive wificsi1.zip (figshare collection 5551209, file 30689729) is read with HTTP range
requests (remotezip), so only the requested recordings are transferred. Python's zip reader
checks each file's CRC while extracting, so a cut-off download raises an error instead of
leaving a silently broken file.

Turn any VPN off first. Figshare answered 403 through a VPN.

Run from phase_model_study/:
    python -m tools.fetch_operanet --list            # show the recordings in the archive
    python -m tools.fetch_operanet 2 3 56            # download exp002, exp003, exp056 into data/
    python -m tools.fetch_operanet 10 --out data
"""

import argparse
import shutil
from pathlib import Path

from remotezip import RemoteZip

URL = "https://figshare.com/ndownloader/files/30689729"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exps", nargs="*", type=int, help="experiment numbers, e.g. 2 3 56")
    ap.add_argument("--list", action="store_true", help="list recordings and sizes, then exit")
    ap.add_argument("--out", default="data")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    with RemoteZip(URL) as z:
        infos = [i for i in z.infolist() if i.filename.endswith(".mat")]
        if args.list or not args.exps:
            for i in sorted(infos, key=lambda i: i.filename):
                print(f"{i.filename:50s} {i.file_size / 1e9:6.2f} GB")
            return

        for n in args.exps:
            tag = f"_exp{n:03d}.mat"
            match = [i for i in infos if i.filename.endswith(tag)]
            if not match:
                print(f"exp{n:03d}: not in the archive (use --list)")
                continue
            info = match[0]
            dest = out / Path(info.filename).name
            if dest.exists() and dest.stat().st_size == info.file_size:
                print(f"{dest}: already complete, skipping")
                continue
            part = dest.with_suffix(".mat.part")
            print(f"{info.filename}: {info.file_size / 1e9:.2f} GB -> {dest}")
            with z.open(info) as src, open(part, "wb") as dst:
                shutil.copyfileobj(src, dst, length=16 * 1024 * 1024)
            part.rename(dest)
            print(f"{dest}: done, CRC ok")


if __name__ == "__main__":
    main()
