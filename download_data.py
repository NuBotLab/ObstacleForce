"""Download the ObstacleForce dataset from release v1.0 of this repository.

  python download_data.py <folder> [--only human obstacles robots benchmark] [--keep-zip] [--verify]

Downloads the archives and the top-level files of the release into <folder>, checks each against
data/ASSETS_SHA256.txt, and unzips the archives in place, which gives the dataset layout of data/README.md.
Interrupted downloads resume. --only restricts the archives (the top-level files are always fetched),
--keep-zip keeps the archives after unzipping, --verify checks every unpacked file against SHA256SUMS.txt.
Needs only the Python standard library.
"""
import argparse
import hashlib
import os
import sys
import urllib.request
import zipfile

URL = "https://github.com/cattt36/ObstacleForce/releases/download/v1.0/"
HERE = os.path.dirname(os.path.abspath(__file__))
ARCHIVES = ("human", "obstacles", "robots", "benchmark")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(name, dest, size_hint=""):
    part = dest + ".part"
    have = os.path.getsize(part) if os.path.exists(part) else 0
    req = urllib.request.Request(URL + name, headers={"Range": f"bytes={have}-"} if have else {})
    with urllib.request.urlopen(req) as r, open(part, "ab" if have and r.status == 206 else "wb") as f:
        total = have + int(r.headers.get("Content-Length", 0))
        done = have if r.status == 206 else 0
        while True:
            chunk = r.read(1 << 22)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total > 1 << 24:
                print(f"\r  {name}: {done / 2**20:,.0f} / {total / 2**20:,.0f} MB", end="", flush=True)
    if total > 1 << 24:
        print()
    os.replace(part, dest)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--only", nargs="+", choices=ARCHIVES, default=list(ARCHIVES))
    ap.add_argument("--keep-zip", action="store_true")
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.folder, exist_ok=True)

    want = {}
    with open(os.path.join(HERE, "data", "ASSETS_SHA256.txt")) as f:
        for line in f:
            digest, name = line.split()
            want[name] = digest
    names = [n for n in want if not n.endswith(".zip") or n[:-4] in a.only]

    for name in names:
        dest = os.path.join(a.folder, name)
        done_mark = os.path.join(a.folder, "." + name + ".unzipped")
        if os.path.exists(done_mark):
            print(f"{name}: already unpacked")
            continue
        if not (os.path.exists(dest) and sha256(dest) == want[name]):
            print(f"{name}: downloading")
            fetch(name, dest)
            if sha256(dest) != want[name]:
                os.remove(dest)
                sys.exit(f"{name}: checksum mismatch, removed; run again to retry")
        print(f"{name}: OK")
        if name.endswith(".zip"):
            print(f"{name}: unzipping")
            with zipfile.ZipFile(dest) as z:
                z.extractall(a.folder)
            open(done_mark, "w").close()
            if not a.keep_zip:
                os.remove(dest)

    if a.verify:
        sys.path.insert(0, HERE)
        import obstacleforce as of
        bad = [b for b in of.Dataset(a.folder).verify()
               if b.split("/")[0] in a.only or "/" not in b]
        print("all files OK" if not bad else f"{len(bad)} files missing or different:\n" + "\n".join(bad[:50]))
        sys.exit(1 if bad else 0)
    print(f"done: dataset in {os.path.abspath(a.folder)}")


if __name__ == "__main__":
    main()
