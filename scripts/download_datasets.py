#!/usr/bin/env python3
"""Download LOL datasets (v1 / v2-real) from Google Drive and arrange them
into the directory layout expected by this repo.

Usage
-----
    python scripts/download_datasets.py                        # LOL-v1 + LOL-v2-real
    python scripts/download_datasets.py --datasets lol_v1      # LOL-v1 only
    python scripts/download_datasets.py --datasets lol_v2_real

Resulting layout (verified afterwards by scripts/prepare_datasets.py):
    data/LOL-v1/our485/{low,high}     (485 train pairs)
    data/LOL-v1/eval15/{low,high}     (15 test pairs)
    data/LOL-v2-real/Train/{Low,Normal}   (689 train pairs)
    data/LOL-v2-real/Test/{Low,Normal}    (100 test pairs)

Notes
-----
* Prefers `gdown` (pip install gdown) which handles Google Drive quota /
  confirm-token pages; falls back to a plain urllib download.
* Idempotent: datasets whose target layout already verifies are skipped.
* Direct Drive file IDs are stable links from the official LOL page
  (https://daooshee.github.io/BMVC2018website/) and the Retinexformer repo
  (https://github.com/caiyuanhao1998/Retinexformer) mirror for LOL-v2.
"""

import argparse
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

# ---------------------------------------------------------------- sources

DATASETS = {
    "lol_v1": {
        "drive_id": "157bjO1_cFuSd0HWDUuAmcHRJDVyWpOxB",   # official LOL-v1
        "fallback_id": "1L-kqSQyrmMueBh_ziWoPFhfsAh50h20H",  # Retinexformer mirror
        "dest": "data/LOL-v1",
        "markers": [("our485/low", "our485/high"),
                    ("eval15/low", "eval15/high")],
        "expected_counts": {"our485": 485, "eval15": 15},
    },
    "lol_v2_real": {
        "drive_id": "1Ou9EljYZW8o5dbDCf9R34FS8Pd8kEp2U",   # Retinexformer mirror (v2 real+syn)
        "fallback_id": None,
        "dest": "data/LOL-v2-real",
        "markers": [("Train/Low", "Train/Normal"),
                    ("Test/Low", "Test/Normal")],
        "expected_counts": {"Train": 689, "Test": 100},
    },
}

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


# ---------------------------------------------------------------- helpers

def count_images(directory: Path) -> int:
    if not directory.is_dir():
        return 0
    return sum(1 for f in directory.iterdir() if f.suffix.lower() in IMG_EXTS)


def layout_ok(dest: Path, markers) -> bool:
    """True if every marker sub-directory pair exists and is non-empty."""
    for low_rel, high_rel in markers:
        low, high = dest / low_rel, dest / high_rel
        if count_images(low) == 0 or count_images(high) == 0:
            return False
    return True


def download(drive_id: str, out_zip: Path) -> None:
    """Download a public Google Drive file. Prefers gdown, falls back to urllib."""
    try:
        import gdown  # type: ignore
        print(f"  downloading via gdown (id={drive_id[:12]}...) ...")
        gdown.download(id=drive_id, output=str(out_zip), quiet=False)
    except ImportError:
        url = (f"https://drive.usercontent.google.com/download"
               f"?id={drive_id}&export=download&confirm=t")
        print(f"  downloading via urllib (gdown not installed) ...")
        urllib.request.urlretrieve(url, str(out_zip))

    if not out_zip.is_file() or out_zip.stat().st_size < 1_000_000:
        raise RuntimeError(
            f"Download failed or file too small: {out_zip} "
            f"({out_zip.stat().st_size if out_zip.exists() else 0} bytes). "
            f"Try `pip install gdown` and re-run, or download manually "
            f"from https://drive.google.com/file/d/{drive_id}/view")


def place_split(src_root: Path, dest: Path, split_name: str,
                low_names, high_names) -> None:
    """Locate <split>/<low> and <split>/<high> (case-insensitive) under
    src_root and move them into dest/<Split>/<Low|Normal>."""
    split_dir = _find_case_insensitive(src_root, [split_name])
    if split_dir is None:
        raise RuntimeError(f"cannot find '{split_name}' directory inside archive")
    low_dir = _find_case_insensitive(split_dir, low_names)
    high_dir = _find_case_insensitive(split_dir, high_names)
    if low_dir is None or high_dir is None:
        raise RuntimeError(
            f"cannot find pair {low_names}/{high_names} inside {split_dir}")
    (dest / split_dir.name).mkdir(parents=True, exist_ok=True)
    shutil.move(str(low_dir), str(dest / split_dir.name / "Low"))
    shutil.move(str(high_dir), str(dest / split_dir.name / "Normal"))
    print(f"    {split_dir.name}/Low  <- {low_dir}  ({count_images(dest / split_dir.name / 'Low')} imgs)")
    print(f"    {split_dir.name}/Normal <- {high_dir}  ({count_images(dest / split_dir.name / 'Normal')} imgs)")


def _find_case_insensitive(root: Path, names):
    """Find a directory whose name matches any of `names` (case-insensitive),
    searching root itself and all sub-directories recursively (archives
    often nest the payload one or two levels deep)."""
    names_lower = [n.lower() for n in names]
    if root.is_dir() and root.name.lower() in names_lower:
        return root
    for candidate in root.rglob("*") if root.is_dir() else []:
        if candidate.is_dir() and candidate.name.lower() in names_lower:
            return candidate
    return None


# ---------------------------------------------------------------- per-dataset

def fetch_dataset(name: str, cfg: dict, keep_archive: bool) -> None:
    dest = Path(cfg["dest"])
    if layout_ok(dest, cfg["markers"]):
        print(f"[{name}] already present at {dest} -- skipping")
        return

    print(f"[{name}] target layout: {dest}")
    ids = [cfg["drive_id"]] + ([cfg["fallback_id"]] if cfg.get("fallback_id") else [])
    tmp = Path(tempfile.mkdtemp(prefix="physdual_dl_"))
    out_zip = tmp / f"{name}.zip"
    try:
        last_err = None
        for drive_id in ids:
            try:
                download(drive_id, out_zip)
                break
            except Exception as e:
                print(f"  [WARN] mirror {drive_id[:12]}... failed: {e}")
                last_err = e
                out_zip.unlink(missing_ok=True)
        else:
            raise last_err or RuntimeError("all downloads failed")

        extract_dir = tmp / "extracted"
        extract_dir.mkdir()
        print("  extracting ...")
        with zipfile.ZipFile(out_zip) as zf:
            zf.extractall(extract_dir)

        dest.mkdir(parents=True, exist_ok=True)
        if name == "lol_v1":
            # Support both official (our485/eval15 + low/high) and
            # Retinexformer mirror (Train/Test + input/target) layouts.
            split_aliases = {
                "our485": ["our485", "train"],
                "eval15": ["eval15", "test", "val"],
            }
            for split, aliases in split_aliases.items():
                split_dir = _find_case_insensitive(extract_dir, aliases)
                if split_dir is None:
                    found = [str(p.relative_to(extract_dir)) for p in extract_dir.rglob("*") if p.is_dir()][:20]
                    raise RuntimeError(f"cannot find '{split}' (aliases {aliases}) inside archive; dirs={found}")
                (dest / split).mkdir(parents=True, exist_ok=True)
                low = _find_case_insensitive(split_dir, ["low", "input"])
                high = _find_case_insensitive(split_dir, ["high", "target", "normal", "gt"])
                if low is None or high is None:
                    found = [str(p.relative_to(split_dir)) for p in split_dir.rglob("*") if p.is_dir()][:20]
                    raise RuntimeError(f"cannot find low/high inside {split_dir}; subdirs={found}")
                shutil.move(str(low), str(dest / split / "low"))
                shutil.move(str(high), str(dest / split / "high"))
                print(f"    {split}/low  ({count_images(dest / split / 'low')} imgs), "
                      f"{split}/high ({count_images(dest / split / 'high')} imgs)")
        else:  # lol_v2_real
            place_split(extract_dir, dest, "Train", ["Low"], ["Normal", "High"])
            place_split(extract_dir, dest, "Test", ["Low"], ["Normal", "High"])

        if not layout_ok(dest, cfg["markers"]):
            raise RuntimeError(f"layout verification failed for {name} at {dest}")
        for split, expected in cfg["expected_counts"].items():
            n = count_images(dest / split / ("low" if name == "lol_v1" else "Low"))
            if n != expected:
                print(f"  WARNING: {split}: found {n} images, expected {expected}")
        print(f"  OK -> {dest}")
    finally:
        if keep_archive and out_zip.is_file():
            archive_dest = Path("data") / out_zip.name
            shutil.move(str(out_zip), str(archive_dest))
            print(f"  archive kept at {archive_dest}")
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------- main

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--datasets", nargs="+", default=["lol_v1", "lol_v2_real"],
                        choices=list(DATASETS.keys()))
    parser.add_argument("--keep-archive", action="store_true",
                        help="keep the downloaded .zip in data/ after extraction")
    args = parser.parse_args()

    rc = 0
    for name in args.datasets:
        try:
            fetch_dataset(name, DATASETS[name], args.keep_archive)
        except Exception as e:  # noqa: BLE001
            print(f"[{name}] FAILED: {e}")
            rc = 1

    if rc == 0:
        print("\nNext step -- verify layout & leakage check:")
        print("  python scripts/prepare_datasets.py --data-root data")
    return rc


if __name__ == "__main__":
    sys.exit(main())
