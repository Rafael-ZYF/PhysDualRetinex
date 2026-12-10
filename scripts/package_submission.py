#!/usr/bin/env python3
"""
Build code-only submission zip: 50064941-Yafei-ZHANG-HW3.zip
Includes: code, configs, release weight (checkpoints/best.pth <10MB), demo_images, README.
Excludes: large data, overleaf/ (2-page report PDF is submitted separately), __pycache__, .git, logs, results.
Runs a quick re-extraction test at the end.
"""
import os, sys, shutil, zipfile, argparse, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SUBMISSION_NAME = '50064941-Yafei-ZHANG-HW3'
MAX_WEIGHT_SIZE_MB = 10

EXCLUDE_DIRS = {
    'data', '__pycache__', '.git', 'node_modules', '.mypy_cache',
    'wandb', '.venv', 'venv', 'env',
    'runs', 'results', 'logs', 'docs', 'outputs', 'formulas_pdf', 'overleaf',
}
EXCLUDE_EXT = {'.pyc', '.pyo', '.tmp', '.zip', '.svg', '.pdf'}


def should_include(path, root):
    rel = os.path.relpath(path, root)
    parts = rel.replace('\\', '/').split('/')

    for part in parts:
        if part in EXCLUDE_DIRS: return False

    _, ext = os.path.splitext(path)
    if ext.lower() in EXCLUDE_EXT: return False

    # Skip hidden dotfiles (e.g. .gitignore, .gitattributes)
    if any(part.startswith('.') for part in parts):
        return False

    # Keep only the final release weight checkpoints/best.pth (skip ablation subfolders)
    if len(parts) >= 2 and parts[0] == 'checkpoints' and parts[1].startswith('ablation_'):
        return False

    # For .pth weight files: only include if size < MAX
    if ext.lower() == '.pth':
        size_mb = os.path.getsize(path) / 1e6
        if size_mb > MAX_WEIGHT_SIZE_MB:
            print(f"  Skipping large weight: {rel} ({size_mb:.1f} MB > {MAX_WEIGHT_SIZE_MB} MB)")
            return False

    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',   default='.', help='Project root directory')
    parser.add_argument('--output', default='../50064941-Yafei-ZHANG-HW3.zip')
    parser.add_argument('--report', default='overleaf/report.pdf', help='Optional report PDF')
    args = parser.parse_args()

    root   = os.path.abspath(args.root)
    output = os.path.abspath(args.output)

    print(f"Building submission: {output}")
    print(f"Source root: {root}")

    # Collect files
    included = []
    skipped = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in EXCLUDE_DIRS]
        for fname in filenames:
            fpath = os.path.join(dirpath, fname)
            if should_include(fpath, root):
                included.append(fpath)
            else:
                skipped += 1

    print(f"Including {len(included)} files (skipped {skipped} oversized/excluded)")

    # Write zip
    with zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fpath in included:
            arcname = os.path.join(SUBMISSION_NAME, os.path.relpath(fpath, root))
            zf.write(fpath, arcname)

    zip_size_mb = os.path.getsize(output) / 1e6
    print(f"Zip created: {output}  ({zip_size_mb:.1f} MB)")

    # Verify extraction
    with tempfile.TemporaryDirectory() as tmpdir:
        with zipfile.ZipFile(output, 'r') as zf:
            zf.extractall(tmpdir)
        extracted_root = os.path.join(tmpdir, SUBMISSION_NAME)
        key_files = [
            'train.py', 'eval.py', 'infer.py', 'README.md',
            'requirements.txt', 'checkpoints/best.pth',
        ]
        for kf in key_files:
            path = os.path.join(extracted_root, kf)
            status = 'OK' if os.path.isfile(path) else 'MISSING'
            print(f"  [{status}] {kf}")

    print(f"\nSubmission package verified: {output}")


if __name__ == '__main__':
    main()
