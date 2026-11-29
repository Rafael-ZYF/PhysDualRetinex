#!/usr/bin/env python3
"""Dataset preparation: verify directory structure, generate manifests, check for data leaks."""

import os, sys, json, argparse
from pathlib import Path

DATASET_LAYOUTS = {
    'lol_v1': {
        'train': [('our485/low', 'our485/high')],
        'test':  [('eval15/low', 'eval15/high')],
    },
    'lol_v2_real': {
        'train': [('Train/Low', 'Train/Normal')],
        'test':  [('Test/Low',  'Test/Normal')],
    },
    'lol_v2_syn': {
        'train': [('train/low', 'train/high')],
        'test':  [('test/low',  'test/high')],
    },
}

IMG_EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}

def list_images(directory):
    if not os.path.isdir(directory):
        return []
    return sorted([f for f in os.listdir(directory)
                   if os.path.splitext(f)[1].lower() in IMG_EXTS])

def check_dataset(root, name):
    layout = DATASET_LAYOUTS.get(name)
    if layout is None:
        print(f"  Warning: Unknown dataset: {name}")
        return {}

    result = {}
    all_train_names, all_test_names = set(), set()

    for split, pairs in layout.items():
        for low_rel, high_rel in pairs:
            low_dir  = os.path.join(root, low_rel)
            high_dir = os.path.join(root, high_rel)
            low_files  = list_images(low_dir)
            high_files = list_images(high_dir)

            status = 'OK' if low_files and high_files else 'MISSING'
            print(f"    [{status}] [{split}] {low_rel}: {len(low_files)} images | "
                  f"{high_rel}: {len(high_files)} images")

            if low_files != high_files and low_files and high_files:
                print(f"      Warning: File name mismatch between low ({len(low_files)}) "
                      f"and high ({len(high_files)})")

            names = set(low_files) | set(high_files)
            if split == 'train': all_train_names.update(names)
            else:                all_test_names.update(names)

            result[f'{split}_{low_rel.replace("/","_")}'] = {
                'low_dir': low_dir, 'high_dir': high_dir,
                'count': len(low_files)
            }

    # Data leak check
    overlap = all_train_names & all_test_names
    if overlap:
        print(f"    DATA LEAK DETECTED: {len(overlap)} files in both train and test!")
        print(f"      Examples: {list(overlap)[:5]}")
    else:
        print(f"    No data leakage between train and test")

    return result

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', default='data', help='Root directory for all datasets')
    parser.add_argument('--datasets', nargs='+', default=['lol_v1', 'lol_v2_real', 'lol_v2_syn'])
    parser.add_argument('--output', default='data/manifest.json')
    args = parser.parse_args()

    manifest = {}

    for dataset in args.datasets:
        root = os.path.join(args.data_root, {
            'lol_v1': 'LOL-v1', 'lol_v2_real': 'LOL-v2-real', 'lol_v2_syn': 'LOL-v2-syn'
        }.get(dataset, dataset))

        print(f"\n{'='*50}")
        print(f"Dataset: {dataset}  ->  {root}")

        if not os.path.isdir(root):
            print(f"  Directory not found: {root}")
            print(f"  Download instructions:")
            print(f"     LOL-v1:  https://daooshee.github.io/BMVC2018website/")
            print(f"     LOL-v2:  https://github.com/flyywh/CVPR-2020-Semi-Low-Light")
            manifest[dataset] = {'status': 'missing', 'root': root}
            continue

        result = check_dataset(root, dataset)
        manifest[dataset] = {'status': 'found', 'root': root, 'splits': result}

    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(manifest, f, indent=2)
    print(f"\nManifest saved to {args.output}")

if __name__ == '__main__':
    main()
