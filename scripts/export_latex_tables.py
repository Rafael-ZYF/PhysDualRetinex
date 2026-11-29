#!/usr/bin/env python3
"""
Read results/*.csv files and auto-generate LaTeX table files in overleaf/tables/.
Prevents manual transcription errors.
"""
import os, sys, csv, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def csv_to_latex_booktabs(csv_path, caption, label, highlight_best=True):
    """Convert a CSV to a booktabs LaTeX table string."""
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if not rows: return ''

    headers = list(rows[0].keys())

    # Determine which columns are numeric (for best-value highlighting)
    numeric_cols = set()
    for col in headers[1:]:
        try:
            [float(r[col]) for r in rows if r[col] != 'N/A']
            numeric_cols.add(col)
        except ValueError:
            pass

    # Find best values per column (higher PSNR/SSIM is better, lower LPIPS is better)
    lower_is_better = {'lpips', 'latency_ms'}
    best_vals = {}
    if highlight_best:
        for col in numeric_cols:
            vals = [(i, float(r[col])) for i, r in enumerate(rows) if r[col] != 'N/A']
            if not vals: continue
            if col.lower() in lower_is_better:
                best_idx = min(vals, key=lambda x: x[1])[0]
            else:
                best_idx = max(vals, key=lambda x: x[1])[0]
            best_vals[col] = (best_idx, vals[best_idx][1])

    n_cols = len(headers)
    col_spec = 'l' + 'c' * (n_cols - 1)

    lines = [
        r'\begin{table}[htbp]',
        r'\centering',
        r'\small',
        f'\\caption{{{caption}}}',
        f'\\label{{tab:{label}}}',
        f'\\begin{{tabular}}{{{col_spec}}}',
        r'\toprule',
    ]

    # Header row
    header_line = ' & '.join(f'\\textbf{{{h}}}' for h in headers) + r' \\'
    lines.append(header_line)
    lines.append(r'\midrule')

    # Data rows
    for i, row in enumerate(rows):
        cells = []
        for col in headers:
            val = row[col]
            if col in best_vals and best_vals[col][0] == i and highlight_best:
                cells.append(f'\\textbf{{{val}}}')
            else:
                cells.append(val)
        lines.append(' & '.join(cells) + r' \\')

    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    return '\n'.join(lines)


def write_placeholder_csv(csv_path, placeholder_rows):
    out_dir = os.path.dirname(csv_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(csv_path, 'w', newline='') as f:
        import csv as csv_mod
        w = csv_mod.writer(f)
        w.writerows(placeholder_rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results-dir', default='results')
    parser.add_argument('--output-dir',  default='overleaf/tables')
    parser.add_argument('--prefix',      default='')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Map CSV filenames to table configs
    table_configs = {
        'baselines_unified.csv': (
            'Comparison on LOL-v1 test set (PSNR / SSIM / LPIPS). Best results in \\textbf{bold}.',
            'main_comparison'
        ),
        'ablation_summary.csv': (
            'Ablation study on LOL-v1 (A0: baseline, A1: +noise, A2: +FFT, A3: full, A4: +semi).',
            'ablation'
        ),
    }

    baseline_placeholder = [
        ['Model', 'PSNR (dB)', 'SSIM', 'LPIPS', 'Params (M)', 'FLOPs (G)'],
        ['Zero-DCE', 'TBD', 'TBD', 'TBD', '0.08', '0.08'],
        ['SCI',      'TBD', 'TBD', 'TBD', '0.01', 'TBD'],
        ['Retinexformer', 'TBD', 'TBD', 'TBD', '1.61', '15.57'],
        ['PhysDual-Retinex (Ours)', 'TBD', 'TBD', 'TBD', 'TBD', 'TBD'],
    ]

    ablation_placeholder = [
        ['Config', 'Components', 'PSNR (dB)', 'SSIM'],
        ['A0', 'Spatial only',     'TBD', 'TBD'],
        ['A1', 'A0 + Noise Branch', 'TBD', 'TBD'],
        ['A2', 'A0 + FFT Branch',   'TBD', 'TBD'],
        ['A3', 'Full (Ours)',        'TBD', 'TBD'],
        ['A4', 'A3 + Semi-sup.',     'TBD', 'TBD'],
    ]
    placeholders = {'baselines_unified.csv': baseline_placeholder,
                    'ablation_summary.csv':  ablation_placeholder}

    generated = []
    for csv_name, (caption, label) in table_configs.items():
        csv_path = os.path.join(args.results_dir, csv_name)
        if not os.path.isfile(csv_path):
            print(f"  {csv_path} not found -- generating TBD placeholder")
            ph_csv = csv_path.replace('.csv', '_placeholder.csv')
            write_placeholder_csv(ph_csv, placeholders[csv_name])
            csv_path = ph_csv

        try:
            latex_str = csv_to_latex_booktabs(csv_path, caption, label)
            out_path = os.path.join(args.output_dir, csv_name.replace('.csv', '.tex'))
            with open(out_path, 'w') as f:
                f.write(latex_str)
            generated.append(out_path)
            print(f"  Generated: {out_path}")
        except Exception as e:
            print(f"  Error processing {csv_name}: {e}")

    print(f"\nGenerated {len(generated)} table file(s)")


if __name__ == '__main__':
    main()
