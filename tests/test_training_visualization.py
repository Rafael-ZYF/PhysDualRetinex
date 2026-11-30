"""Checks for training history recording and automatic visualization."""
import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from visualize_training import plot_curves, read_history, read_log


class TrainingVisualizationTests(unittest.TestCase):
    def test_recover_historical_log_epochs(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / 'train.log'
            log.write_text(
                '[Ep 0001/400]  total=0.8331  rec=0.3866  lr=1.02e-05  t=20.4s\n'
                '  Val  PSNR=10.10  SSIM=0.1033\n'
                '[Ep 0051/400]  total=0.2140  lr=1.97e-04  t=15.0s\n'
                '  Val  PSNR=19.94  SSIM=0.7710\n', encoding='utf-8')
            rows = read_log(log, eval_every=10)
            self.assertEqual(rows[0]['epoch'], 1)
            self.assertEqual(rows[1]['epoch'], 10)
            self.assertEqual(rows[2]['epoch'], 51)
            self.assertEqual(rows[3]['epoch'], 60)
            self.assertAlmostEqual(rows[3]['val_psnr'], 19.94)
            chart = Path(directory) / 'curves.png'
            plot_curves(rows, chart, sparse=True)
            self.assertGreater(chart.stat().st_size, 1000)

    def test_train_smoke_generates_history_and_comparisons(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg = yaml.safe_load((ROOT / 'configs/base_lol_v1.yaml').read_text())
            cfg['experiment']['output_dir'] = str(Path(directory) / 'checkpoints')
            cfg['eval']['output_dir'] = str(Path(directory) / 'results')
            config_path = Path(directory) / 'config.yaml'
            config_path.write_text(yaml.safe_dump(cfg))
            completed = subprocess.run(
                [sys.executable, 'train.py', '--config', str(config_path), '--smoke-test'],
                cwd=ROOT, capture_output=True, text=True, timeout=120)
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            history = Path(directory) / 'checkpoints/_smoke/history.csv'
            rows = read_history(history)
            self.assertEqual([row['epoch'] for row in rows], [1])
            self.assertIn('total', rows[0])
            self.assertIn('val_psnr', rows[0])
            results = Path(directory) / 'results/_smoke'
            self.assertGreater((results / 'training_curves.png').stat().st_size, 1000)
            self.assertEqual(len(list((results / 'images').glob('*_compare.png'))), 4)
            with (results / 'summary.csv').open(newline='') as stream:
                self.assertEqual(next(csv.DictReader(stream))['n_images'], '4')


if __name__ == '__main__':
    unittest.main()
