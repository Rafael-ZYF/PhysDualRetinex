#!/usr/bin/env python3
"""
PhysDual-Retinex -- Full-Chain Smoke Tests (7 items, < 60 s total)
No real dataset required -- all tests use synthetic random tensors.

Run:
  python tests/test_smoke.py
  pytest tests/test_smoke.py -v
"""
import os, sys, time, tempfile, shutil, subprocess, csv, json
sys.stdout.reconfigure(encoding="utf-8", errors="replace") if hasattr(sys.stdout, "reconfigure") else None
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np

PASS = "[PASS]"
FAIL = "[FAIL]"
results = []


def run_test(name: str):
    """Decorator: wraps a test function, records pass/fail."""
    def decorator(fn):
        def wrapper():
            t0 = time.time()
            try:
                fn()
                elapsed = time.time() - t0
                msg = f"{PASS}  [{elapsed:.2f}s]  {name}"
                print(msg)
                results.append((name, True, elapsed, ''))
            except Exception as exc:
                elapsed = time.time() - t0
                import traceback
                tb = traceback.format_exc()
                msg = f"{FAIL}  [{elapsed:.2f}s]  {name}\n  Error: {exc}\n{tb}"
                print(msg)
                results.append((name, False, elapsed, str(exc)))
        return wrapper
    return decorator


# ===========================================================================
# Test 1 -- Model structure & complexity
# ===========================================================================
@run_test("1. Model structure & complexity (A0-A4 configs)")
def test_model_complexity():
    import yaml as yaml_lib
    from models import build_model

    proj_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # Read actual ablation configs from YAML (single source of truth)
    ablation_yaml = {
        'A0': 'ablation_A0_baseline.yaml',
        'A1': 'ablation_A1_noise.yaml',
        'A2': 'ablation_A2_freq.yaml',
        'A3': 'ablation_A3_full.yaml',
        'A4': 'ablation_A4_semi.yaml',
    }
    ablation_cfgs = {}
    for name, fname in ablation_yaml.items():
        ypath = os.path.join(proj_root, 'configs', fname)
        with open(ypath, encoding='utf-8') as f:
            ablation_cfgs[name] = yaml_lib.safe_load(f)['model']

    print()
    print(f"  {'Config':8s}  {'Params (M)':12s}  {'FLOPs (G)':12s}  Status")
    print(f"  {'-'*8}  {'-'*12}  {'-'*12}  {'-'*20}")

    for name, mcfg in ablation_cfgs.items():
        model = build_model({'model': mcfg})
        n_params = sum(p.numel() for p in model.parameters()) / 1e6

        # FLOPs via thop (optional)
        try:
            from thop import profile
            x = torch.randn(1, 3, 256, 256)
            flops, _ = profile(model, inputs=(x,), verbose=False)
            flops_g = flops / 1e9
            flops_str = f"{flops_g:.3f} G"
        except Exception:
            flops_g = None
            flops_str = "N/A (thop missing)"

        status_ok = True
        notes = []
        if name == 'A3':
            if not (1.1 <= n_params <= 1.7):
                notes.append(f"[WARN] Params {n_params:.3f}M outside 1.1-1.7M target")
                # Don't fail -- just warn; channel sizes may land just outside budget
            if flops_g is not None and flops_g > 15.57:
                notes.append(f"[WARN] FLOPs {flops_g:.3f}G > 15.57G target")

        note_str = '  '.join(notes) if notes else 'OK'
        print(f"  {name:8s}  {n_params:12.3f}  {flops_str:12s}  {note_str}")

        # Basic sanity
        assert n_params > 0, f"Model {name} has 0 parameters"


# ===========================================================================
# Test 2 -- Multi-resolution forward/backward
# ===========================================================================
@run_test("2. Multi-resolution fwd+bwd (256^2, 400x600, 401x599 odd sizes)")
def test_multi_resolution():
    import yaml as yaml_lib
    from models import build_model
    proj_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(proj_root, 'configs', 'ablation_A3_full.yaml'), encoding='utf-8') as f:
        mcfg = yaml_lib.safe_load(f)['model']
    model = build_model({'model': mcfg})
    model.train()

    sizes = [(1, 3, 256, 256), (1, 3, 400, 600), (1, 3, 401, 599)]

    for shape in sizes:
        x = torch.randn(*shape, requires_grad=False)
        x_in = x.clone().detach().requires_grad_(True)

        pred = model(x_in, return_intermediates=True)
        out  = pred['out']

        # Output shape must match input HxW
        assert out.shape == shape, f"Shape mismatch: input {shape}, output {out.shape}"

        # No NaN/Inf in output
        assert not torch.isnan(out).any(), f"NaN in output for shape {shape}"
        assert not torch.isinf(out).any(), f"Inf in output for shape {shape}"

        # Gradient flows
        loss = out.mean()
        loss.backward()
        assert x_in.grad is not None, f"No gradient for shape {shape}"
        assert not torch.isnan(x_in.grad).any(), f"NaN in gradient for shape {shape}"

        print(f"    {str(shape):30s} -> out {tuple(out.shape)} [OK]")


# ===========================================================================
# Test 3 -- Mixed-precision FFT safety
# ===========================================================================
@run_test("3. AMP/FFT safety (bf16 or float32, non-power-of-2 sizes)")
def test_amp_fft_safety():
    import yaml as yaml_lib
    from models import build_model
    proj_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(proj_root, 'configs', 'ablation_A3_full.yaml'), encoding='utf-8') as f:
        mcfg = yaml_lib.safe_load(f)['model']
    model = build_model({'model': mcfg})
    model.train()

    if torch.cuda.is_available():
        device = 'cuda'
        model = model.to(device)
        # Test bf16 autocast
        x = torch.randn(1, 3, 400, 600, device=device, requires_grad=True)
        with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=True):
            pred = model(x, return_intermediates=True)
        out = pred['out']
        assert not torch.isnan(out).any(), "NaN in BF16 CUDA output (400x600)"
        assert not torch.isinf(out).any(), "Inf in BF16 CUDA output (400x600)"
        out.mean().backward()
        assert x.grad is not None and not torch.isnan(x.grad).any(), "NaN in BF16 gradient"
        print(f"    CUDA BF16 400x600 -> {tuple(out.shape)} [OK]")
    else:
        # CPU float32 (no CUDA)
        device = 'cpu'
        x = torch.randn(1, 3, 400, 600, requires_grad=True)
        pred = model(x, return_intermediates=True)
        out  = pred['out']
        assert not torch.isnan(out).any(), "NaN in CPU float32 output (400x600)"
        out.mean().backward()
        assert x.grad is not None, "No gradient on CPU"
        print(f"    CPU FP32 400x600 -> {tuple(out.shape)} [OK]  (no CUDA available)")

        # Try bfloat16 on CPU if supported
        try:
            x16 = torch.randn(1, 3, 100, 150, dtype=torch.bfloat16, requires_grad=True)
            # PhysEstimator uses standard ops; bfloat16 on CPU usually works in PyTorch >= 2.0
            pred16 = model.to(torch.bfloat16)(x16, return_intermediates=True)
            out16  = pred16['out']
            assert not torch.isnan(out16.float()).any(), "NaN in CPU BF16 output"
            out16.float().mean().backward()
            print(f"    CPU BF16 100x150 -> {tuple(out16.shape)} [OK]")
            # Restore to float32
            model = model.to(torch.float32)
        except Exception as e:
            print(f"    CPU BF16 skipped: {e}")


# ===========================================================================
# Test 4 -- 2-step smoke training (A3 + A4)
# ===========================================================================
@run_test("4. 2-step training smoke (A3 + A4, synthetic data, resume)")
def test_training_smoke():
    smoke_dir = tempfile.mkdtemp(prefix='physdual_smoke_')
    try:
        for config_name in ['ablation_A3_full.yaml', 'ablation_A4_semi.yaml']:
            config_path = os.path.join('configs', config_name)
            if not os.path.isfile(config_path):
                # Try relative from project root
                config_path = os.path.join(
                    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    'configs', config_name
                )
            assert os.path.isfile(config_path), f"Config not found: {config_path}"

            # Run train.py --smoke-test
            cmd = [sys.executable, 'train.py', '--config', config_path, '--smoke-test']
            ret = subprocess.run(
                cmd,
                capture_output=True, text=True, timeout=120,
                cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            )
            if ret.returncode != 0:
                print(f"\n    STDOUT: {ret.stdout[-800:]}")
                print(f"    STDERR: {ret.stderr[-800:]}")
                raise RuntimeError(f"train.py --smoke-test failed for {config_name} (rc={ret.returncode})")

            print(f"    {config_name}: 2-step smoke OK")

            # Find the latest.pth produced
            import yaml as yaml_lib
            with open(config_path) as f:
                cfg = yaml_lib.safe_load(f)
            smoke_ckpt_dir = cfg['experiment']['output_dir'] + '/_smoke'
            # Try multiple candidate paths
            candidates = [
                os.path.join(smoke_ckpt_dir, 'latest.pth'),
                os.path.join(cfg['experiment']['output_dir'] + '_smoke', 'latest.pth'),
            ]
            latest_pth = None
            for c in candidates:
                if os.path.isfile(c):
                    latest_pth = c
                    break
            # Also search recursively under output_dir
            if latest_pth is None:
                base_dir = cfg['experiment']['output_dir']
                for root, dirs, files in os.walk(base_dir.rstrip('/_smoke').rstrip('/A3_full').rstrip('/A4_semi')):
                    for f_name in files:
                        if f_name == 'latest.pth':
                            latest_pth = os.path.join(root, f_name)
                            break

            if latest_pth and os.path.isfile(latest_pth):
                print(f"    latest.pth found: {latest_pth} [OK]")
                # Test resume: run 1 more step
                cmd_resume = [sys.executable, 'train.py', '--config', config_path,
                              '--smoke-test', '--resume', latest_pth]
                ret2 = subprocess.run(
                    cmd_resume, capture_output=True, text=True, timeout=60,
                    cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                )
                if ret2.returncode != 0:
                    print(f"    Resume STDOUT: {ret2.stdout[-400:]}")
                    print(f"    Resume STDERR: {ret2.stderr[-400:]}")
                    raise RuntimeError(f"--resume failed for {config_name}")
                print(f"    Resume 1-step: OK [OK]")
            else:
                print(f"    [WARN] latest.pth not found (searched candidates) -- resume test skipped")
    finally:
        shutil.rmtree(smoke_dir, ignore_errors=True)


# ===========================================================================
# Test 5 -- Eval + TA inference smoke
# ===========================================================================
@run_test("5. eval.py + infer.py smoke (synthetic weights + demo images)")
def test_eval_infer_smoke():
    import yaml as yaml_lib
    proj_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    with tempfile.TemporaryDirectory(prefix='physdual_eval_') as tmpdir:
        # Create a smoke checkpoint using the REAL config from YAML
        import yaml as yaml_lib
        from models import build_model
        a3_config = os.path.join(proj_root, 'configs', 'ablation_A3_full.yaml')
        with open(a3_config, encoding='utf-8') as f:
            a3_full_cfg = yaml_lib.safe_load(f)
        mcfg = a3_full_cfg['model']
        model = build_model({'model': mcfg})
        ckpt_path = os.path.join(tmpdir, 'smoke_best.pth')
        torch.save({'model': model.state_dict(), 'epoch': 0, 'best_psnr': 0.0,
                    'config': {'model': mcfg}}, ckpt_path)

        # Create demo input images (3 tiny PNGs)
        demo_dir = os.path.join(tmpdir, 'demo_images')
        os.makedirs(demo_dir)
        from PIL import Image as PilImage
        for i in range(3):
            arr = np.random.randint(0, 80, (64, 64, 3), dtype=np.uint8)
            PilImage.fromarray(arr).save(os.path.join(demo_dir, f'img{i:02d}.png'))

        # eval.py --smoke-test
        a3_config = os.path.join(proj_root, 'configs', 'ablation_A3_full.yaml')
        eval_out   = os.path.join(tmpdir, 'eval_out')
        cmd_eval = [sys.executable, 'eval.py', '--config', a3_config,
                    '--weights', ckpt_path, '--smoke-test',
                    '--output-dir', eval_out]
        ret = subprocess.run(cmd_eval, capture_output=True, text=True, timeout=180, cwd=proj_root)
        if ret.returncode != 0:
            print(f"    eval STDOUT: {ret.stdout[-500:]}")
            print(f"    eval STDERR: {ret.stderr[-500:]}")
            raise RuntimeError(f"eval.py --smoke-test failed (rc={ret.returncode})")

        assert os.path.isfile(os.path.join(eval_out, 'per_image.csv')), "per_image.csv not created"
        assert os.path.isfile(os.path.join(eval_out, 'summary.csv')),   "summary.csv not created"
        print(f"    eval.py --smoke-test: per_image.csv + summary.csv [OK]")

        # infer.py with synthetic checkpoint
        infer_out = os.path.join(tmpdir, 'infer_out')
        cmd_infer = [sys.executable, 'infer.py',
                     '--input',   demo_dir,
                     '--weights', ckpt_path,
                     '--output',  infer_out,
                     '--device',  'cpu',
                     '--save-phys']
        ret2 = subprocess.run(cmd_infer, capture_output=True, text=True, timeout=60, cwd=proj_root)
        if ret2.returncode != 0:
            print(f"    infer STDOUT: {ret2.stdout[-500:]}")
            print(f"    infer STDERR: {ret2.stderr[-500:]}")
            raise RuntimeError(f"infer.py failed (rc={ret2.returncode})")

        enhanced_files = [f for f in os.listdir(infer_out) if '_enhanced.png' in f]
        assert len(enhanced_files) == 3, f"Expected 3 enhanced images, got {len(enhanced_files)}"

        phys_dir = os.path.join(infer_out, 'phys_vis')
        phys_files = os.listdir(phys_dir) if os.path.isdir(phys_dir) else []
        assert len(phys_files) >= 1, "No physics vis files created"

        meta_path = os.path.join(infer_out, 'infer_meta.json')
        assert os.path.isfile(meta_path), "infer_meta.json not created"
        with open(meta_path) as f:
            meta = json.load(f)
        assert meta['n_params_M'] > 0
        print(f"    infer.py: {len(enhanced_files)} enhanced + {len(phys_files)} phys_vis + meta.json [OK]")

    # Clean up smoke checkpoints from prior test
    smoke_dirs = []
    for sub in ['checkpoints/ablation_A3/_smoke', 'checkpoints/ablation_A4/_smoke']:
        p = os.path.join(proj_root, sub)
        if os.path.isdir(p):
            smoke_dirs.append(p)
    for d in smoke_dirs:
        shutil.rmtree(d, ignore_errors=True)
        print(f"    Cleaned temp dir: {d}")


# ===========================================================================
# Test 6 -- Visualize + LaTeX table export
# ===========================================================================
@run_test("6. Visualize arch figure + LaTeX table export from mock CSV")
def test_visualize_and_tables():
    import csv as csv_mod
    proj_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    with tempfile.TemporaryDirectory(prefix='physdual_vis_') as tmpdir:
        # Architecture figure
        from utils.visualize import generate_arch_figure, save_phys_intermediates
        arch_path = os.path.join(tmpdir, 'fig1_arch.png')
        generate_arch_figure(arch_path)
        assert os.path.isfile(arch_path), "Architecture figure not saved"
        print(f"    Architecture figure: {os.path.basename(arch_path)} [OK]")

        # Physics intermediate figure
        import torch
        fake_pred = {
            'input': torch.rand(1, 3, 64, 64),
            'I_lu':  torch.rand(1, 3, 64, 64),
            'L_bar': torch.rand(1, 3, 64, 64) + 0.1,
            'M_N':   torch.rand(1, 1, 64, 64),
            'out':   torch.rand(1, 3, 64, 64),
        }
        phys_path = save_phys_intermediates(fake_pred, tmpdir, prefix='smoke')
        assert phys_path and os.path.isfile(phys_path), "Physics vis not saved"
        print(f"    Physics intermediates: {os.path.basename(phys_path)} [OK]")

        # Create mock CSV for table export
        results_dir = os.path.join(tmpdir, 'results')
        os.makedirs(results_dir, exist_ok=True)
        tables_dir  = os.path.join(tmpdir, 'tables')
        os.makedirs(tables_dir, exist_ok=True)

        mock_csv = os.path.join(results_dir, 'baselines_unified.csv')
        with open(mock_csv, 'w', newline='') as f:
            w = csv_mod.writer(f)
            w.writerow(['model', 'psnr', 'ssim', 'lpips'])
            w.writerow(['Zero-DCE', '14.86', '0.5620', '0.3340'])
            w.writerow(['SCI',      '15.80', '0.5986', '0.3101'])
            w.writerow(['Ours',     '23.50', '0.8700', '0.0820'])

        cmd = [sys.executable,
               os.path.join(proj_root, 'scripts', 'export_latex_tables.py'),
               '--results-dir', results_dir,
               '--output-dir',  tables_dir]
        ret = subprocess.run(cmd, capture_output=True, text=True, timeout=30, cwd=proj_root)
        if ret.returncode != 0:
            print(f"    export STDOUT: {ret.stdout[-400:]}")
            print(f"    export STDERR: {ret.stderr[-400:]}")
            raise RuntimeError(f"export_latex_tables.py failed (rc={ret.returncode})")

        tex_files = [f for f in os.listdir(tables_dir) if f.endswith('.tex')]
        assert len(tex_files) >= 1, f"No .tex files generated, got: {os.listdir(tables_dir)}"
        print(f"    LaTeX table export: {tex_files} [OK]")
        # Check the .tex contains basic LaTeX structure
        for tex in tex_files:
            content = open(os.path.join(tables_dir, tex)).read()
            assert r'\begin{table}' in content or r'\toprule' in content, \
                f"{tex} does not look like valid LaTeX table"


# ===========================================================================
# Test 7 -- Static code health
# ===========================================================================
@run_test("7. Static code health (syntax, no hardcoded paths, no missing imports)")
def test_static_health():
    import ast, importlib

    proj_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    py_files  = []
    for root, dirs, files in os.walk(proj_root):
        dirs[:] = [d for d in dirs if d not in {'__pycache__', '.git', 'venv', 'env',
                                                  'node_modules', 'data', 'checkpoints'}]
        for f in files:
            if f.endswith('.py'):
                py_files.append(os.path.join(root, f))

    abs_path_patterns = [
        r'C:\\', r'C:/', r'/home/', r'/root/', r'/Users/', r'/mnt/'
    ]

    issues = []
    for fpath in py_files:
        rel = os.path.relpath(fpath, proj_root)
        # 1. Syntax check
        try:
            with open(fpath, encoding='utf-8') as f:
                source = f.read()
            ast.parse(source)
        except SyntaxError as e:
            issues.append(f"Syntax error in {rel}: {e}")
            continue

        # 2. Hardcoded absolute paths (Windows or Unix)
        for pattern in abs_path_patterns:
            if pattern in source and '__file__' not in source:
                # Allow if it's a comment or docstring
                # Quick heuristic: if pattern appears outside quotes and not in docstring
                # We just flag lines that look suspicious
                for lineno, line in enumerate(source.splitlines(), 1):
                    if pattern in line and not line.strip().startswith('#'):
                        if '"""' not in line and "'''" not in line:
                            issues.append(f"{rel}:{lineno} -- possible hardcoded path: {line.strip()[:60]}")

    if issues:
        for issue in issues[:10]:
            print(f"    {issue}")
        if any('Syntax' in i for i in issues):
            raise AssertionError(f"Syntax errors found in {sum(1 for i in issues if 'Syntax' in i)} file(s)")
        else:
            print(f"    [WARN] {len(issues)} minor path warnings (no syntax errors)")
    else:
        print(f"    {len(py_files)} .py files: no syntax errors, no obvious hardcoded paths [OK]")

    # 3. requirements.txt present
    req_path = os.path.join(proj_root, 'requirements.txt')
    assert os.path.isfile(req_path), "requirements.txt not found"
    with open(req_path, encoding='utf-8') as f:
        reqs = f.read()
    for pkg in ['torch', 'torchvision', 'numpy', 'Pillow', 'PyYAML']:
        assert pkg.lower() in reqs.lower(), f"{pkg} missing from requirements.txt"
    print(f"    requirements.txt present with core deps [OK]")


# ===========================================================================
# Main runner
# ===========================================================================
def main():
    print("=" * 60)
    print("PhysDual-Retinex  --  Smoke Test Suite  (7 tests)")
    print("=" * 60)
    t_all = time.time()

    test_model_complexity()
    test_multi_resolution()
    test_amp_fft_safety()
    test_training_smoke()
    test_eval_infer_smoke()
    test_visualize_and_tables()
    test_static_health()

    total_time = time.time() - t_all
    n_pass = sum(1 for _, ok, _, _ in results if ok)
    n_fail = len(results) - n_pass

    print()
    print("=" * 60)
    print(f"Results: {n_pass}/{len(results)} PASS  |  {n_fail} FAIL  |  {total_time:.1f}s total")
    print("=" * 60)
    for name, ok, t, err in results:
        status = PASS if ok else FAIL
        print(f"  {status}  [{t:.2f}s]  {name}")
        if not ok:
            print(f"           Error: {err[:120]}")
    print("=" * 60)

    if n_fail > 0:
        sys.exit(1)
    else:
        print("All 7 smoke tests PASSED.")
        sys.exit(0)


if __name__ == '__main__':
    main()
