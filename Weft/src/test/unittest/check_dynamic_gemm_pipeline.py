#!/usr/bin/env python3
"""Compile DSL GEMM and execute its exported LLVM with the lane/MMAC model.

Checks dynamic full/tail splitting, M/N edges, unaligned pitches and pipeline
ring wraps. The LLVM model checks arithmetic/addresses, not hardware timing.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from check_attention_llvm_numerics import LLVMWorkgroupModel
from check_auto_pipeline_attention import DelayedDMA

ROOT = Path(__file__).resolve().parents[4]


def check(artifacts):
    text = (artifacts / 'kernel.ll').read_text()
    log = (artifacts / 'block-to-llvm.log').read_text()
    assert 'Masked loop tails: 1 iterations peeled' in log
    assert 'pipeline-loops-versioned=1' in log
    assert 'pipeline.slots = 2 : i64' in log
    assert 'pipeline.prefetch_distance = 1 : i64' in log
    assert 'weft.dynamic_stride_alignment = 16 : i64' in log
    assert 'buffer_load_dwordx4' in text
    assert 's_waitcnt vmcnt(0)' in text
    assert 'call void @llvm.amdgcn.global.load.async.lds' not in text
    assert 'call void @llvm.amdgcn.wait.asyncmark' not in text
    assert 'v_mmac_f32_16x16x16_f16' in text
    rng = np.random.default_rng(581)
    cases = [(128, 128, k, 0, 0) for k in (0, 1, 8, 31, 32, 33, 40, 64, 72, 128)]
    cases += [(129, 136, 72, x, y) for x, y in ((0, 0), (1, 0), (0, 1), (1, 1))]
    cases += [(128, 129, 64, 0, 0)]
    cases += [(1024, 1024, 1024, x, y) for x, y in ((0, 0), (0, 7), (7, 0), (7, 7))]
    for m, n, k, x, y in cases:
        a = rng.normal(0, 0.25, (m, k)).astype(np.float16)
        b = rng.normal(0, 0.25, (k, n)).astype(np.float16)
        c = np.full((m, n), np.nan, dtype=np.float16)
        # Delay publication until the VM wait for a case that wraps both LDS
        # slots. Detect reads/overwrites of unfinished DMA destinations.
        model_type = DelayedDMA if (m, n, k) == (128, 128, 128) else LLVMWorkgroupModel
        model = model_type(text, a, b, c, head=x, block=y,
            scalar_args=(m, n, k), buffers=[a, b, c], output_buffer=2)
        actual = model.run().reshape(m, n)
        rows, cols = slice(x * 128, min((x + 1) * 128, m)), slice(y * 128, min((y + 1) * 128, n))
        expected = (a[rows].astype(np.float32) @ b[:, cols].astype(np.float32)).astype(np.float16)
        np.testing.assert_allclose(actual[rows, cols], expected, rtol=2e-3, atol=2e-3)
        outside = np.ones((m, n), dtype=bool)
        outside[rows, cols] = False
        assert np.isnan(actual[outside]).all(), 'out-of-tile store'
        eligible = (k >= 32 and k % 8 == 0 and n % 8 == 0 and
                    (x + 1) * 128 <= m and (y + 1) * 128 <= n)
        assert bool(model.dma_count) == eligible, 'DMA guard selected the wrong branch'
        if isinstance(model, DelayedDMA):
            assert not model.pending, 'outstanding DMA at return'
            assert model.overlapped_mma, 'prefetch did not overlap compute'
        print(f'PASS GEMM {m}x{n}x{k}, block=({x},{y}), MMAC={model.mmac_count}, DMA={model.dma_count}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifacts', type=Path, help='Reuse an existing DSL compile directory')
    args = parser.parse_args()
    if args.artifacts:
        check(args.artifacts)
        return
    with tempfile.TemporaryDirectory(prefix='dynamic-gemm-pipeline-') as directory:
        env = dict(os.environ, PYTHONPATH=str(ROOT / 'Weft/python'))
        # The schedule and alignment assertions above inspect intermediate MLIR.
        config = json.loads((ROOT / 'Weft/python/examples/gemm.pipeline.json').read_text())
        config['options'].update({'dump-weft-passes': 1, 'dump-llvm-passes': 0})
        pipeline = Path(directory) / 'pipeline.json'
        pipeline.write_text(json.dumps(config))
        subprocess.run(['python3', str(ROOT / 'Weft/python/examples/gemm_dyn_shape.py'),
                        '--stage', 'compile', '--output-dir', directory, '--pipeline', str(pipeline)],
                       env=env, check=True, capture_output=True, text=True, timeout=240)
        check(next(Path(directory).glob('Gemm-*')))


if __name__ == '__main__':
    main()
