#!/usr/bin/env python3
"""Compile DSL GEMM and execute its exported LLVM with the lane/MMAC model.

Checks dynamic full/tail splitting, M/N edges, unaligned pitches and pipeline
ring wraps. The LLVM model checks arithmetic/addresses, not hardware timing.
"""
import argparse
import json
import os
import re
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
    # Both cleanups run without individual pipeline flags. The ring buffer
    # below still needs its backedge barrier.
    assert 'weft-simplify-bounded-affine' in log
    assert 'weft-thread-elide-backedge-barrier' in log
    assert 'Masked loop tails: 1 iterations peeled' in log
    assert 'pipeline-loops-versioned=1' in log
    assert 'pipeline.slots = 2 : i64' in log
    assert 'pipeline.prefetch_distance = 1 : i64' in log
    assert 'weft.dynamic_stride_alignment = 16 : i64' in log
    # The guarded 64x32 A tile keeps the runtime GM pitch while using the
    # same 16-byte packet XOR as a statically aligned pitch.
    assert re.search(r'weft\.shared_swizzles = array<i64: 7, 4, 8, 5>.*memref<64x32xf16, 3>', log)
    assert re.search(r'weft\.async_copy_gm_to_shm .*weft\.dma_bytes = 16 : i64'
                     r'.*weft\.dynamic_stride_alignment = 16 : i64.*memref<64x32xf16, 3>', log)
    assert 'buffer_load_dwordx4' in text
    assert 'capacity-guarded=0, pitch-guarded=4' in log
    assert '@llvm.amdgcn.ballot' not in text
    entry = text.split('  br ', 1)[0]
    assert len(re.findall(r'%dma\.pitch\.fits\w* = icmp', entry)) == 2
    # One wait each in steady state and drain. The steady state has a
    # publication barrier and a backedge barrier (exclude scheduler fences).
    assert text.count('s_waitcnt vmcnt(0)') == 2
    assert 'Thread LDS/MMA schedule:' in log
    loop = text.split('s_waitcnt vmcnt(0)', 1)[1].split('s_waitcnt vmcnt(0)', 1)[0]
    assert loop.count('call void @llvm.amdgcn.s.barrier') == 2
    matrix = 'call <4 x i32> @llvm.hcu.ds.read.m32x16.b16'
    assert loop.count(matrix) == 4 and loop.count('v_mmac_') == 8
    assert 'load half, ptr addrspace(3)' not in loop
    assert matrix in loop[loop.index('v_mmac_'):loop.rindex('v_mmac_')]
    assert 'load <8 x half>, ptr addrspace(1)' in loop  # large pitch fallback
    assert 'call void @llvm.amdgcn.global.load.async.lds' not in text
    assert 'call void @llvm.amdgcn.wait.asyncmark' not in text
    assert 'v_mmac_f32_16x16x16_f16' in text
    rng = np.random.default_rng(581)
    cases = [(128, 128, k, 0, 0) for k in (0, 1, 8, 31, 32, 33, 40, 64, 72, 128)]
    cases += [(129, 136, 72, x, y) for x, y in ((0, 0), (1, 0), (0, 1), (1, 1))]
    cases += [(128, 129, 64, 0, 0), (65, 67, 33, 1, 1), (33, 49, 15, 0, 0)]
    cases += [(129, 136, 72, x, y) for x, y in ((2, 0), (0, 2), (2, 2))]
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
        rows, cols = slice(x * 64, min((x + 1) * 64, m)), slice(y * 64, min((y + 1) * 64, n))
        expected = (a[rows].astype(np.float32) @ b[:, cols].astype(np.float32)).astype(np.float16)
        np.testing.assert_allclose(actual[rows, cols], expected, rtol=2e-3, atol=2e-3)
        outside = np.ones((m, n), dtype=bool)
        outside[rows, cols] = False
        assert np.isnan(actual[outside]).all(), 'out-of-tile store'
        eligible = (k >= 32 and k % 8 == 0 and n % 8 == 0 and
                    (x + 1) * 64 <= m and (y + 1) * 64 <= n)
        assert bool(model.dma_count) == eligible, 'DMA guard selected the wrong branch'
        if isinstance(model, DelayedDMA):
            assert not model.pending, 'outstanding DMA at return'
            assert model.overlapped_mma, 'prefetch did not overlap compute'
        print(f'PASS GEMM {m}x{n}x{k}, block=({x},{y}), MMAC={model.mmac_count}, DMA={model.dma_count}', flush=True)


def check_scheduling_budget(artifacts):
    # The 64x64 accumulator costs 16 words per lane. Model varying amounts of
    # already retained input on the same loop without changing the GEMM DAG.
    source = (artifacts / 'kernel.block.mlir').read_text()
    assert source.count('weft.pipeline_hint =') == 1
    driver = Path(os.environ.get('WEFT_EXE_PATH', ROOT / 'Weft/build/bin/weftc')).resolve()
    env = dict(os.environ, WEFT_GM_TO_SHM_MODE='async')
    for retained, expected, flags in [
            (0, (8, 4), []), (96, (4, 2), []), (112, None, []),
            (0, None, ['--ablate=lds-prefetch']),
            (96, (8, 0), ['--k-lds-prefetch=8']),
            (0, None, ['--k-lds-prefetch=8', '--ablate=lds-prefetch'])]:
        (artifacts / 'pressure.mlir').write_text(source.replace(
            'weft.pipeline_hint =', f'weft.retained_words = {retained} : i32, weft.pipeline_hint ='))
        result = subprocess.run(
            [driver, '--input_ir=weft.block_ir', '--input=pressure.mlir', '--output=pressure.ll',
             '--math=approx', '--wmma-layout=3.3', '--uniform-masks=1', '--llvm-opt=0', *flags],
            cwd=artifacts, env=env, capture_output=True, text=True, timeout=120)
        assert result.returncode == 0, result.stderr[-2000:]
        match = re.search(r'Fragment LDS prefetch: distance=(\d+), reduction-distance=(\d+)',
                          result.stderr)
        actual = tuple(map(int, match.groups())) if match else None
        assert actual == expected, (retained, flags, actual, expected)
        assert 'PrefetchGlobalPackets:' in result.stderr
    print('PASS GEMM adaptive LDS distances, debug override and independent ablation')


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
        config['options'].update({'dump-weft-passes': 1, 'dump-llvm-passes': 0,
                                  'qk-interleave': 0, 'pv-interleave': 0})
        pipeline = Path(directory) / 'pipeline.json'
        pipeline.write_text(json.dumps(config))
        subprocess.run(['python3', str(ROOT / 'Weft/python/examples/gemm_dyn_shape.py'),
                        '--stage', 'compile', '--output-dir', directory, '--pipeline', str(pipeline)],
                       env=env, check=True, capture_output=True, text=True, timeout=240)
        artifacts = next(Path(directory).glob('Gemm-*'))
        check(artifacts)
        check_scheduling_budget(artifacts)


if __name__ == '__main__':
    main()
