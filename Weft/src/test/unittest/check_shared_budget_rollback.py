#!/usr/bin/env python3
"""Exercise weftc's IO specialization and physical LDS retry on dynamic GEMM."""
import json
from pathlib import Path
import runpy
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'Weft/python'))
sys.path.insert(0, str(ROOT / 'script'))
from weft import compile_kernel
from analyze_attention_codegen import llvm_report


def build(directory, budget):
    kernel = runpy.run_path(str(ROOT / 'Weft/python/examples/gemm_dyn_shape.py'))['Gemm']
    kernel.options['shm_max_budget'] = budget
    config = json.loads((ROOT / 'Weft/python/examples/gemm.pipeline.json').read_text())
    config['options'].update({'dump-weft-passes': 1, 'dump-llvm-passes': 0})
    pipeline = Path(directory) / 'pipeline.json'
    pipeline.write_text(json.dumps(config))
    compiled = compile_kernel(kernel, output_dir=directory, stage='llvm', pipeline=pipeline,
                              gpu_arch='gfx936')
    log = (compiled.directory / 'block-to-llvm.log').read_text()
    assert log.count('Masked loop tails: 1 iterations peeled') == 1
    assert 'pipeline-loops-versioned=1' in log and 'weft.full_tile_pipeline' in log
    report = llvm_report(compiled.llvm_ir.read_text())
    assert report['lds_bytes'] == compiled.metadata.static_shared_bytes
    assert compiled.metadata.dynamic_shared_bytes == 0
    return log, report


def main():
    # Each K step loads two 64x32 FP16 tiles (4 KiB each).
    with tempfile.TemporaryDirectory(prefix='weft-io-rollback-') as directory:
        log, report = build(directory, 16384)
        assert 'Shared budget rollback' not in log
        assert 'pipeline.prefetch_distance = 1' in log
        assert len(report['repeated_mma_regions']) == 2, report

        log, report = build(directory, 8192)
        first, retry = log.split('Shared budget rollback: restored module; retry=stream scheduling')
        assert 'budget=8192, rejected' in first
        assert 'pipeline-loops-versioned=0' in retry
        assert 'weft.full_tile_pipeline' not in retry and 'weft.pipeline_hint' not in retry
        assert 'Shared budget rollback' not in retry and 'budget=8192, accepted' in retry
        assert report['lds_bytes'] == 8192
        assert len(report['repeated_mma_regions']) == 1, report
    print('PASS hinted GEMM keeps both paths when they fit and drops the extra loop on retry')


if __name__ == '__main__':
    main()
