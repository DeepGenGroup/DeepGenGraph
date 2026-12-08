#!/usr/bin/env python3
"""Graph -> BlockIR contracts; run after building FriskGraphOpt and FriskExe.

Optional end-to-end lane-model regression (from repository root):
  Frisk/build/src/FriskExe --input_ir=frisk.graph_ir \
    --input=blockIR_causal_dynshape.graph.mlir --output=/tmp/graph-attention.ll \
    --pipeline=0 --reorder=1 --pack-shared=1 --wmma-layout=3.3 --math=approx \
    --threads=256 --block-warps=4,1 --llvm-opt=0
  python3 Frisk/src/test/unittest/check_frisk_graph_lowering.py \
    --llvm=/tmp/graph-attention.ll

The model checks values and memory accesses, not device scheduling/hazards.
"""
import argparse
from pathlib import Path
import re
import subprocess
import tempfile

from check_frisk_graph import ROOT, binary, function, gemm, run, softmax


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tool', type=Path, default=ROOT / 'Frisk/build/src/test/FriskGraphOpt')
    parser.add_argument('--compiler', type=Path, default=ROOT / 'Frisk/build/src/FriskExe')
    parser.add_argument("--llvm", type=Path, help="Optionally execute an exported dynamic attention kernel in the lane model")
    args = parser.parse_args()

    def lower(source, error=None):
        text = run(args.tool, source, '--lower-frisk-graph', '--verify-each', error=error)
        if error is None:
            # Launch metadata remains as attributes after graph ops are lowered.
            assert not re.search(r'\bfriskgraph\.\w+\s+(?![=\s])', text), text
            assert 'unrealized_conversion_cast' not in text
            assert not re.search(r'tensor<[^>]*xf(?:16|32|64)>', text), text
            # Pass registration loads the target dialect; repeat to check both
            # printed assembly and idempotence without relying on unregistered ops.
            assert run(args.tool, text, '--lower-frisk-graph') == text
        return text

    def thread_ids(text):
        return re.findall(r'gpu\.thread_id ([xyz]) \{range = (\d+) : index\}', text)

    def launch(body='', attrs='friskgraph.block = array<i64: 32, 4, 1>'):
        return f'module {{ func.func @launch() attributes {{{attrs}}} {{\n{body}\nreturn\n}} }}'

    # Missing IDs come from launch metadata, including unit dimensions. Existing
    # IDs are preserved and the lower() helper also checks pass idempotence.
    text = lower(launch())
    assert thread_ids(text) == [('x', '32'), ('y', '4'), ('z', '1')], text
    text = lower(launch('%y = gpu.thread_id y {range = 2 : index}'))
    assert sorted(thread_ids(text)) == [('x', '32'), ('y', '4'), ('z', '1')], text
    text = lower(launch('%x = gpu.thread_id x\n%y = gpu.thread_id y\n%z = gpu.thread_id z'))
    assert thread_ids(text) == [('x', '32'), ('y', '4'), ('z', '1')], text
    text = lower(launch('%p = arith.constant true\nscf.if %p {\n%y = gpu.thread_id y\n}'))
    assert sorted(thread_ids(text)) == [('x', '32'), ('y', '4'), ('z', '1')], text
    for body in ('', '%x = gpu.thread_id x'):
        text = lower(launch(body, 'thread_num = 128 : i32'))
        assert thread_ids(text) == [('x', '128')], text
    text = lower(launch(attrs='friskgraph.block = array<i64: 32, 4, 1>, thread_num = 128 : i32'))
    assert thread_ids(text) == [('x', '32'), ('y', '4'), ('z', '1')], text
    assert 'gpu.thread_id' not in lower(function('', ''))
    text = lower('''module {
      func.func private @external() attributes {friskgraph.block = array<i64: 64, 1, 1>}
      func.func @first() attributes {thread_num = 64 : i32} { return }
      func.func @second() attributes {thread_num = 128 : i32} { return }
    }''')
    assert thread_ids(text) == [('x', '64'), ('x', '128')], text
    print('PASS missing/existing thread IDs, launch ranges, legacy counts and external functions')

    fixture = (ROOT / 'Frisk/src/test/frisk_graph_causal_dynshape.mlir').read_text()
    attention = lower(fixture)
    roles = {
        'running_max': 'max', 'score_shift': 'sub', 'rescale_exponent': 'sub',
        'rescale': 'exp2', 'scale_sum': 'mul', 'weights': 'exp2', 'scale_output': 'mul',
    }
    for role, op in roles.items():
        lines = [line for line in attention.splitlines() if f'frisk.softmax_role = "{role}"' in line]
        assert len(lines) == 1 and f'frisk.{op} ' in lines[0], (role, lines)
        assert 'frisk.online_softmax = "exp2-v1"' in lines[0]
    assert attention.count('frisk.softmax_role =') == 7
    assert attention.count('frisk.reduce ') == 2
    assert attention.count('frisk.gemm(') == 2
    assert 'strided<[?, ?, 1, 128]>' in attention
    assert 'frisk.seq_len_args = array<i64: 4, 5, 5, 4>' in attention
    assert attention.count(' mask ') == 4 and attention.count(' other ') == 3
    assert 'frisk.nan_propagate' in attention
    assert re.search(r'affine.yield .*vector<128x128xf32>', attention)
    print('PASS dynamic attention, buffer strides/masks, vector state and seven softmax roles')

    for op in ('add', 'sub', 'mul', 'div', 'max'):
        lower(binary(op=op))
    for source in [binary(rhs='f32'), binary(lhs='f32', rhs='tensor<4x8xf32>'),
                   binary(lhs='tensor<4x1xf32>', rhs='tensor<1x8xf32>'),
                   binary(lhs='tensor<4x8xf64>', rhs='f64', result='tensor<4x8xf64>'),
                   gemm(), gemm(a='tensor<8x4xf16>', b='tensor<16x8xf16>',
                                attrs='{transA = true, transB = true}'),
                   gemm(a='tensor<4x8xbf16>', b='tensor<8x16xbf16>'), softmax()]:
        lower(source)
    lower(function('%a: tensor<4x8xf16>, %b: tensor<8x4xf16>', '''
      %r = friskgraph.matmul %a, %b : (tensor<4x8xf16>, tensor<8x4xf16>) -> tensor<4x4xf32>
      %e = friskgraph.exp2 %r : tensor<4x4xf32>
      %t = friskgraph.cast %e : (tensor<4x4xf32>) -> tensor<4x4xf16>
      %s = friskgraph.reduce %t {kind="add", axis=0:i64} : (tensor<4x4xf16>) -> tensor<1x4xf16>
    '''))
    text = lower(function('%x: f32', '''
      %n = arith.constant -0.0 : f32
      %a = friskgraph.full %n : (f32) -> tensor<4x8xf32>
      %b = friskgraph.full %x : (f32) -> tensor<4x8xf32>
    '''))
    assert 'dense<-0.000000e+00>' in text and 'frisk.mask_yield %arg0' in text
    print('PASS all arithmetic, transpose, bf16, scalar broadcast and signed-zero splats')

    # All boundaries agree on vector types, including a simultaneous state swap
    # and an if that returns an earlier snapshot. Never copy into loop arguments.
    text = lower('''module {
      func.func private @callee(tensor<4x8xf32>) -> tensor<4x8xf32>
      func.func @control(%a: tensor<4x8xf32>, %b: tensor<4x8xf32>, %p: i1) -> tensor<4x8xf32> {
        %z = arith.constant 0 : index
        %one = arith.constant 1 : index
        %n = arith.constant 3 : index
        %r:2 = scf.for %i = %z to %n step %one iter_args(%x=%a, %y=%b)
            -> (tensor<4x8xf32>, tensor<4x8xf32>) {
          scf.yield %y, %x : tensor<4x8xf32>, tensor<4x8xf32>
        }
        %s = scf.if %p -> tensor<4x8xf32> {
          %sum = friskgraph.add %r#0, %r#1 : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
          scf.yield %sum : tensor<4x8xf32>
        } else {
          scf.yield %a : tensor<4x8xf32>
        }
        %out = func.call @callee(%s) : (tensor<4x8xf32>) -> tensor<4x8xf32>
        return %out : tensor<4x8xf32>
      }
    }''')
    assert 'frisk.copy' not in text
    assert '@callee(vector<4x8xf32>) -> vector<4x8xf32>' in text
    print('PASS scf.for/if, simultaneous state swap, calls and function results')

    source = function('%g: memref<4x8xf32, 1>', '''
      %z = arith.constant 0 : index
      %s = friskgraph.alloc_shm {alignment=32:i64} : memref<4x8xf32, 3>
      %a = friskgraph.load %g[%z,%z] : memref<4x8xf32, 1> -> tensor<4x8xf32>
      friskgraph.store %a, %s[%z,%z] : tensor<4x8xf32>, memref<4x8xf32, 3>
      %b = friskgraph.load %s[%z,%z] : memref<4x8xf32, 3> -> tensor<4x8xf32>
      friskgraph.store %a, %s[%z,%z] : tensor<4x8xf32>, memref<4x8xf32, 3>
      friskgraph.store %b, %g[%z,%z] : tensor<4x8xf32>, memref<4x8xf32, 1>
    ''')
    text = lower(source)
    assert text.count('frisk.alloc_buffer') == 3  # explicit buffer + two distinct load snapshots
    assert text.count('frisk.copy ') == 5
    assert 'alignment = 32' in text
    print('PASS shared allocation, buffer IO and distinct load snapshots')

    lower(function('%x: tensor<4x8xf32>, %p: i1', '''
      %v = arith.select %p, %x, %x : tensor<4x8xf32>
    '''), error='unsupported operation consuming/producing graph tiles')
    lower(function('%s: memref<4x8xf32, 3>', '''
      %z = arith.constant 0 : index
      %n = arith.constant 8 : index
      %f = arith.constant 0.0 : f32
      %m = friskgraph.mem_mask(%z,%z,%n,%n) : tensor<4x8xi1>
      %x = friskgraph.load %s[%z,%z] mask %m : tensor<4x8xi1> other %f : f32
          : memref<4x8xf32, 3> -> tensor<4x8xf32>
    '''), error='masked shared-buffer IO is not supported')
    print('PASS unsupported tensor consumers and masked shared IO report source diagnostics')

    with tempfile.TemporaryDirectory() as directory:
        input_path = Path(directory) / 'input.mlir'
        output_path = Path(directory) / 'output.mlir'
        input_path.write_text(fixture.replace('    %tx = gpu.thread_id x\n', ''))
        command = [str(args.compiler), '--input_ir=frisk.graph_ir', f'--input={input_path}',
                   '--emit=block-ir', f'--output={output_path}']
        result = subprocess.run(command, capture_output=True, text=True, timeout=120)
        assert result.returncode == 0, result.stderr[-8000:]
        output = output_path.read_text()
        assert output.count('frisk.softmax_role =') == 7
        assert thread_ids(output) == [('x', '256')], output
        run(args.tool, output, '--lower-frisk-graph', '--verify-each')
        result = subprocess.run([*command, '--threads=128'], capture_output=True,
                                text=True, timeout=120)
        assert result.returncode == 0, result.stderr[-8000:]
        assert thread_ids(output_path.read_text()) == [('x', '128')]
        result = subprocess.run([x.replace('=frisk.graph_ir', '=frisk.block_ir') for x in command],
                                capture_output=True, text=True, timeout=120)
        assert result.returncode != 0 and 'require --input_ir=frisk.graph_ir' in result.stderr
    print('PASS main graph input, BlockIR emission and incorrect input-stage diagnostic')
    if args.llvm:
        check_llvm(args.llvm.read_text())


def check_llvm(text):
    import numpy as np
    from check_attention_llvm_numerics import LLVMWorkgroupModel, report
    from check_attention_llvm_numerics import split_args

    class Model(LLVMWorkgroupModel):
        def call(self, body):
            if '@llvm.amdgcn.workgroup.id.x(' in body:
                return np.full(self.t, self.block, dtype=np.int64)
            if '@llvm.amdgcn.workgroup.id.y(' in body:
                return np.full(self.t, self.head, dtype=np.int64)
            if '@llvm.vector.reduce.fmaximum.' in body:
                operands = re.search(r'@llvm\.vector\.reduce\.fmaximum\.[\w.]+\((.*)\)', body)[1]
                return np.maximum.reduce(self.typed(operands), axis=1)
            if '@llvm.maximum.' in body:
                operands = re.search(r'@llvm\.maximum\.[\w.]+\((.*)\)', body)[1]
                a, b = [self.typed(x) for x in split_args(operands)]
                return np.maximum(a, b)
            return super().call(body)

    rng = np.random.default_rng(2026)
    for q_len, kv_len, head, block in [(17, 11, 31, 0), (129, 129, 0, 1)]:
        q = (rng.standard_normal((32, q_len, 128)) * 0.3).astype(np.float16)
        k = (rng.standard_normal((32, kv_len, 128)) * 0.3).astype(np.float16)
        v = rng.standard_normal((32, kv_len, 128)).astype(np.float16)
        model = Model(text, q, k, v, head=head, block=block, scalar_args=(q_len, kv_len))
        with np.errstate(invalid='ignore', over='ignore', divide='ignore'):
            result = model.run().reshape(q.shape)
        start, end = block * 128, min((block + 1) * 128, q_len)
        scores = q[head, start:end].astype(np.float32) @ k[head].astype(np.float32).T / np.sqrt(128)
        scores[np.arange(kv_len)[None, :] > np.arange(start, end)[:, None]] = -np.inf
        weights = np.exp(scores - scores.max(axis=1, keepdims=True))
        weights /= weights.sum(axis=1, keepdims=True)
        expected = weights @ v[head].astype(np.float32)
        assert report(f'GraphIR -> LLVM qLen={q_len} kvLen={kv_len} block={block}',
                      result[head, start:end], expected)
        written = np.zeros_like(q, dtype=bool)
        written[head, start:end] = True
        assert np.isnan(result[~written]).all(), 'masked stores modified another row/head'
        assert model.mmac_count > 0


if __name__ == '__main__':
    main()
