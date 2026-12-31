#!/usr/bin/env python3
"""Unit tests for ThreadGateInactiveWarpsPass (--weft-thread-gate-inactive-warps)."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from check_shared_cross_iteration import TOOLS

TOOL = TOOLS / 'ThreadTilingTest'
PASS = '--weft-thread-gate-inactive-warps'


def run(source, *flags):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / 'input.mlir'
        path.write_text(source)
        result = subprocess.run(
            [str(TOOL), str(path), '--allow-unregistered-dialect',
             '--verify-each', *flags],
            text=True,
            capture_output=True,
        )
        assert result.returncode == 0, result.stderr
        return result.stdout, result.stderr


class ThreadGateInactiveWarpsTest(unittest.TestCase):
    def test_replicated_tail_gates_compute_and_keeps_barriers_outside(self):
        source = '''#map_warp = affine_map<(d0) -> (d0 floordiv 64)>
module {
func.func @replicated_tail(
    %gm_in: memref<256xf16, 1>,
    %shm: memref<256xf16, 3>,
    %gm_out: memref<64xf32, 1>)
attributes {thread_num = 256 : i32, weft.block_warps = array<i64: 4, 1>} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c16_i32 = arith.constant 16 : i32
  %c64_i32 = arith.constant 64 : i32
  %zero_v = arith.constant dense<0.0> : vector<4xf32>
  %tid = gpu.thread_id x
  %warp = affine.apply #map_warp(%tid)
  %is_w0 = arith.cmpi slt, %warp, %c1 : index

  %task = weft.async_copy_gm_to_shm %gm_in to %shm {alignment = 16 : i64}
      : memref<256xf16, 1>, memref<256xf16, 3> -> !weft.async_task
  weft.wait_buffer_ready %task : !weft.async_task
  gpu.barrier

  %a = vector.load %shm[%c0] : memref<256xf16, 3>, vector<4xf16>
  %b = vector.load %shm[%c0] : memref<256xf16, 3>, vector<4xf16>
  %acc = llvm.inline_asm "v_mmac_f32_16x16x16_f16 $0, $1, $2, $3", "=v,v,v,0" %a, %b, %zero_v
      : (vector<4xf16>, vector<4xf16>, vector<4xf32>) -> vector<4xf32>
  %e = math.exp2 %acc : vector<4xf32>
  %s0 = vector.extract %e[0] : f32 from vector<4xf32>
  %peer, %valid = gpu.shuffle xor %s0, %c16_i32, %c64_i32 : f32
  %sum = arith.addf %s0, %peer : f32
  scf.if %is_w0 {
    memref.store %sum, %gm_out[%tid] : memref<64xf32, 1>
  }

  gpu.barrier
  return
}
}
'''
        after, log = run(source, PASS)
        self.assertIn('Thread gate inactive warps: gated 1 regions (1 MMAs)', log)
        self.assertIn('weft.active_warps = 1 : i64', after)
        self.assertIn('weft.wave_uniform = true', after)

        # Barriers and cooperative async copy must stay outside the gated scf.if.
        before_if, after_if = after.split('scf.if', 1)
        self.assertIn('weft.async_copy_gm_to_shm', before_if)
        self.assertIn('weft.wait_buffer_ready', before_if)
        self.assertIn('gpu.barrier', before_if)
        # The compute op is moved inside scf.if; trailing barrier stays outside.
        self.assertIn('v_mmac_f32_16x16x16_f16', after_if)
        self.assertEqual(after.count('gpu.barrier'), 2)
        # Redundant inner warp guard simplified to constant true.
        self.assertIn('arith.constant true', after_if)

        # Idempotence check.
        again, log2 = run(after, PASS)
        self.assertEqual(again, after)
        self.assertEqual(log2, '')

    def test_static_peeled_m_tail_infers_active_warps_from_row_bound(self):
        source = '''#map_row = affine_map<(d0) -> (64 + (d0 floordiv 64) * 16 + (d0 mod 16))>
module {
func.func @static_tail_72(
    %shm: memref<256xf16, 3>,
    %gm_out: memref<72xf32, 1>)
attributes {thread_num = 256 : i32, weft.block_warps = array<i64: 4, 1>} {
  %c0 = arith.constant 0 : index
  %c72 = arith.constant 72 : index
  %zero_v = arith.constant dense<0.0> : vector<4xf32>
  %tid = gpu.thread_id x
  %row = affine.apply #map_row(%tid)
  %in_bounds = arith.cmpi slt, %row, %c72 : index

  %a = vector.load %shm[%c0] : memref<256xf16, 3>, vector<4xf16>
  %b = vector.load %shm[%c0] : memref<256xf16, 3>, vector<4xf16>
  %acc = llvm.inline_asm "v_mmac_f32_16x16x16_f16 $0, $1, $2, $3", "=v,v,v,0" %a, %b, %zero_v
      : (vector<4xf16>, vector<4xf16>, vector<4xf32>) -> vector<4xf32>
  %s0 = vector.extract %acc[0] : f32 from vector<4xf32>
  scf.if %in_bounds {
    memref.store %s0, %gm_out[%row] : memref<72xf32, 1>
  }
  return
}
}
'''
        after, log = run(source, PASS)
        self.assertIn('Thread gate inactive warps: gated 1 regions (1 MMAs)', log)
        self.assertIn('weft.active_warps = 1 : i64', after)
        # Lane-level row < 72 guard must remain intact for wave 0 lanes 8..15.
        self.assertIn('arith.cmpi slt', after)

    def test_static_two_active_warps(self):
        source = '''#map_row = affine_map<(d0) -> (64 + (d0 floordiv 64) * 16 + (d0 mod 16))>
module {
func.func @static_tail_88(
    %shm: memref<256xf16, 3>,
    %gm_out: memref<96xf32, 1>)
attributes {thread_num = 256 : i32, weft.block_warps = array<i64: 4, 1>} {
  %c0 = arith.constant 0 : index
  %c88 = arith.constant 88 : index
  %zero_v = arith.constant dense<0.0> : vector<4xf32>
  %tid = gpu.thread_id x
  %row = affine.apply #map_row(%tid)
  %in_bounds = arith.cmpi slt, %row, %c88 : index

  %a = vector.load %shm[%c0] : memref<256xf16, 3>, vector<4xf16>
  %b = vector.load %shm[%c0] : memref<256xf16, 3>, vector<4xf16>
  %acc = llvm.inline_asm "v_mmac_f32_16x16x16_f16 $0, $1, $2, $3", "=v,v,v,0" %a, %b, %zero_v
      : (vector<4xf16>, vector<4xf16>, vector<4xf32>) -> vector<4xf32>
  %s0 = vector.extract %acc[0] : f32 from vector<4xf32>
  scf.if %in_bounds {
    memref.store %s0, %gm_out[%row] : memref<96xf32, 1>
  }
  return
}
}
'''
        after, log = run(source, PASS)
        self.assertIn('Thread gate inactive warps: gated 1 regions (1 MMAs)', log)
        self.assertIn('weft.active_warps = 2 : i64', after)

    def test_dynamic_seq_len_is_not_gated(self):
        source = '''#map_row = affine_map<(d0) -> (64 + (d0 floordiv 64) * 16 + (d0 mod 16))>
module {
func.func @dynamic_causal_tail(
    %shm: memref<256xf16, 3>,
    %gm_out: memref<?xf32, 1>,
    %seq_len: index)
attributes {thread_num = 256 : i32, weft.block_warps = array<i64: 4, 1>} {
  %c0 = arith.constant 0 : index
  %zero_v = arith.constant dense<0.0> : vector<4xf32>
  %tid = gpu.thread_id x
  %row = affine.apply #map_row(%tid)
  %in_bounds = arith.cmpi slt, %row, %seq_len : index

  %a = vector.load %shm[%c0] : memref<256xf16, 3>, vector<4xf16>
  %b = vector.load %shm[%c0] : memref<256xf16, 3>, vector<4xf16>
  %acc = llvm.inline_asm "v_mmac_f32_16x16x16_f16 $0, $1, $2, $3", "=v,v,v,0" %a, %b, %zero_v
      : (vector<4xf16>, vector<4xf16>, vector<4xf32>) -> vector<4xf32>
  %s0 = vector.extract %acc[0] : f32 from vector<4xf32>
  scf.if %in_bounds {
    memref.store %s0, %gm_out[%row] : memref<?xf32, 1>
  }
  return
}
}
'''
        before, _ = run(source)
        after, log = run(source, PASS)
        self.assertEqual(log, '')
        self.assertEqual(after, before)
        self.assertNotIn('weft.active_warps', after)

    def test_cross_warp_lds_broadcast_decouples_producer_from_all_wave_consumer(self):
        source = '''module {
func.func @scalar_lds_broadcast(
    %shm_in: memref<256xf16, 3>,
    %shm_peak: memref<1xf32, 3>,
    %gm_out: memref<256xf32, 1>)
attributes {thread_num = 256 : i32, weft.block_warps = array<i64: 4, 1>} {
  %c0 = arith.constant 0 : index
  %zero_v = arith.constant dense<0.0> : vector<4xf32>
  %tid = gpu.thread_id x
  %is_t0 = arith.cmpi eq, %tid, %c0 : index

  // Producer in wave-0 domain (replicated tail), broadcast via 4-byte LDS slot.
  %a = vector.load %shm_in[%c0] : memref<256xf16, 3>, vector<4xf16>
  %b = vector.load %shm_in[%c0] : memref<256xf16, 3>, vector<4xf16>
  %acc = llvm.inline_asm "v_mmac_f32_16x16x16_f16 $0, $1, $2, $3", "=v,v,v,0" %a, %b, %zero_v
      : (vector<4xf16>, vector<4xf16>, vector<4xf32>) -> vector<4xf32>
  %peak = vector.extract %acc[0] : f32 from vector<4xf32>
  scf.if %is_t0 {
    memref.store %peak, %shm_peak[%c0] : memref<1xf32, 3>
  }
  gpu.barrier

  // All 4 waves read peak from LDS and write global output.
  %bcast = memref.load %shm_peak[%c0] : memref<1xf32, 3>
  memref.store %bcast, %gm_out[%tid] : memref<256xf32, 1>
  return
}
}
'''
        after, log = run(source, PASS)
        self.assertIn('Thread gate inactive warps: gated 1 regions (1 MMAs)', log)
        self.assertIn('weft.active_warps = 1 : i64', after)
        # Barrier and all-wave LDS read + global store stay after the gated scf.if.
        self.assertEqual(after.count('gpu.barrier'), 1)
        after_barrier = after.split('gpu.barrier', 1)[1]
        self.assertIn('memref.load', after_barrier)
        self.assertIn('memref.store', after_barrier)


if __name__ == '__main__':
    unittest.main()
