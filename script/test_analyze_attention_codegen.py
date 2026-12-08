#!/usr/bin/env python3
"""SSA dependency diagnostics must distinguish %.pre from %.pre-phi."""
import unittest

from analyze_attention_codegen import llvm_report


class DMAOffsets(unittest.TestCase):
    def test_hyphenated_values(self):
        source = '''define amdgpu_kernel void @Attn_p2(i32 %thread) {
entry:
  %.pre-phi = add i32 %thread, 16
  %rsrc$1 = insertelement <4 x i32> zeroinitializer, i32 42, i32 0
  br label %loop
loop:
  %iv = phi i32 [ 0, %entry ], [ %next, %loop ]
  %.pre = add i32 %iv, 1
  %next = add i32 %iv, 1
  %offset = add i32 %.pre-phi, 32 ; unrelated comment: %.pre
  call void asm "buffer_load_dwordx4", ""(i32 0, i32 %offset, <4 x i32> %rsrc$1)
  call void asm "v_mmac_f32", ""()
  %more = icmp ult i32 %next, 4
  br i1 %more, label %loop, label %exit
exit:
  ret void
}
'''
        report = llvm_report(source)['repeated_mma_regions'][0]
        self.assertEqual(report['loop_carried_dma_offsets'], 0)
        self.assertEqual(report['dma_resources'], 1)
        dependent = source.replace('%offset = add i32 %.pre-phi', '%offset = add i32 %.pre')
        self.assertEqual(llvm_report(dependent)['repeated_mma_regions'][0]
                         ['loop_carried_dma_offsets'], 1)


if __name__ == '__main__':
    unittest.main()
