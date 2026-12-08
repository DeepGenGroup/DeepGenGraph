"""Dynamic attention launcher: ABI, causal mode and CPU-side validation."""
import contextlib
import ctypes
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import torch


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("dynamic_launcher", ROOT / "launchKernel_ds.py")
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


class DynamicLauncherTest(unittest.TestCase):
    def parse(self, *args):
        return launcher.parse_arguments(["--hsaco", "dynamic.hsaco", *args])

    def test_lengths_and_launch_grid(self):
        args = self.parse()
        self.assertEqual((args.q_len, args.kv_len), (4100, 4100))
        self.assertEqual(args.grid, (33, 32, 1))
        self.assertEqual(args.block, (256, 1, 1))
        for q_len, kv_len in [(1, 257), (127, 129), (128, 128), (129, 127), (4100, 4096)]:
            args = self.parse("--q-len", str(q_len), "--kv-len", str(kv_len))
            self.assertEqual(args.shape, (1, 32, q_len, 128))
            self.assertEqual(args.grid, ((q_len + 127) // 128, 32, 1))
            self.assertEqual(args.kv_len, kv_len)
        args = self.parse("--shape", "1,32,129,128")
        self.assertEqual((args.q_len, args.kv_len), (129, 129))
        args = self.parse("--qLen", "5", "--kvLen", "7")
        self.assertEqual((args.q_len, args.kv_len), (5, 7))

    def test_reject_incompatible_configuration(self):
        for flags in [("--q-len", "0"), ("--kv-len", "-1"),
                      ("--kv-len", str(1 << 63)), ("--block", "128,1,1"),
                      ("--grid", "32,32,1"), ("--shape", "2,32,129,128"),
                      ("--shape", "1,32,129,64"), ("--k-layout", "bhds"),
                      ("--causal", "--noncausal")]:
            with self.subTest(flags=flags), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    self.parse(*flags)

    def test_causal_mode_aliases_and_config_override(self):
        self.assertIs(self.parse().causal, True)
        for flag in ('--noncausal', '--non-causal'):
            self.assertIs(self.parse(flag).causal, False)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'launch.json'
            path.write_text(json.dumps({'causal': False}))
            self.assertIs(self.parse('--config', str(path)).causal, False)
            self.assertIs(self.parse('--config', str(path), '--causal').causal, True)
            path.write_text(json.dumps({'causal': True}))
            self.assertIs(self.parse('--config', str(path), '--noncausal').causal, False)
            path.write_text(json.dumps({'causal': 'false'}))
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.parse('--config', str(path))

    def test_config_length_override_recomputes_grid(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "launch.json"
            path.write_text(json.dumps(dict(q_len=4100, kv_len=127, grid=[33, 32, 1])))
            args = self.parse("--config", str(path), "--q-len", "129")
            self.assertEqual((args.q_len, args.kv_len), (129, 127))
            self.assertEqual(args.grid, (2, 32, 1))
            path.write_text(json.dumps(dict(q_len=True)))
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.parse("--config", str(path))

    def test_main_passes_selected_mode_to_sdpa(self):
        # Exercise the actual benchmark callback: parsing the flag alone does
        # not catch a hard-coded causal baseline in main(). No GPU is needed.
        with tempfile.TemporaryDirectory() as directory:
            binary = Path(directory) / 'kernel.hsaco'
            binary.write_bytes(b'test')
            for flag, causal in [('--causal', True), ('--noncausal', False),
                                 ('--non-causal', False)]:
                with self.subTest(flag=flag), contextlib.ExitStack() as stack:
                    stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                    stack.enter_context(mock.patch.object(torch.version, 'hip', 'test'))
                    stack.enter_context(mock.patch.object(torch.cuda, 'is_available', return_value=True))
                    for name in ('set_device', 'init', 'get_device_name'):
                        stack.enter_context(mock.patch.object(torch.cuda, name))
                    for name in ('randn', 'full'):
                        stack.enter_context(mock.patch.object(torch, name))
                    stack.enter_context(mock.patch.object(launcher, 'build_attention_args'))
                    stack.enter_context(mock.patch.object(launcher, 'loaded_hsaco',
                                                         return_value=contextlib.nullcontext(mock.Mock())))
                    baseline = stack.enter_context(mock.patch.object(launcher, 'attention_baseline_sdpa'))
                    stack.enter_context(mock.patch.object(launcher, 'benchmark_attention',
                        side_effect=lambda baseline_fn, *a, **kw: (baseline_fn(), [1.0], [1.0])))
                    stack.enter_context(mock.patch.object(launcher, 'compare_results', return_value=True))
                    launcher.main(['--hsaco', str(binary), '--q-len', '1', flag])
                    baseline.assert_called_once()
                    self.assertIs(baseline.call_args.kwargs['causal'], causal)

    def test_tensor_binding_and_rectangular_causal_reference(self):
        for q_len, kv_len in [(1, 7), (7, 1), (5, 9), (9, 5)]:
            q = torch.zeros(1, 32, q_len, 128, dtype=torch.float16)
            k = torch.zeros(1, 32, kv_len, 128, dtype=torch.float16)
            v = torch.arange(kv_len, dtype=torch.float16).view(1, 1, kv_len, 1).expand_as(k).contiguous()
            out = torch.empty_like(q)
            args = launcher.build_attention_args(q, k, v, out)
            self.assertIs(args[1], k)
            self.assertEqual(len(args), 6)
            self.assertIsInstance(args[4], ctypes.c_int64)
            self.assertIsInstance(args[5], ctypes.c_int64)
            self.assertEqual((args[4].value, args[5].value), (q_len, kv_len))
            actual = launcher.attention_baseline_sdpa(q, k, v)
            # Zero scores give the mean of keys 0..min(query, kvLen-1).
            expected = torch.arange(q_len).clamp(max=kv_len - 1).float() / 2
            torch.testing.assert_close(actual[0, 0, :, 0].float(), expected, atol=.002, rtol=.002)
        with self.assertRaisesRegex(ValueError, 'contiguous FP16'):
            launcher.build_attention_args(q.float(), k, v, out)
        with self.assertRaises(ValueError):
            launcher.build_attention_args(q, k.transpose(-2, -1).contiguous(), v, out)

    def test_hip_receives_four_pointers_and_two_int64_values(self):
        buffers = []
        for pointer in (0x1000, 0x2000, 0x3000, 0x4000):
            tensor = mock.Mock(spec=torch.Tensor)
            tensor.is_cuda = True
            tensor.data_ptr.return_value = pointer
            buffers.append(tensor)
        hip = mock.Mock()
        hip.hipModuleLoad.return_value = hip.hipModuleGetFunction.return_value = 0
        hip.hipModuleUnload.return_value = 0
        stream = mock.Mock(cuda_stream=0x1234)

        def launch(*args):
            self.assertEqual(args[1:7], (33, 32, 1, 256, 1, 1))
            self.assertEqual(args[8].value, 0x1234)
            params = args[9]
            self.assertEqual(len(params), 6)
            pointers = [ctypes.cast(params[i], ctypes.POINTER(ctypes.c_void_p)).contents.value
                        for i in range(4)]
            lengths = [ctypes.cast(params[i], ctypes.POINTER(ctypes.c_int64)).contents.value
                       for i in (4, 5)]
            self.assertEqual(pointers, [0x1000, 0x2000, 0x3000, 0x4000])
            self.assertEqual(lengths, [4100, 127])
            return 0

        hip.hipModuleLaunchKernel.side_effect = launch
        with mock.patch.object(launcher, 'hip', hip), mock.patch.object(torch.cuda, 'init'), \
                mock.patch.object(torch.cuda, 'current_stream', return_value=stream):
            with launcher.loaded_hsaco('dynamic.hsaco', 'Attn_p2',
                    buffers + [ctypes.c_int64(4100), ctypes.c_int64(127)],
                    (33, 32, 1), (256, 1, 1)) as run:
                run()
                run()
        self.assertEqual(hip.hipModuleLaunchKernel.call_count, 2)
        stream.synchronize.assert_called_once()
        hip.hipModuleUnload.assert_called_once()


if __name__ == '__main__':
    unittest.main()
