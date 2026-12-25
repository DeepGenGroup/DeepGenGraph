"""Attention-only test entry point included in exported standalone runners."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from .language.types import BufferType, DimExpr
from .metadata import KernelMetadata, evaluate
from .runtime import Launcher, benchmark_attention, require_gpu


def timing_summary(samples):
    """Summarize milliseconds with NumPy-compatible linear p90 interpolation."""
    ordered = sorted(samples)
    position = (len(ordered) - 1) * 0.9
    lower, upper = math.floor(position), math.ceil(position)
    p90 = ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)
    return dict(min=ordered[0], median=median(ordered), p90=p90, max=ordered[-1])


def attention_mask(q_len, kv_len, *, causal, window=None, device=None):
    """SDPA mask matching FA's bottom-right causal/window semantics."""
    if not causal:
        return None
    import torch
    qi = torch.arange(q_len, device=device)[:, None] + kv_len - q_len
    kj = torch.arange(kv_len, device=device)[None, :]
    mask = kj <= qi
    if window is not None:
        mask = mask & (qi - kj < window)
    return mask


def attention_layout(metadata, q_len, kv_len, batch=None):
    """Resolve dense BHSD Q/V/O and logical BHDS K without fixing ABI order."""
    buffers = [arg for arg in metadata.arguments if isinstance(arg.type, BufferType)]
    roles = {arg.type.role: arg for arg in buffers if arg.type.role is not None}
    outputs = [arg for arg in buffers if arg.type.role is None]
    if len(buffers) != 4 or set(roles) != {'q', 'k', 'v'} or len(outputs) != 1:
        raise ValueError('attention runner requires q/k/v roles and one output buffer')
    roles['o'] = outputs[0]
    if any(len(arg.type.shape) != 4 or arg.type.dtype.name != 'f16' or arg.type.space != 1
           for arg in buffers):
        raise ValueError('attention runner requires rank-four global FP16 buffers')
    dimensions = {}
    batch_dim = roles['q'].type.shape[0]
    if isinstance(batch_dim, DimExpr):
        if batch_dim.op != 'symbol':
            raise ValueError('dynamic batch must bind directly to an index argument')
        dimensions[batch_dim.args[0]] = 1 if batch is None else batch
    elif batch is not None and batch != batch_dim:
        raise ValueError(f'kernel requires batch={batch_dim}')
    for role, axis, length in (('q', 2, q_len), ('k', 3, kv_len)):
        expr = roles[role].type.shape[axis]
        if not isinstance(expr, DimExpr) or expr.op != 'symbol':
            raise ValueError('attention sequence lengths must bind directly to index arguments')
        name = expr.args[0]
        if name in dimensions and dimensions[name] != length:
            raise ValueError(f'conflicting values for shared dimension {name}')
        dimensions[name] = length
    scalars = [arg for arg in metadata.arguments if not isinstance(arg.type, BufferType)]
    if {arg.name for arg in scalars} != dimensions.keys() or any(arg.type.name != 'index' for arg in scalars):
        raise ValueError('attention runner supports only batch and sequence length index arguments')
    config = metadata.launch_config(**dimensions)
    shapes = {role: tuple(evaluate(x, dimensions) for x in arg.type.shape)
              for role, arg in roles.items()}
    b, h, sq, d = shapes['q']
    bk, hk, dk, sk = shapes['k']
    if (b != bk or d != dk or shapes['v'] != (b, hk, sk, d) or
            shapes['o'] != (b, h, sq, d) or h % hk):
        raise ValueError('incompatible attention shapes or Q/KV head ratio')
    for role, arg in roles.items():
        heads, length = (h, sq) if role in ('q', 'o') else (hk, sk)
        expected = (heads * length * d, length * d, 1, d) if role == 'k' else (
            heads * length * d, length * d, d, 1)
        if tuple(evaluate(x, dimensions) for x in arg.type.physical_strides) != expected:
            raise ValueError(f'{role}: attention runner requires dense physical BHSD layout')
    physical = {**shapes, 'k': (b, hk, sk, d)}
    return roles, dimensions, physical, config


def attention_main(metadata_data, test_spec, argv=None):
    """Load an existing binary, compare SDPA and record GPU event timings."""
    metadata = KernelMetadata.from_dict(metadata_data)
    binary_type = 'cubin' if metadata.is_cuda else 'hsaco'
    parser = argparse.ArgumentParser(description='Run an existing attention HSACO or CUBIN')
    parser.add_argument('--hsaco', '--cubin', dest='binary', type=Path,
                        default=Path(__file__).with_name(f'kernel.{binary_type}'))
    parser.add_argument('--batch', type=int, help='batch size (default: 1 for dynamic kernels)')
    parser.add_argument('--q-len', type=int, default=test_spec['q_len'])
    parser.add_argument('--kv-len', type=int)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--repeat', type=int, default=50)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--atol', type=float, default=1e-2)
    parser.add_argument('--rtol', type=float, default=1e-2)
    parser.add_argument('--result', type=Path, help='Defaults to test-result.json next to the binary')
    parser.add_argument('--describe', action='store_true', help='Print resolved ABI/shapes/grid without importing torch or HIP')
    args = parser.parse_args(argv)
    if args.kv_len is None:
        args.kv_len = test_spec['kv_len'] if args.q_len == test_spec['q_len'] else args.q_len
    if args.device < 0 or args.warmup < 0 or args.repeat <= 0:
        parser.error('device/warmup must be nonnegative; repeat must be positive')
    if any(not math.isfinite(value) or value < 0 for value in (args.atol, args.rtol)):
        parser.error('atol and rtol must be finite and nonnegative')
    roles, dimensions, shapes, config = attention_layout(metadata, args.q_len, args.kv_len, args.batch)
    report = dict(kernel=metadata.name, batch=shapes['q'][0], q_len=args.q_len, kv_len=args.kv_len,
                  shapes=shapes, causal=test_spec['causal'], window=test_spec['window'],
                  shared_memory=metadata.to_dict()['shared_memory'], gpu_arch=metadata.gpu_arch,
                  grid=config['gridDims'], block=config['blockDims'],
                  abi=[{'name': arg.name, 'type': arg.abi} for arg in metadata.arguments])
    if args.describe:
        print(json.dumps(report, indent=2))
        return report
    if not args.binary.is_file():
        raise FileNotFoundError(args.binary)
    torch = require_gpu()
    if args.device >= torch.cuda.device_count():
        raise ValueError(f'GPU device {args.device} is unavailable')
    with torch.cuda.device(args.device), torch.inference_mode():
        torch.manual_seed(args.seed)
        q = torch.randn(shapes['q'], device='cuda', dtype=torch.float16)
        k = torch.randn(shapes['k'], device='cuda', dtype=torch.float16)
        v = torch.randn(shapes['v'], device='cuda', dtype=torch.float16)
        out = torch.full_like(q, float('nan'))
        values = {**dimensions, **{roles[role].name: tensor for role, tensor in
                                  zip(('q', 'k', 'v', 'o'), (q, k, v, out))}}
        groups = q.shape[1] // k.shape[1]
        # Reference-only expansion stays outside timed regions; the kernel
        # always receives the original physical KV heads.
        kr = k.repeat_interleave(groups, dim=1) if groups != 1 else k
        vr = v.repeat_interleave(groups, dim=1) if groups != 1 else v
        mask = attention_mask(args.q_len, args.kv_len, causal=test_spec['causal'],
                              window=test_spec['window'], device=q.device)
        def reference():
            return torch.nn.functional.scaled_dot_product_attention(
                q, kr, vr, attn_mask=mask, dropout_p=0.0,
                is_causal=False)
        with Launcher(metadata).launch_binary(args.binary, **values) as launch:
            # Check the first launch too, before repeated launches could hide
            # missing stores by leaving values from a previous invocation.
            launch()
            torch.cuda.current_stream().synchronize()
            first_passed = bool(torch.allclose(out.float(), reference().float(),
                                               atol=args.atol, rtol=args.rtol))
            baseline, baseline_ms, kernel_ms = benchmark_attention(
                reference, launch, warmup=args.warmup, repeat=args.repeat)
        actual, expected = out.float(), baseline.float()
        difference = (actual - expected).abs()
        passed = first_passed and bool(torch.allclose(actual, expected, atol=args.atol, rtol=args.rtol))
        kernel_stats = timing_summary(kernel_ms)
        sdpa_stats = timing_summary(baseline_ms)
        report.update(passed=passed, first_launch_passed=first_passed,
                      max_abs_error=difference.max().item(), mean_abs_error=difference.mean().item(),
                      mismatch_count=(~torch.isclose(actual, expected, atol=args.atol, rtol=args.rtol)).sum().item(),
                      atol=args.atol, rtol=args.rtol, seed=args.seed,
                      warmup=args.warmup, repeat=args.repeat,
                      kernel_median_ms=kernel_stats['median'], sdpa_median_ms=sdpa_stats['median'],
                      acc=sdpa_stats['median'] / kernel_stats['median'] if kernel_stats['median'] > 0 else None,
                      kernel_stats_ms=kernel_stats, sdpa_stats_ms=sdpa_stats,
                      kernel_samples_ms=kernel_ms, sdpa_samples_ms=baseline_ms,
                      device=torch.cuda.get_device_name(args.device), pytorch=str(torch.__version__),
                      hip=torch.version.hip, cuda=torch.version.cuda,
                      metadata_sha256=hashlib.sha256(json.dumps(metadata_data, sort_keys=True).encode()).hexdigest())
        report[binary_type] = str(args.binary.resolve())
        report[binary_type + '_sha256'] = hashlib.sha256(args.binary.read_bytes()).hexdigest()
    for name in ('max_abs_error', 'mean_abs_error'):
        if not math.isfinite(report[name]):
            report[name] = None
    result = args.result or args.binary.with_name('test-result.json')
    result.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(f"{'PASS' if passed else 'FAIL'}: max_abs_error={report['max_abs_error']}; "
          f"{binary_type.upper()}={report['kernel_median_ms']:.6f} ms; SDPA={report['sdpa_median_ms']:.6f} ms")
    print(f'Benchmark: warmup={args.warmup}, repeat={args.repeat}, alternating order')
    for name, stats in ((binary_type.upper(), kernel_stats), ('PyTorch SDPA', sdpa_stats)):
        print(f"{name} (ms): min={stats['min']:.6f}, median={stats['median']:.6f}, "
              f"p90={stats['p90']:.6f}, max={stats['max']:.6f}")
    if report['acc'] is None:
        print('acc=unavailable (kernel median is zero)')
    else:
        print(f"acc={report['acc']:.6f}x (SDPA median / {binary_type.upper()} median)")
    print(f'Report: {result.resolve()}')
    if not passed:
        raise RuntimeError(f'Attention differs from SDPA; see {result}')
    return report
