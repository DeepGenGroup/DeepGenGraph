import argparse
import ctypes
import hashlib
import json
import math
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

# For dynamic causal/noncausal attention (physical BHSD Q/K/V, FP16):
# python launchKernel_ds.py --hsaco kernel_causal_dynshape.hsaco --q-len 4100 --kv-len 4100
# ABI: Q_ptr, K_ptr, V_ptr, O_ptr, int64_t qLen, int64_t kvLen.
# ============================================================
# HIP Runtime
# ============================================================

hip = None

hipError_t = ctypes.c_int
hipModule_t = ctypes.c_void_p
hipFunction_t = ctypes.c_void_p
hipStream_t = ctypes.c_void_p


def initialize_hip():
    """Load HIP only when launching; CPU hosts can still inspect arguments."""
    global hip
    if hip is not None:
        return
    hip = ctypes.CDLL("libamdhip64.so")
    # hipModuleLoad
    hip.hipModuleLoad.argtypes = [
        ctypes.POINTER(hipModule_t),
        ctypes.c_char_p,
    ]
    hip.hipModuleLoad.restype = hipError_t


    # hipModuleGetFunction
    hip.hipModuleGetFunction.argtypes = [
        ctypes.POINTER(hipFunction_t),
        hipModule_t,
        ctypes.c_char_p,
    ]
    hip.hipModuleGetFunction.restype = hipError_t


    # hipModuleLaunchKernel
    hip.hipModuleLaunchKernel.argtypes = [
        hipFunction_t,
        ctypes.c_uint,  # gridDimX
        ctypes.c_uint,  # gridDimY
        ctypes.c_uint,  # gridDimZ
        ctypes.c_uint,  # blockDimX
        ctypes.c_uint,  # blockDimY
        ctypes.c_uint,  # blockDimZ
        ctypes.c_uint,  # sharedMemBytes
        hipStream_t,    # stream
        ctypes.POINTER(ctypes.c_void_p),  # kernelParams
        ctypes.POINTER(ctypes.c_void_p),  # extra
    ]
    hip.hipModuleLaunchKernel.restype = hipError_t


    # hipModuleUnload
    hip.hipModuleUnload.argtypes = [
        hipModule_t,
    ]
    hip.hipModuleUnload.restype = hipError_t


    # hipDeviceSynchronize
    hip.hipDeviceSynchronize.argtypes = []
    hip.hipDeviceSynchronize.restype = hipError_t


    # hipGetErrorString
    hip.hipGetErrorString.argtypes = [
        hipError_t,
    ]
    hip.hipGetErrorString.restype = ctypes.c_char_p


# ============================================================
# HIP error checking
# ============================================================

def hip_check(err):
    if err != 0:
        msg = hip.hipGetErrorString(err)
        if msg:
            msg = msg.decode()
        raise RuntimeError( "HIP error {}: {}".format(err,msg ))


# ============================================================
# Parse X,Y,Z
# ============================================================

def parse_xyz(value):
    return parse_dimensions(value, 3)


def parse_dimensions(value, count):
    try:
        values = tuple(int(x) for x in value.split(","))
    except ValueError:
        values = ()
    if len(values) != count or any(x <= 0 for x in values):
        raise argparse.ArgumentTypeError(
            f"Expected {count} comma-separated positive integers"
        )
    return values


# ============================================================
# Launch HSACO
# ============================================================

@contextmanager
def loaded_hsaco(
    hsaco_path,
    kernel_name,
    kernel_args,
    grid,
    block,
    shared_mem_bytes=0,
):
    """Keep the module and argument storage alive across repeated launches."""
    initialize_hip()
    torch.cuda.init()
    stream = torch.cuda.current_stream()
    module = hipModule_t()
    # --------------------------------------------------------
    # Load HSACO
    # --------------------------------------------------------
    hip_check(hip.hipModuleLoad(ctypes.byref(module),hsaco_path.encode()))
    try:
        # ----------------------------------------------------
        # Find kernel
        # ----------------------------------------------------
        func = hipFunction_t()
        hip_check(hip.hipModuleGetFunction(ctypes.byref(func),module,kernel_name.encode()))
        # ----------------------------------------------------
        # Build kernel parameters
        #
        # equivalent C++:
        #
        # void *params[] = {
        #     &arg0,
        #     &arg1,
        #     ...
        # };
        # ----------------------------------------------------

        arg_storage = []
        for arg in kernel_args:
            # torch tensor -> GPU pointer
            if isinstance(arg, torch.Tensor):
                if not arg.is_cuda:
                    raise ValueError("Tensor kernel argument must be on GPU")
                value = ctypes.c_void_p(arg.data_ptr())
            # scalar argument such as:
            #
            # ctypes.c_int32(...)
            # ctypes.c_int64(...)
            # ctypes.c_float(...)
            #
            elif isinstance(arg, ctypes._SimpleCData):
                value = arg
            else:
                raise TypeError("Unsupported kernel argument type: {}".format(type(arg)))
            arg_storage.append(value)

        # kernelParams
        params = (ctypes.c_void_p * len(arg_storage))()

        for i in range(len(arg_storage)):
            params[i] = ctypes.cast(
                ctypes.byref(
                    arg_storage[i]
                ),
                ctypes.c_void_p
            )

        # ----------------------------------------------------
        # Grid / block
        # ----------------------------------------------------
        gx, gy, gz = grid
        bx, by, bz = block
        hip_stream = hipStream_t(stream.cuda_stream)

        def launch():
            hip_check(
                hip.hipModuleLaunchKernel(
                    func,
                    gx,gy,gz,bx,by,bz,
                    shared_mem_bytes,
                    hip_stream,
                    params,
                    None
                )
            )

        yield launch
    finally:
        # No queued launch may outlive its module, including on errors.
        try:
            stream.synchronize()
        finally:
            hip_check(hip.hipModuleUnload(module))


def launch_hsaco(
    hsaco_path,
    kernel_name,
    kernel_args,
    grid,
    block,
    shared_mem_bytes=0,
):
    """Compatibility helper for a single launch; use loaded_hsaco to benchmark."""
    with loaded_hsaco(
        hsaco_path, kernel_name, kernel_args, grid, block, shared_mem_bytes
    ) as launch:
        st = torch.cuda.Event(enable_timing=True)
        et = torch.cuda.Event(enable_timing=True)
        stream = torch.cuda.current_stream()
        torch.cuda.synchronize()
        st.record(stream)
        launch()
        et.record(stream)
        et.synchronize()
        return st.elapsed_time(et)


def benchmark_attention(baseline_fn, kernel_fn, warmup=10, repeat=50):
    """Return the baseline output and per-launch GPU event times in ms."""
    if warmup < 0 or repeat <= 0:
        raise ValueError("warmup must be non-negative and repeat must be positive")

    stream = torch.cuda.current_stream()
    baseline = None
    times = {"baseline": [], "kernel": []}
    functions = {"baseline": baseline_fn, "kernel": kernel_fn}
    # Initialize event resources before recording any samples.
    events = {
        name: (torch.cuda.Event(enable_timing=True),
               torch.cuda.Event(enable_timing=True))
        for name in functions
    }
    with torch.inference_mode():
        for pair in events.values():
            for event in pair:
                event.record(stream)
        for _ in range(warmup):
            baseline = baseline_fn()
            kernel_fn()
        torch.cuda.synchronize()

        for i in range(repeat):
            # Alternate which implementation runs first to reduce order bias.
            order = ("baseline", "kernel") if i % 2 == 0 else ("kernel", "baseline")
            for name in order:
                st, et = events[name]
                st.record(stream)
                result = functions[name]()
                et.record(stream)
                et.synchronize()
                times[name].append(st.elapsed_time(et))
                if name == "baseline":
                    baseline = result

    return baseline, times["baseline"], times["kernel"]


def print_timing_summary(name, samples):
    print(
        "{} (ms): min={:.6f}, median={:.6f}, p90={:.6f}, max={:.6f}".format(
            name, np.min(samples), np.median(samples),
            np.percentile(samples, 90), np.max(samples)
        )
    )

# ============================================================
# Attention baseline
#
# Q: [B,H,Sq,D]
# K: [B,H,Sk,D] (k_layout="bhsd") or [B,H,D,Sk] (k_layout="bhds")
# V: [B,H,Sk,D]
#
# GEMM
#   ->
# scale
#   ->
# causal mask (only when causal=True)
#   ->
# softmax
#   ->
# GEMM
# ============================================================

def attention_baseline(q, k, v, causal=True, k_layout="bhsd"):
    """Naive (non-SDPA) attention reference.

    causal=True : query i attends to keys j <= i (top-left aligned, same
                  semantics as SDPA's is_causal=True).
    causal=False: full attention, no mask is built or applied.
    """
    if k_layout not in ("bhsd", "bhds"):
        raise ValueError("k_layout must be 'bhsd' or 'bhds', got {!r}".format(k_layout))
    D = q.shape[-1]
    Sq = q.shape[-2]
    # GEMM 1 needs K as [B,H,D,Sk]
    k_t = k.transpose(-2, -1) if k_layout == "bhsd" else k
    Sk = k_t.shape[-1]
    if k_t.shape[-2] != D or v.shape[-2] != Sk:
        raise ValueError("shape mismatch: q={}, k={} ({}), v={}".format(
            tuple(q.shape), tuple(k.shape), k_layout, tuple(v.shape)))
    # --------------------------------------------------------
    # GEMM 1
    #
    # [B,H,Sq,D] @ [B,H,D,Sk]
    #
    # ->
    #
    # [B,H,Sq,Sk]
    # --------------------------------------------------------
    score = torch.matmul(q, k_t)
    # --------------------------------------------------------
    # scale
    # --------------------------------------------------------
    scale = 1.0 / math.sqrt(D)
    score = score * scale
    # --------------------------------------------------------
    # causal mask
    #
    # Keep:
    #
    # x - -
    # x x -
    # x x x
    #
    # upper triangular area becomes -inf.
    # Non-causal: skip masking entirely (full attention).
    # --------------------------------------------------------
    if causal:
        mask = torch.ones(Sq, Sk, dtype=torch.bool, device=q.device).triu_(diagonal=1)
        score = score.masked_fill(mask, float("-inf"))

    # --------------------------------------------------------
    # softmax
    #
    # Use fp32 internally.
    # --------------------------------------------------------
    prob = torch.softmax(score,dim=-1,dtype=torch.float32)
    # Convert back to fp16 for GEMM2
    prob = prob.to(torch.float16)
    # --------------------------------------------------------
    # GEMM 2
    #
    # [B,H,S,S] @ [B,H,S,D]
    #
    # ->
    #
    # [B,H,S,D]
    # --------------------------------------------------------
    output = torch.matmul(prob,v)
    return output


def attention_baseline_sdpa(q, k, v, causal=True):
    """PyTorch SDPA baseline for Q/K/V [B,H,S,D].

    PyTorch selects the attention backend for the current device and dtype.
    K must be converted to contiguous [B,H,S,D] before benchmarking.
    """
    return torch.nn.functional.scaled_dot_product_attention(
        q,
        k,
        v,
        dropout_p=0.0,
        is_causal=causal,
    )


def build_attention_args(q, k, v, out):
    """Bind actual tensor sizes to the six-argument dynamic attention ABI."""
    tensors = (q, k, v, out)
    for name, tensor in zip(("Q", "K", "V", "O"), tensors):
        if (tensor.ndim != 4 or tensor.shape[:2] != (1, 32) or
                tensor.shape[3] != 128 or tensor.shape[2] <= 0):
            raise ValueError(f"{name} must have shape [1,32,positive_length,128]")
        if tensor.dtype != torch.float16 or not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous FP16 BHSD storage")
        if tensor.device != q.device:
            raise ValueError("All attention buffers must be on the same device")
    if k.shape != v.shape or q.shape != out.shape:
        raise ValueError("K/V shapes and Q/O shapes must respectively match")
    return [q, k, v, out, ctypes.c_int64(q.shape[2]), ctypes.c_int64(k.shape[2])]


# ============================================================
# Compare
# ============================================================

def compare_results(
    hsaco_output,
    baseline_output,
):

    print("")
    print("========================================")
    print("Correctness")
    print("========================================")

    # Make sure dtypes are identical for comparison
    hsaco_output = hsaco_output.float()
    baseline_output = baseline_output.float()

    # --------------------------------------------------------
    # torch.allclose
    # --------------------------------------------------------

    passed = torch.allclose(
        hsaco_output,
        baseline_output,
        rtol=1e-2,
        atol=1e-2
    )

    print(
        "torch.allclose(atol=1e-2, rtol=1e-2): {}".format(
            passed
        )
    )

    # --------------------------------------------------------
    # Additional error information
    # --------------------------------------------------------

    diff = torch.abs(
        hsaco_output - baseline_output
    )

    max_abs_error = diff.max().item()
    mean_abs_error = diff.mean().item()

    print(
        "max abs error : {}".format(
            max_abs_error
        )
    )

    print(
        "mean abs error: {}".format(
            mean_abs_error
        )
    )

    # --------------------------------------------------------
    # Count mismatched elements using same allclose condition
    #
    # |a-b| <= atol + rtol * |b|
    # --------------------------------------------------------

    mismatch = ~torch.isclose(hsaco_output, baseline_output, atol=1e-2, rtol=1e-2)

    mismatch_count = mismatch.sum().item()
    total_count = mismatch.numel()

    print(
        "mismatch count: {} / {}".format(
            mismatch_count,
            total_count
        )
    )
    if mismatch_count:
        first = tuple(mismatch.nonzero(as_tuple=False)[0].tolist())
        print("first mismatch at {}: HSACO={}, baseline={}".format(
            first, hsaco_output[first].item(), baseline_output[first].item()))

    # --------------------------------------------------------
    # First values
    # --------------------------------------------------------

    print("")
    print("HSACO first 16 values:")

    print(
        hsaco_output.flatten()[:16]
    )

    print("")
    print("Baseline first 16 values:")

    print(
        baseline_output.flatten()[:16]
    )

    print("")

    if passed:
        print("RESULT: PASS")
    else:
        print("RESULT: FAIL")

    print("========================================")

    return passed


# ============================================================
# Main
# ============================================================

def parse_arguments(argv=None):

    parser = argparse.ArgumentParser(
        description="Launch a six-argument dynamic causal/noncausal attention kernel"
    )

    # --------------------------------------------------------
    # HSACO
    # --------------------------------------------------------

    parser.add_argument(
        "--hsaco",
        required=True,
        help="Path to HSACO file"
    )

    parser.add_argument(
        "--kernel",
        help="Kernel symbol name"
    )
    parser.add_argument(
        "--k-layout", choices=("bhsd",),
        help="Physical K layout; this dynamic kernel requires bhsd"
    )

    # --------------------------------------------------------
    # launch configuration
    # --------------------------------------------------------

    parser.add_argument(
        "--grid",
        type=parse_xyz,
        help="Defaults to ceildiv(qLen,128),32,1; an override must match"
    )

    parser.add_argument(
        "--block",
        type=parse_xyz,
        help="Block dimensions; this kernel requires 256,1,1 (default)"
    )

    parser.add_argument(
        "--shared-mem",
        type=int,
        help="Dynamic shared memory bytes"
    )

    parser.add_argument(
        "--device",
        type=int,
        default=0,
        help="GPU device ID"
    )

    parser.add_argument(
        "--warmup", type=int, default=10,
        help="Untimed warmup launches per implementation (default: 10)"
    )
    parser.add_argument(
        "--repeat", type=int, default=50,
        help="Timed samples per implementation (default: 50)"
    )

    parser.add_argument("--config", type=Path, help="Optional JSON launch configuration")
    causal_mode = parser.add_mutually_exclusive_group()
    causal_mode.add_argument("--causal", dest="causal", action="store_true", default=None,
                             help="Use a causal reference (default unless config specifies otherwise)")
    causal_mode.add_argument("--noncausal", "--non-causal", dest="causal", action="store_false",
                             help="Use a noncausal reference; the HSACO must implement noncausal attention")
    parser.add_argument("--shape", type=lambda x: parse_dimensions(x, 4),
                        help="Q shape B,H,Sq,D; default 1,32,4100,128; only Sq is dynamic")
    parser.add_argument("--q-len", "--qLen", dest="q_len", type=int,
                        help="Runtime query length; overrides Sq in --shape")
    parser.add_argument("--kv-len", "--kvLen", dest="kv_len", type=int,
                        help="Runtime K/V length; defaults to qLen")
    parser.add_argument("--json-output", type=Path, help="Write correctness and timing results as JSON")
    parser.add_argument("--seed", type=int, default=0, help="Random input seed, default 0")
    args = parser.parse_args(argv)
    config = {}
    if args.config:
        try:
            config = json.loads(args.config.read_text())
            if not isinstance(config, dict):
                raise ValueError("expected a JSON object")
            for key, count in (("grid", 3), ("block", 3), ("shape", 4)):
                if key not in config:
                    continue
                value = config[key]
                if (not isinstance(value, list) or len(value) != count or
                        any(type(x) is not int or x <= 0 for x in value)):
                    raise ValueError(f"{key} must contain {count} positive integers")
                config[key] = tuple(value)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.error(f"Invalid --config: {exc}")
    explicit_shape = args.shape is not None
    explicit_q_len = args.q_len is not None
    for key, default in (("kernel", "Attn_p2"), ("k_layout", "bhsd"),
                         ("shared_mem", 0), ("shape", (1, 32, 4100, 128)),
                         ("block", (256, 1, 1)), ("causal", True)):
        if getattr(args, key) is None:
            setattr(args, key, config.get(key, default))
    if args.q_len is None:
        args.q_len = args.shape[2] if explicit_shape else config.get("q_len", args.shape[2])
    if args.kv_len is None:
        args.kv_len = config.get("kv_len", args.q_len)
    for name in ("q_len", "kv_len"):
        value = getattr(args, name)
        if type(value) is not int or not 0 < value <= (1 << 63) - 1:
            parser.error(f"{name} must be a positive signed 64-bit integer")
    B, H, _, D = args.shape
    if (B, H, D) != (1, 32, 128):
        parser.error("This dynamic attention ABI fixes B=1, H=32, D=128")
    args.shape = (B, H, args.q_len, D)
    expected_grid = ((args.q_len + 127) // 128, H, B)
    if args.grid is None:
        args.grid = (expected_grid if explicit_q_len or explicit_shape
                     else config.get("grid", expected_grid))
    if args.grid != expected_grid:
        parser.error(f"This qLen requires --grid {','.join(map(str, expected_grid))}")
    if args.block != (256, 1, 1):
        parser.error("This dynamic attention ABI requires --block 256,1,1")
    if args.k_layout != "bhsd":
        parser.error("K's logical BHDS view requires physical BHSD storage: --k-layout bhsd")
    if type(args.causal) is not bool:
        parser.error("causal must be a JSON boolean")
    if type(args.shared_mem) is not int or args.shared_mem < 0:
        parser.error("--shared-mem must be non-negative")
    if not isinstance(args.kernel, str) or not args.kernel:
        parser.error("Invalid kernel name")
    if args.warmup < 0:
        parser.error("--warmup must be non-negative")
    if args.repeat <= 0:
        parser.error("--repeat must be positive")
    return args


def main(argv=None):
    args = parse_arguments(argv)
    if torch.version.hip is None or not torch.cuda.is_available():
        raise RuntimeError("Launching this HSACO requires ROCm/HIP PyTorch and an available AMD GPU")

    # ========================================================
    # Device
    # ========================================================
    torch.cuda.set_device(
        args.device
    )
    torch.cuda.init()
    # ========================================================
    # Attention shape
    #
    # Q/O: [1,32,qLen,128]; K/V: [1,32,kvLen,128], all physical BHSD.
    # ========================================================

    B, H, Sq, D = args.shape
    Sk = args.kv_len

    print("")
    print("========================================")
    print("Configuration")
    print("========================================")

    print(
        "HSACO       : {}".format(
            args.hsaco
        )
    )

    print(
        "Kernel      : {}".format(
            args.kernel
        )
    )

    print(
        "Grid        : {}".format(
            args.grid
        )
    )

    print(
        "Block       : {}".format(
            args.block
        )
    )

    print(
        "Shared mem  : {}".format(
            args.shared_mem
        )
    )

    print(
        "Shape       : B={}, H={}, qLen={}, kvLen={}, D={}".format(
            B,
            H,
            Sq,
            Sk,
            D
        )
    )

    print("========================================")

    # ========================================================
    # Input
    # ========================================================

    print("GPU         : {}".format(torch.cuda.get_device_name(args.device)))
    print("PyTorch     : {} (HIP: {})".format(torch.__version__, torch.version.hip))
    print("Benchmark   : warmup={}, repeat={}, alternating order".format(
        args.warmup, args.repeat
    ))
    print("K layout    : {}".format(args.k_layout))
    print("Causal      : {}".format(args.causal))
    hsaco_sha256 = hashlib.sha256(Path(args.hsaco).read_bytes()).hexdigest()
    print("HSACO SHA256: {}".format(hsaco_sha256))

    torch.manual_seed(args.seed)

    q = torch.randn(B,H,Sq,D,device="cuda",dtype=torch.float16)

    k = torch.randn(B,H,Sk,D,device="cuda",dtype=torch.float16)
    print("K input     : shape={}, stride={}".format(tuple(k.shape), k.stride()))
    v = torch.randn(B,H,Sk,D,device="cuda",dtype=torch.float16)
    out = torch.full((B,H,Sq,D), float("nan"), device="cuda",dtype=torch.float16)

    # ========================================================
    # Baseline
    # ========================================================

    print("")
    print("Benchmarking PyTorch SDPA and HSACO...")
    with loaded_hsaco(
        hsaco_path=args.hsaco,
        kernel_name=args.kernel,
        kernel_args=build_attention_args(q, k, v, out),
        grid=args.grid,
        block=args.block,
        shared_mem_bytes=args.shared_mem
    ) as launch:
        baseline, time_base, time_ours = benchmark_attention(
            lambda: attention_baseline_sdpa(q, k, v, causal=args.causal),
            launch,
            warmup=args.warmup,
            repeat=args.repeat,
        )

    print_timing_summary("HSACO", time_ours)
    print_timing_summary("PyTorch SDPA", time_base)
    time_our_mid = np.median(time_ours)
    time_base_mid = np.median(time_base)
    if time_our_mid > 0:
        print(f"{time_our_mid=}, {time_base_mid=}, speedup={time_base_mid / time_our_mid}x")
    else:
        print("HSACO median is zero; speedup is unavailable.")

    # ========================================================
    # Correctness
    # ========================================================

    passed = compare_results(out,baseline)
    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps({
            "schema_version": 1, "passed": bool(passed),
            "hsaco": str(Path(args.hsaco).resolve()), "kernel": args.kernel,
            "hsaco_sha256": hsaco_sha256,
            "shape": args.shape, "grid": args.grid, "block": args.block,
            "q_len": args.q_len, "kv_len": args.kv_len,
            "kv_shape": (B, H, Sk, D),
            "abi": "Q_ptr,K_ptr,V_ptr,O_ptr,qLen:i64,kvLen:i64",
            "k_layout": args.k_layout, "shared_mem": args.shared_mem,
            "causal": args.causal,
            "seed": args.seed, "warmup": args.warmup, "repeat": args.repeat,
            "device": torch.cuda.get_device_name(args.device),
            "pytorch": torch.__version__, "hip": torch.version.hip,
            "kernel_median_ms": float(time_our_mid),
            "sdpa_median_ms": float(time_base_mid),
            "speedup": float(time_base_mid / time_our_mid) if time_our_mid > 0 else None,
            "kernel_samples_ms": [float(x) for x in time_ours],
            "sdpa_samples_ms": [float(x) for x in time_base],
            "atol": 1e-2, "rtol": 1e-2,
        }, indent=2, allow_nan=False) + "\n")

    # Return non-zero so shell scripts can detect failure
    if not passed:
        raise SystemExit(1)

# ============================================================
# Entry
# ============================================================

if __name__ == "__main__":
    main()
