"""HIP and CUDA module launch and attention helpers.

Torch and libamdhip64 are loaded lazily; importing the DSL stays CPU-only.
"""
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
import ctypes
from pathlib import Path
import struct

from .language.types import BufferType
from .metadata import KernelMetadata, evaluate


def _torch():
    import torch
    return torch


def require_hip():
    torch = _torch()
    if torch.version.hip is None or not torch.cuda.is_available():
        raise RuntimeError("Kernel launch requires ROCm/HIP PyTorch and an available AMD GPU; "
                           "use --stage llvm to compile without a GPU")
    return torch


def require_cuda():
    torch = _torch()
    if torch.version.cuda is None or torch.version.hip is not None or not torch.cuda.is_available():
        raise RuntimeError("Kernel launch requires CUDA PyTorch and an available NVIDIA GPU; "
                           "use --stage llvm to compile without a GPU")
    return torch


def _is_cuda_runtime(torch):
    version = getattr(torch, "version", None)
    return (version is not None and getattr(version, "cuda", None) is not None
            and getattr(version, "hip", None) is None)


def require_gpu():
    torch = _torch()
    if _is_cuda_runtime(torch):
        return require_cuda()
    return require_hip()


def hip_available():
    """Probe optional runtime dependencies without preventing CPU compilation."""
    try:
        require_hip()
        _HIP()
    except (ImportError, OSError, RuntimeError) as exc:
        return False, str(exc)
    return True, None


def cuda_available():
    """Probe optional NVIDIA CUDA runtime dependencies without preventing CPU compilation."""
    try:
        require_cuda()
        _CUDA()
    except (ImportError, OSError, RuntimeError) as exc:
        return False, str(exc)
    return True, None


def _scalar(value, dtype, name):
    abi = {"index": ctypes.c_int64, "i1": ctypes.c_bool,
           "f16": ctypes.c_uint16, "bf16": ctypes.c_uint16,
           "f32": ctypes.c_float, "f64": ctypes.c_double}[dtype]
    if isinstance(value, abi):
        return value
    if dtype == "index":
        if type(value) is not int or not -(2**63) <= value < 2**63:
            raise ValueError(f"{name} must be a signed i64 integer")
    elif dtype == "i1":
        if type(value) is not bool:
            raise TypeError(f"{name} must be a bool")
    else:
        if type(value) not in (int, float):
            raise TypeError(f"{name} must be a numeric scalar")
        if dtype == "f16":
            value = int.from_bytes(struct.pack("<e", value), "little")
        elif dtype == "bf16":
            bits = int.from_bytes(struct.pack("<f", value), "little")
            # Round to nearest even, preserving infinities and NaNs.
            value = ((bits >> 16) | 0x40) if (bits & 0x7fffffff) > 0x7f800000 else (
                (bits + 0x7fff + ((bits >> 16) & 1)) >> 16)
    return abi(value)


class Launcher:
    """A reusable ABI binder built solely from persisted kernel metadata."""
    _session = ContextVar("weft_hip_session", default=None)

    @classmethod
    @contextmanager
    def reuse_modules(cls, device):
        """Keep functions resident for a benchmark on the current device stream."""
        torch = require_gpu()
        with torch.cuda.device(device), ExitStack() as stack:
            stream = torch.cuda.current_stream()
            functions = {}
            token = cls._session.set((device, stream.cuda_stream, stack, functions))
            try:
                yield
            finally:
                cls._session.reset(token)
                functions.clear()
                stream.synchronize()

    @staticmethod
    def _load_function(stack, path, kernel_name, *, use_cuda=False):
        if use_cuda:
            cuda = _CUDA()
            module, function = ctypes.c_void_p(), ctypes.c_void_p()
            cuda.module_load(ctypes.byref(module), str(path).encode())

            def unload():
                cuda.module_unload(module)

            stack.callback(unload)
            cuda.module_get_function(ctypes.byref(function), module, kernel_name.encode())
            return cuda, function
        hip = _HIP()
        module, function = ctypes.c_void_p(), ctypes.c_void_p()
        hip.check(hip.lib.hipModuleLoad(ctypes.byref(module), str(path).encode()))

        def unload():
            hip.check(hip.lib.hipModuleUnload(module))

        stack.callback(unload)
        hip.check(hip.lib.hipModuleGetFunction(ctypes.byref(function), module, kernel_name.encode()))
        return hip, function

    def __init__(self, metadata):
        self.metadata = metadata

    def bind(self, *args, **kwargs):
        names = [arg.name for arg in self.metadata.arguments]
        if len(args) > len(names):
            raise TypeError("too many kernel arguments")
        values = dict(zip(names, args))
        for name, value in kwargs.items():
            if name not in names or name in values:
                raise TypeError(f"unknown or duplicate kernel argument: {name}")
            values[name] = value
        missing = set(names) - values.keys()
        if missing:
            raise TypeError(f"missing kernel arguments: {', '.join(sorted(missing))}")
        bound = {}
        for arg in self.metadata.arguments:
            if not isinstance(arg.type, BufferType):
                bound[arg.name] = _scalar(values[arg.name], arg.type.name, arg.name)
        dimensions = {name: bound[name].value for name in self.metadata.symbols}
        config = self.metadata.launch_config(**dimensions)
        tensors = [arg for arg in self.metadata.arguments if isinstance(arg.type, BufferType)]
        torch = _torch() if tensors else None
        device = None
        for arg in tensors:
            typ, tensor = arg.type, values[arg.name]
            if typ.space != 1:
                raise ValueError("HIP kernel parameters must use global buffers")
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"{arg.name} must be a torch.Tensor")
            expected_dtype = getattr(torch, {"i32": "int32", "f16": "float16", "bf16": "bfloat16",
                                             "f32": "float32", "f64": "float64"}[typ.dtype.name])
            if tensor.dtype != expected_dtype or not tensor.is_cuda:
                raise ValueError(f"{arg.name} requires a GPU {typ.dtype} buffer")
            if device is not None and tensor.device != device:
                raise ValueError("All tensor kernel arguments must be on the same device")
            device = tensor.device
            # data_ptr includes storage_offset, even for a contiguous slice.
            if typ.alignment is not None and tensor.data_ptr() % typ.alignment:
                raise ValueError(f"{arg.name} requires {typ.alignment}-byte pointer alignment")
            shape = tuple(evaluate(x, dimensions) for x in typ.shape)
            strides = tuple(evaluate(x, dimensions) for x in typ.physical_strides)
            if any(x < 0 for x in strides):
                raise ValueError(f"{arg.name}: negative buffer strides are unsupported")
            # Accept a matching logical view or dense physical storage ordered
            # by declared strides (e.g. logical BHDS K with physical BHSD).
            logical = tuple(tensor.shape) == shape and all(
                size == 1 or actual == expected
                for size, actual, expected in zip(shape, tensor.stride(), strides))
            order = sorted(range(len(shape)), key=lambda i: (-strides[i], i))
            physical_shape = tuple(shape[i] for i in order)
            dense, size = True, 1
            for i in reversed(order):
                dense &= shape[i] == 1 or strides[i] == size
                size *= shape[i]
            physical = dense and tensor.is_contiguous() and tuple(tensor.shape) == physical_shape
            if not (logical or physical):
                raise ValueError(f"{arg.name} shape/strides do not match metadata")
            span = 1 + sum((extent - 1) * stride for extent, stride in zip(shape, strides))
            available = tensor.untyped_storage().nbytes() - tensor.storage_offset() * tensor.element_size()
            if span * tensor.element_size() > available:
                raise ValueError(f"{arg.name} buffer is smaller than its declared layout")
            bound[arg.name] = tensor
        return [bound[name] for name in names], config

    def launch_binary(self, binary, *args, **kwargs):
        arguments, config = self.bind(*args, **kwargs)
        options = {"shared_mem_bytes": config["sharedMemBytes"]} if config["sharedMemBytes"] else {}
        return loaded_hsaco(binary, self.metadata.name, arguments,
                            config["gridDims"], config["blockDims"], **options)


def build_launcher(metadata):
    """Build a launch adapter from a Kernel, KernelMetadata, dict or JSON path."""
    from .language.kernel import Kernel
    if isinstance(metadata, Kernel):
        from .compiler import parse_and_get_ast
        metadata = parse_and_get_ast(metadata).metadata
    if isinstance(metadata, (str, Path)):
        metadata = KernelMetadata.read(metadata)
    elif isinstance(metadata, dict):
        metadata = KernelMetadata.from_dict(metadata)
    if not isinstance(metadata, KernelMetadata):
        raise TypeError("build_launcher requires a Kernel or kernel metadata")
    return Launcher(metadata)


def launch_binary(binary, metadata, *args, **kwargs):
    """Load a known binary using its sidecar metadata; yield a launch closure.

    The caller controls the optional environment check with hip_available().
    Calling this explicitly requires a working HIP runtime.
    """
    return build_launcher(metadata).launch_binary(binary, *args, **kwargs)


class _HIP:
    def __init__(self):
        self.lib = ctypes.CDLL("libamdhip64.so")
        pointer = ctypes.c_void_p
        signatures = {
            "hipModuleLoad": [ctypes.POINTER(pointer), ctypes.c_char_p],
            "hipModuleGetFunction": [ctypes.POINTER(pointer), pointer, ctypes.c_char_p],
            "hipModuleUnload": [pointer],
            "hipModuleLaunchKernel": [pointer, *([ctypes.c_uint] * 7), pointer,
                                      ctypes.POINTER(pointer), ctypes.POINTER(pointer)],
            "hipGetErrorString": [ctypes.c_int],
        }
        for name, signature in signatures.items():
            function = getattr(self.lib, name)
            function.argtypes = signature
            function.restype = ctypes.c_char_p if name == "hipGetErrorString" else ctypes.c_int

    def check(self, code):
        if code:
            message = self.lib.hipGetErrorString(code)
            raise RuntimeError(f"HIP error {code}: {message.decode() if message else 'unknown'}")

    def module_load(self, module_ptr, path_bytes):
        self.check(self.lib.hipModuleLoad(module_ptr, path_bytes))

    def module_get_function(self, func_ptr, module, name_bytes):
        self.check(self.lib.hipModuleGetFunction(func_ptr, module, name_bytes))

    def module_unload(self, module):
        self.check(self.lib.hipModuleUnload(module))

    def launch_kernel(self, function, grid, block, shared_mem_bytes, stream_ptr, params):
        self.check(self.lib.hipModuleLaunchKernel(
            function, *grid, *block, shared_mem_bytes, stream_ptr, params, None))


class _CUDA:
    CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
    CUDA_ERROR_NOT_FOUND = 500

    def __init__(self):
        self.lib = ctypes.CDLL("libcuda.so.1")
        pointer = ctypes.c_void_p
        signatures = {
            "cuInit": [ctypes.c_uint],
            "cuModuleLoad": [ctypes.POINTER(pointer), ctypes.c_char_p],
            "cuModuleGetFunction": [ctypes.POINTER(pointer), pointer, ctypes.c_char_p],
            "cuModuleGetGlobal_v2": [ctypes.POINTER(ctypes.c_uint64),
                                     ctypes.POINTER(ctypes.c_size_t), pointer, ctypes.c_char_p],
            "cuMemcpyDtoH_v2": [pointer, ctypes.c_uint64, ctypes.c_size_t],
            "cuFuncGetAttribute": [ctypes.POINTER(ctypes.c_int), ctypes.c_int, pointer],
            "cuFuncSetAttribute": [pointer, ctypes.c_int, ctypes.c_int],
            "cuModuleUnload": [pointer],
            "cuLaunchKernel": [pointer, *([ctypes.c_uint] * 7), pointer,
                               ctypes.POINTER(pointer), ctypes.POINTER(pointer)],
            "cuGetErrorString": [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)],
        }
        for name, signature in signatures.items():
            function = getattr(self.lib, name)
            function.argtypes = signature
            function.restype = ctypes.c_int
        self.check(self.lib.cuInit(0))

    def check(self, code):
        if code:
            msg = ctypes.c_char_p()
            self.lib.cuGetErrorString(code, ctypes.byref(msg))
            text = msg.value.decode() if msg.value else "unknown"
            raise RuntimeError(f"CUDA driver error {code}: {text}")

    def module_load(self, module_ptr, path_bytes):
        self.check(self.lib.cuModuleLoad(module_ptr, path_bytes))

    def _embedded_shared_bytes(self, module):
        # The DSL alone cannot know the final size after scheduling and reuse.
        address, size = ctypes.c_uint64(), ctypes.c_size_t()
        status = self.lib.cuModuleGetGlobal_v2(
            ctypes.byref(address), ctypes.byref(size), module, b"__weft_dynamic_shared_bytes")
        if status == self.CUDA_ERROR_NOT_FOUND:
            return 0  # Static or pre-dynamic-shared-memory cubin.
        self.check(status)
        value = ctypes.c_uint32()
        if size.value != ctypes.sizeof(value):
            raise RuntimeError("Invalid Weft shared memory metadata in cubin")
        self.check(self.lib.cuMemcpyDtoH_v2(ctypes.byref(value), address, size))
        return value.value

    def module_get_function(self, func_ptr, module, name_bytes):
        self.check(self.lib.cuModuleGetFunction(func_ptr, module, name_bytes))
        self.dynamic_bytes = self._embedded_shared_bytes(module)
        self.configured_bytes = 0

    def configure_shared_memory(self, function, requested):
        if requested and self.dynamic_bytes and requested != self.dynamic_bytes:
            raise ValueError(f"Shared memory mismatch: metadata={requested}, cubin={self.dynamic_bytes}")
        count = requested or self.dynamic_bytes
        if count > self.configured_bytes:
            attr = self.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
            limit = ctypes.c_int()
            self.check(self.lib.cuFuncGetAttribute(ctypes.byref(limit), attr, function))
            if count > limit.value:
                # Opt in to larger allocations before launching, outside the timed loop.
                if count > 0x7fffffff:
                    raise ValueError("Dynamic shared memory size exceeds CUDA's signed int range")
                try:
                    self.check(self.lib.cuFuncSetAttribute(function, attr, count))
                except RuntimeError as exc:
                    raise RuntimeError(f"Cannot opt in to {count} dynamic shared bytes per block: {exc}") from exc
            self.configured_bytes = max(count, limit.value)
        return count

    def module_unload(self, module):
        self.check(self.lib.cuModuleUnload(module))

    def launch_kernel(self, function, grid, block, shared_mem_bytes, stream_ptr, params):
        self.check(self.lib.cuLaunchKernel(
            function, *grid, *block, shared_mem_bytes, stream_ptr, params, None))


def _dimensions(value, name):
    value = tuple(value)
    if len(value) != 3 or any(type(x) is not int or not 0 < x <= 0xffffffff for x in value):
        raise ValueError(f"{name} must contain three positive uint32 dimensions")
    return value


@contextmanager
def loaded_hsaco(hsaco_path, kernel_name, kernel_args, grid, block, shared_mem_bytes=0):
    """Yield a launch closure on the tensors' current stream, retaining all args.

    Use only inside this context. Synchronize that stream before module unload,
    including when the caller raises; never unload code still in flight.
    """
    grid, block = _dimensions(grid, "grid"), _dimensions(block, "block")
    if type(shared_mem_bytes) is not int or not 0 <= shared_mem_bytes <= 0xffffffff:
        raise ValueError("shared_mem_bytes must be a nonnegative uint32")
    path = Path(hsaco_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    torch = require_gpu()
    use_cuda = _is_cuda_runtime(torch)
    args = tuple(kernel_args)  # retains the tensors, not just their device pointers
    tensors = [arg for arg in args if isinstance(arg, torch.Tensor)]
    if any(not tensor.is_cuda for tensor in tensors):
        raise ValueError("Tensor kernel arguments must be on GPU")
    device = tensors[0].device if tensors else torch.cuda.current_device()
    if any(tensor.device != device for tensor in tensors):
        raise ValueError("All tensor kernel arguments must be on the same device")
    storage = []
    for arg in args:
        if isinstance(arg, torch.Tensor):
            storage.append(ctypes.c_void_p(arg.data_ptr()))
        elif isinstance(arg, ctypes._SimpleCData):
            storage.append(arg)
        else:
            raise TypeError("Scalar kernel arguments need explicit ctypes ABI types")
    params = (ctypes.c_void_p * len(storage))(
        *(ctypes.cast(ctypes.byref(arg), ctypes.c_void_p) for arg in storage))
    with torch.cuda.device(device), ExitStack() as local:
        stream = torch.cuda.current_stream()
        session = Launcher._session.get()
        if session is not None and session[:2] == (device, stream.cuda_stream):
            _, _, stack, functions = session
            key = (path, kernel_name)
            if key not in functions:
                functions[key] = Launcher._load_function(stack, path, kernel_name, use_cuda=use_cuda)
            backend, function = functions[key]
        else:
            backend, function = Launcher._load_function(local, path, kernel_name, use_cuda=use_cuda)
            local.callback(stream.synchronize)
        if use_cuda:
            shared_mem_bytes = backend.configure_shared_memory(function, shared_mem_bytes)
        alive = True
        try:
            def launch():
                if not alive:
                    raise RuntimeError("Cannot launch an unloaded GPU module")
                # Restore the module's device even if the caller changed it.
                with torch.cuda.device(device):
                    if use_cuda:
                        backend.launch_kernel(
                            function, grid, block, shared_mem_bytes,
                            ctypes.c_void_p(stream.cuda_stream), params)
                    else:
                        backend.check(backend.lib.hipModuleLaunchKernel(
                            function, *grid, *block, shared_mem_bytes,
                            ctypes.c_void_p(stream.cuda_stream), params, None))

            yield launch
        finally:
            alive = False


loaded_cubin = loaded_hsaco


def build_attention_args(q, k, v, out):
    """Q/K/V/O are physical BHSD; K's logical transpose exists only in IR."""
    torch = _torch()
    for name, tensor in zip(("Q", "K", "V", "O"), (q, k, v, out)):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if (tensor.ndim != 4 or tuple(tensor.shape[:2]) != (1, 32) or
                tensor.shape[3] != 128 or tensor.shape[2] <= 0):
            raise ValueError(f"{name} must have shape [1,32,positive_length,128]")
        if tensor.dtype != torch.float16 or not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous FP16 BHSD storage")
        if not tensor.is_cuda or tensor.device != q.device:
            raise ValueError("All attention buffers must be on the same GPU")
    if k.shape != v.shape or q.shape != out.shape:
        raise ValueError("K/V shapes and Q/O shapes must respectively match")
    # Prevent output writes from racing reads through overlapping tensor views.
    out_begin, out_end = out.data_ptr(), out.data_ptr() + out.numel() * out.element_size()
    for tensor in (q, k, v):
        begin = tensor.data_ptr()
        if begin < out_end and out_begin < begin + tensor.numel() * tensor.element_size():
            raise ValueError("Output buffer must not overlap Q, K or V")
    return [q, k, v, out, ctypes.c_int64(q.shape[2]), ctypes.c_int64(k.shape[2])]


def benchmark_attention(baseline_fn, kernel_fn, warmup=10, repeat=50):
    """Alternate paired GPU-event measurements on the current PyTorch stream."""
    if type(warmup) is not int or type(repeat) is not int or warmup < 0 or repeat <= 0:
        raise ValueError("warmup must be nonnegative and repeat must be positive")
    torch = require_gpu()
    stream = torch.cuda.current_stream()
    functions = {"baseline": baseline_fn, "kernel": kernel_fn}
    times = {name: [] for name in functions}
    events = {name: (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
              for name in functions}
    baseline = None
    with torch.inference_mode():
        for pair in events.values():
            for event in pair:
                event.record(stream)
        for _ in range(warmup):
            baseline_fn()
            kernel_fn()
        stream.synchronize()
        for i in range(repeat):
            for name in (("baseline", "kernel") if i % 2 == 0 else ("kernel", "baseline")):
                start, end = events[name]
                start.record(stream)
                result = functions[name]()
                end.record(stream)
                end.synchronize()
                times[name].append(start.elapsed_time(end))
                if name == "baseline":
                    baseline = result
    return baseline, times["baseline"], times["kernel"]
