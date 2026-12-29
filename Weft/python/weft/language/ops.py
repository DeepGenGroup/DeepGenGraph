"""Signatures recognized by the AST compiler, never eager GPU computations."""
import inspect


class Intrinsic:
    def __init__(self, fn):
        self.name = fn.__name__
        self.signature = inspect.signature(fn)
        self.__name__ = fn.__name__
        self.__doc__ = fn.__doc__

    def __call__(self, *args, **kwargs):
        raise RuntimeError(f"fr.{self.name} is only valid inside a @kernel_global AST")


@Intrinsic
def constant(value, dtype): pass
@Intrinsic
def zeros(shape, dtype): pass
@Intrinsic
def full(shape, value, dtype): pass
@Intrinsic
def cast(value, dtype): pass
@Intrinsic
def to_register(value):
    """Materialize an immutable register tile at this point in the program."""
    pass
@Intrinsic
def static_range(start, stop=None, step=1, *, pipeline_hint=None):
    """Compile-time unrolled loop; all bounds must be Python integers."""
    pass
@Intrinsic
def add(lhs, rhs): pass
@Intrinsic
def sub(lhs, rhs): pass
@Intrinsic
def mul(lhs, rhs): pass
@Intrinsic
def div(lhs, rhs): pass
@Intrinsic
def max(lhs, rhs): pass
@Intrinsic
def min(lhs, rhs): pass
@Intrinsic
def umin(lhs, rhs):
    """Unsigned index minimum (arith.minui)."""
    pass
@Intrinsic
def udiv(lhs, rhs):
    """Unsigned index division (arith.divui)."""
    pass
@Intrinsic
def in_bounds(value, limit):
    """Clamp an index into [0, limit - 1] via unsigned min so bounds proofs hold."""
    pass
@Intrinsic
def select(condition, then, else_):
    """Branchless scalar selection (arith.select), preserving workgroup uniformity."""
    pass
@Intrinsic
def exp2(value): pass
@Intrinsic
def log2(value): pass
@Intrinsic
def rsqrt(value): pass
@Intrinsic
def load_u32(source):
    """Load a single device-resident unsigned 32-bit word as an index."""
    pass
@Intrinsic
def dropout_scale(seed, offset, p, inv_keep):
    """Return 1 when disabled or a 4-way Philox4x32-10 dropout scale for one scalar offset."""
    pass
@Intrinsic
def reduce(value, *, axis, kind): pass
@Intrinsic
def gemm(lhs, rhs, accumulator, *, transA=False, transB=False): pass
@Intrinsic
def matmul(lhs, rhs, *, acc_dtype=None): pass
@Intrinsic
def online_softmax(scores, prev_sum, prev_max, prev_acc, *, axis=1, exp_mode="exp2-v1"): pass
@Intrinsic
def mem_mask(*, starts, limits, shape): pass
@Intrinsic
def mask(*, starts, sizes, dtype, body): pass
@Intrinsic
def load(source, *, starts, shape, mask=None, other=None): pass
@Intrinsic
def store(destination, value, *, starts, mask=None): pass
@Intrinsic
def alloc_buffer(buffer_type, *, alignment=16): pass
@Intrinsic
def PipelinedFor(start, stop=None, step=1, *, num_stages=None, pipeline_hint=None, attrs=None):
    """Unroll fixed trips or emit an affine loop. num_stages requests pipelining."""
    pass
@Intrinsic
def affine_for(lower, upper, *, step=1, iter_args=(), attrs=None):
    """Attach explicit compile-time loop attributes with attrs={name: value}."""
    pass
@Intrinsic
def yield_(*values): pass
@Intrinsic
def minimum(*values): pass
@Intrinsic
def maximum(*values): pass
@Intrinsic
def if_value(condition, then, else_): pass
@Intrinsic
def ule(lhs, rhs): pass
@Intrinsic
def ult(lhs, rhs): pass
@Intrinsic
def uge(lhs, rhs): pass
@Intrinsic
def ugt(lhs, rhs): pass
@Intrinsic
def _BlockIdx(): pass
@Intrinsic
def _ThreadIdx(): pass
@Intrinsic
def _BlockDim(): pass
@Intrinsic
def _GridDim(): pass
