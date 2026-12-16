"""OR-Tools CP-SAT periodic BlockIR scheduling with exact logical peaks."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction
from math import lcm

from ortools.sat.python import cp_model

try:
    from .block_graph import Graph
except ImportError:
    from block_graph import Graph


@dataclass
class Options:
    vgpr_budget: int = 196
    shm_budget: int = 16384
    register_reserve: int = 0
    weights: tuple[int, int, int] = (5, 5, 1)
    objective_units: str = "normalized"
    issue_mode: str = "single"
    max_stages: int = 2
    ii_min: int = 1
    ii_max: int | None = None
    time_limit: float = 60
    workers: int = 8
    seed: int = 0
    log_search: bool = False

    def validate(self):
        for name in ("vgpr_budget", "shm_budget", "max_stages", "ii_min", "workers"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.register_reserve < 0 or self.time_limit <= 0:
            raise ValueError("reserve must be nonnegative and time limit positive")
        if self.ii_max is not None and self.ii_max < self.ii_min:
            raise ValueError("ii_max must be >= ii_min")
        if len(self.weights) != 3 or any(type(w) is not int or w < 0 for w in self.weights) or not any(self.weights):
            raise ValueError("three nonnegative integer weights, at least one positive, required")
        if self.objective_units not in ("normalized", "raw"):
            raise ValueError("objective_units must be normalized or raw")
        if self.issue_mode not in ("single", "per-kind", "serial"):
            raise ValueError("issue_mode must be single, per-kind or serial")


def objective_coefficients(options):
    r, s, i = options.weights
    terms = (Fraction(r, options.vgpr_budget), Fraction(s, options.shm_budget), Fraction(i))
    if options.objective_units == "raw":
        terms = tuple(map(Fraction, options.weights))
    scale = lcm(*(x.denominator for x in terms))
    return tuple(int(x * scale) for x in terms), scale


def objective_value(options, ii, reg, shm):
    (r, s, i), scale = objective_coefficients(options)
    return Fraction(r * (options.vgpr_budget - reg) + s * (options.shm_budget - shm) + i * ii, scale)


def dependencies(graph):
    return sorted({(v.producer, user, distance) for v in graph.values.values()
                   if v.producer is not None for user, distance in v.users})


def lifetimes(graph, starts, ii):
    """Numeric lifetimes, independently used by the verifier and plotter."""
    result = []
    for v in graph.values.values():
        if v.producer is None or v.amount == 0:
            continue
        producer = graph.ops[v.producer]
        begin = starts[v.producer] + (0 if v.storage == "shm" else producer.duration)
        end = max(starts[u] + graph.ops[u].duration + distance * ii for u, distance in v.users)
        if end <= begin:
            raise ValueError(f"invalid lifetime for {v.name}")
        result.append(dict(name=v.name, storage=v.storage, amount=v.amount, begin=begin, end=end))
    return result


def resource_profile(graph, starts, ii, reserve=0):
    """Sweep a complete steady-state period, including arbitrarily old copies.

    This deliberately does not use solver variables or the solver's stage radius.
    Half-open intervals free dying values before allocating replacements.
    """
    base = reserve + sum(v.amount for v in graph.values.values()
                         if v.producer is None and v.storage == "register")
    profiles = {}
    numeric = lifetimes(graph, starts, ii)
    for storage, invariant in (("register", base), ("shm", 0)):
        events = {0: 0, ii: 0}
        for value in numeric:
            if value["storage"] != storage:
                continue
            begin, end, amount = value["begin"], value["end"], value["amount"]
            # begin+k*II < II and end+k*II > 0.
            low, high = (-end) // ii + 1, (ii - 1 - begin) // ii
            for k in range(low, high + 1):
                left, right = max(0, begin + k * ii), min(ii, end + k * ii)
                events[left] = events.get(left, 0) + amount
                events[right] = events.get(right, 0) - amount
        live, points = invariant, []
        for time, delta in sorted(events.items()):
            live += delta
            if time < ii:
                points.append(dict(time=time, value=live))
        profiles[storage] = dict(peak=max(p["value"] for p in points),
                                 invariant=invariant, points=points)
    return profiles


def verify(graph, starts, ii, options, *, peaks=None):
    """Check all periodic dependencies, issue collisions and resource peaks."""
    options.validate()
    if len(starts) != len(graph.ops) or any(type(x) is not int or x < 0 for x in starts):
        raise ValueError("invalid operation start times")
    if type(ii) is not int or ii < options.ii_min or (options.ii_max is not None and ii > options.ii_max):
        raise ValueError("II outside requested bounds")
    if min(starts) != 0 or max(s + op.duration for s, op in zip(starts, graph.ops)) > options.max_stages * ii:
        raise ValueError("schedule exceeds stage bound or is not normalized")
    for src, dst, distance in dependencies(graph):
        if starts[dst] + distance * ii < starts[src] + graph.ops[src].duration:
            raise ValueError(f"dependency violated: {src} -> {dst}, distance={distance}")
    slots = {}
    for op, start in zip(graph.ops, starts):
        group = op.kind if options.issue_mode == "per-kind" else "all"
        occupancy = op.duration if options.issue_mode == "serial" else 1
        for tick in range(occupancy):
            key = (group, (start + tick) % ii)
            if key in slots:
                raise ValueError(f"periodic issue collision: ops {slots[key]} and {op.id}")
            slots[key] = op.id
    profiles = resource_profile(graph, starts, ii, options.register_reserve)
    actual = (profiles["register"]["peak"], profiles["shm"]["peak"])
    if actual[0] > options.vgpr_budget or actual[1] > options.shm_budget:
        raise ValueError(f"resource budget exceeded: {actual}")
    if peaks is not None and tuple(peaks) != actual:
        raise ValueError(f"reported peaks {peaks} != independently measured peaks {actual}")
    return profiles


def solve(graph: Graph, options: Options | None = None, *, model_path=None):
    options = options or Options()
    options.validate()
    if not graph.ops:
        raise ValueError("empty graph")
    ops, stages = graph.ops, options.max_stages
    upper = options.ii_max or sum(o.duration for o in ops)
    issue_bound = (max(sum(o.kind == kind for o in ops) for kind in ("compute", "io"))
                   if options.issue_mode == "per-kind" else
                   sum(o.duration for o in ops) if options.issue_mode == "serial" else len(ops))
    lower = max(options.ii_min, issue_bound)
    report = dict(schema="weft.block-modulo.schedule", version=1,
                  options=asdict(options), metadata=graph.metadata,
                  issue_lower_bound=issue_bound,
                  optimality_scope=f"logical BlockIR model, max_stages={stages}, II<={upper}")
    if lower > upper:
        return dict(report, status="INFEASIBLE", reason="II upper bound below issue lower bound")
    model = cp_model.CpModel()
    ii = model.new_int_var(lower, upper, "II")
    horizon = stages * upper
    starts = [model.new_int_var(0, horizon, f"start_{o.id}") for o in ops]
    ends = [s + o.duration for s, o in zip(starts, ops)]
    model.add_min_equality(0, starts)
    for end in ends:
        model.add(end <= stages * ii)
    for src, dst, distance in dependencies(graph):
        model.add(starts[dst] + distance * ii >= ends[src])

    # s(op,i)=start(op)+i*II. These copies cover every collision phase in [0,II).
    # Outside the central period they are subsets of the same infinite schedule.
    copies = range(-stages - 1, 2)
    groups = {}
    for op in ops:
        group = op.kind if options.issue_mode == "per-kind" else "all"
        occupancy = op.duration if options.issue_mode == "serial" else 1
        for k in copies:
            begin = model.new_int_var(-(stages + 1) * upper, horizon + upper,
                                      f"issue_{op.id}_{k}")
            model.add(begin == starts[op.id] + k * ii)
            interval = model.new_fixed_size_interval_var(begin, occupancy, f"issue_interval_{op.id}_{k}")
            groups.setdefault(group, []).append(interval)
    for intervals in groups.values():
        model.add_no_overlap(intervals)

    specs = {"register": [], "shm": []}
    for v in graph.values.values():
        if v.producer is None or not v.amount:
            continue
        begin = model.new_int_var(0, horizon, f"born_{v.name}")
        end = model.new_int_var(0, (stages + 1) * upper, f"dead_{v.name}")
        model.add(begin == (starts[v.producer] if v.storage == "shm" else ends[v.producer]))
        model.add_max_equality(end, [ends[u] + distance * ii for u, distance in v.users])
        size = model.new_int_var(1, (stages + 1) * upper, f"life_{v.name}")
        model.add(size == end - begin)
        for k in copies:
            left = model.new_int_var(-(stages + 1) * upper, (stages + 1) * upper, f"left_{v.name}_{k}")
            right = model.new_int_var(-(stages + 1) * upper, (stages + 2) * upper, f"right_{v.name}_{k}")
            model.add(left == begin + k * ii)
            model.add(right == end + k * ii)
            interval = model.new_interval_var(left, size, right, f"live_{v.name}_{k}")
            specs[v.storage].append((left, right, interval, v.amount))

    peaks = {}
    invariant = options.register_reserve + sum(v.amount for v in graph.values.values()
                                               if v.producer is None and v.storage == "register")
    for storage, budget, base in (("register", options.vgpr_budget, invariant),
                                  ("shm", options.shm_budget, 0)):
        if base > budget:
            return dict(report, status="INFEASIBLE", reason=f"{storage} invariants exceed budget")
        peak = model.new_int_var(base, budget, f"{storage}_peak")
        witness = model.new_int_var(0, upper - 1, f"{storage}_peak_time")
        model.add(witness < ii)
        intervals, demands, live_demands = [], [], []
        for j, (begin, end, interval, amount) in enumerate(specs[storage]):
            intervals.append(interval)
            demands.append(amount)
            before = model.new_bool_var(f"{storage}_born_{j}")
            after = model.new_bool_var(f"{storage}_not_dead_{j}")
            active = model.new_bool_var(f"{storage}_at_peak_{j}")
            model.add(begin <= witness).only_enforce_if(before)
            model.add(begin > witness).only_enforce_if(before.Not())
            model.add(end > witness).only_enforce_if(after)
            model.add(end <= witness).only_enforce_if(after.Not())
            model.add_bool_and([before, after]).only_enforce_if(active)
            model.add_bool_or([before.Not(), after.Not()]).only_enforce_if(active.Not())
            live_demands.append(active * amount)
        # Capacity enforces peak >= every actual load. Witness enforces equality
        # to a reachable load, so the optimizer cannot inflate an unused bound.
        model.add_cumulative(intervals, demands, peak - base)
        model.add(peak == base + sum(live_demands))
        peaks[storage] = peak

    (reg_weight, shm_weight, ii_weight), scale = objective_coefficients(options)
    objective = (reg_weight * (options.vgpr_budget - peaks["register"])
                 + shm_weight * (options.shm_budget - peaks["shm"]) + ii_weight * ii)
    model.minimize(objective)
    # A serial source-order hint is inexpensive and often feasible. Verify it
    # before use; it never becomes a constraint on the optimized order.
    serial, cursor = [], 0
    for op in ops:
        serial.append(cursor)
        cursor += op.duration
    if lower <= cursor <= upper:
        try:
            initial = verify(graph, serial, cursor, options)
        except ValueError:
            pass
        else:
            model.add_hint(ii, cursor)
            for var, value in zip(starts, serial):
                model.add_hint(var, value)
            for storage, var in peaks.items():
                model.add_hint(var, initial[storage]["peak"])
    if model_path is not None:
        model.export_to_file(str(model_path))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = options.time_limit
    solver.parameters.num_search_workers = options.workers
    solver.parameters.random_seed = options.seed
    solver.parameters.log_search_progress = options.log_search
    status = solver.solve(model)
    report.update(status=solver.status_name(status), wall_time_seconds=solver.wall_time,
                  objective_scale=scale, objective_bound=solver.best_objective_bound / scale,
                  solver_response=solver.response_stats())
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return report
    period = solver.value(ii)
    times = [solver.value(s) for s in starts]
    reg, shm = solver.value(peaks["register"]), solver.value(peaks["shm"])
    profiles = verify(graph, times, period, options, peaks=(reg, shm))
    score = objective_value(options, period, reg, shm)
    report.update(II=period, register_peak=reg, shm_peak_bytes=shm,
                  objective=float(score), objective_exact=str(score),
                  verified=True, profiles=profiles,
                  makespan_two_iterations=max(t + op.duration for t, op in zip(times, ops)) + period,
                  operations=[dict(id=op.id, name=op.name, kind=op.kind, opcode=op.opcode,
                                   unroll=op.unroll, line=op.line, duration=op.duration,
                                   start=times[op.id], end=times[op.id] + op.duration,
                                   stage=times[op.id] // period, phase=times[op.id] % period,
                                   labels=[op.label(0), op.label(1)]) for op in ops])
    return report
