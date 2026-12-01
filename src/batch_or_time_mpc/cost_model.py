"""Latency model for the serial, scan, and segmented Riccati candidates.

Stage probes are measured independently. Their sum estimates warm resident-input
solve latency; compiler fusion, memory layout and occupancy can change the result.
"""

from dataclasses import dataclass
from math import ceil
import re

import numpy as np
from scipy.optimize import lsq_linear


SERIAL = ("mpx_serial", "serial_unroll4")
SCAN = ("mpx_scan", "scan_solve")
SEGMENTED = re.compile(r"seg_(scan|serial)_L([1-9]\d*)")
PROBES = (
    "serial_backward", "serial_forward", "unroll4_backward", "unroll4_forward",
    "scan_prepare", "scan_backward", "scan_solve_backward", "scan_gains",
    "scan_forward_prepare", "scan_forward_merge", "scan_forward_finish",
    "seg_prepare", "seg_merge", "seg_value", "seg_riccati", "seg_rollout",
)


def supported(solver):
    return solver in SERIAL or solver in SCAN or SEGMENTED.fullmatch(solver) is not None


def segment_length(solver, horizon):
    match = SEGMENTED.fullmatch(solver)
    return min(horizon, int(match[2])) if match else None


def family(solver):
    match = SEGMENTED.fullmatch(solver)
    return f"seg_{match[1]}" if match else solver


def scan_widths(length):
    """Number of pair applications at each JAX associative-scan level."""
    if length < 2:
        return ()
    shrink = length // 2
    expand = (length - 1) // 2
    return (shrink, *scan_widths(shrink), *((expand,) if expand else ()))


def required_width(batch, horizon, solver):
    if solver in SERIAL:
        return batch
    if solver in SCAN:
        return batch * max((horizon, *scan_widths(horizon + 1)))
    length = segment_length(solver, horizon)
    if length is None:
        raise ValueError(f"unmodelled solver {solver!r}")
    segments = ceil(horizon / length)
    return batch * segments * (length if segments > 1 else 1)


@dataclass
class CostModel:
    profile: dict
    extrapolate: bool = False

    def __post_init__(self):
        self.dispatch = float(self.profile["jax_call_overhead"]["jit_identity"]["median_ms"])
        rows = sorted(self.profile["stages"], key=lambda row: row["width"])
        widths = [row["width"] for row in rows]
        if not widths or widths[0] <= 0 or len(widths) != len(set(widths)):
            raise ValueError("microbenchmark widths must be distinct positive numbers")
        if not np.isfinite(self.dispatch) or self.dispatch <= 0:
            raise ValueError("invalid dispatch measurement")
        self.min_width, self.max_width = widths[0], widths[-1]
        self.widths = np.log(widths)
        self.timings = {op: np.array([row["ops"][op]["median_ms"] for row in rows]) for op in PROBES}
        if any(not np.isfinite(x).all() or np.any(x <= 0) for x in self.timings.values()):
            raise ValueError("invalid microbenchmark stage measurement")

    def _cost(self, op, width):
        if width > self.max_width and self.extrapolate:
            net = max(float(self.timings[op][-1]) - self.dispatch, 0.0)
            return net * width / self.max_width
        if not self.min_width <= width <= self.max_width:
            raise ValueError(f"width {width} outside calibration [{self.min_width}, {self.max_width}]")
        stage_ms = np.interp(np.log(width), self.widths, self.timings[op])
        return max(float(stage_ms) - self.dispatch, 0.0)

    def components(self, batch, horizon, solver):
        """Return [one call, backward phases, rollout phases], in milliseconds."""
        if min(batch, horizon) < 1:
            raise ValueError("batch and horizon must be positive")
        cost = self._cost

        def scan(op, length):
            return sum(cost(op, batch * width) for width in scan_widths(length))

        if solver in SERIAL:
            groups, rest = divmod(horizon, 4) if solver == "serial_unroll4" else (0, horizon)
            backward = rest * cost("serial_backward", batch)
            forward = rest * cost("serial_forward", batch)
            if groups:
                backward += groups * cost("unroll4_backward", batch)
                forward += groups * cost("unroll4_forward", batch)
        elif solver in SCAN:
            width = batch * horizon
            merge = "scan_solve_backward" if solver == "scan_solve" else "scan_backward"
            backward = cost("scan_prepare", width) + scan(merge, horizon + 1) + cost("scan_gains", width)
            forward = (
                cost("scan_forward_prepare", width)
                + scan("scan_forward_merge", horizon)
                + cost("scan_forward_finish", width)
            )
        else:
            length = segment_length(solver, horizon)
            if length is None:
                raise ValueError(f"unmodelled solver {solver!r}")
            segments = ceil(horizon / length)
            backward = length * cost("seg_riccati", batch * segments)
            if segments == 1:
                forward = length * cost("serial_forward", batch)
            else:
                inner = batch * (segments - 1)
                padded = batch * segments * length
                backward += cost("seg_prepare", inner * length)
                backward += (length - 1) * cost("seg_merge", inner)
                forward = (
                    cost("scan_forward_prepare", padded)
                    + length * cost("scan_forward_merge", inner)
                    + length * cost("seg_rollout", batch * segments)
                )
                if family(solver) == "seg_scan":
                    backward += scan("seg_merge", segments)
                    forward += scan("scan_forward_merge", segments - 1)
                    forward += cost("scan_forward_finish", inner)
                else:
                    backward += (segments - 1) * cost("seg_value", batch)
                    forward += (segments - 1) * cost("serial_forward", batch)
        return np.array([self.dispatch, backward, forward])


def fit_weights(rows, penalty=0.25):
    """Fit bounded relative-error corrections using development labels only."""
    if len(rows) < 3:
        return np.ones(3)
    design = np.vstack([np.asarray(rows), (penalty ** 0.5) * np.eye(3)])
    target = np.r_[np.ones(len(rows)), np.full(3, penalty ** 0.5)]
    return lsq_linear(design, target, bounds=(0.05, 20.0)).x
