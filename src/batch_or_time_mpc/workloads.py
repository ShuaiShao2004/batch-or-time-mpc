"""Problem pools, scenario splits, batch tiling and cached CPU references.

A pool is a directory of LQ `.npz` files that share N, n and m. Each file's metadata carries a
`scenario` id; scenarios are the independent units for splits and resampling. References are
computed once per (pool, precision) on the precision-cast canonical inputs and cached beside the
pool together with the input hashes they belong to.
"""

import hashlib
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .lq import LQProblem, canonicalize, load
from .reference import structured_reference


def pool_files(pool: Path) -> list[Path]:
    files = sorted(pool.glob("*.npz"))
    return [path for path in files if not path.name.startswith("reference-")]


def load_pool(pool: Path, scenarios: set[str] | None = None):
    """Return (canonical FP64 problems, metadata) for a pool, optionally limited to scenarios."""
    problems, metas = [], []
    for path in pool_files(pool):
        problem, meta = load(path)
        meta = {"file": path.name, **meta}
        if scenarios is not None and str(meta.get("scenario")) not in scenarios:
            continue
        problems.append(canonicalize(LQProblem(*(np.asarray(a, np.float64) for a in problem))))
        metas.append(meta)
    if not problems:
        raise ValueError(f"no problems in {pool} for the requested scenarios")
    if len({p.B.shape for p in problems}) != 1:
        raise ValueError(f"{pool} mixes problem shapes")
    return problems, metas


def cast(problem: LQProblem, dtype) -> LQProblem:
    return LQProblem(*(np.asarray(a, dtype=dtype) for a in problem))


def problem_hash(problem: LQProblem) -> str:
    digest = hashlib.sha256()
    for array in problem:
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def _reference(problem):
    x, u, _, info = structured_reference(problem)
    return x, u, info["residual_inf_norms"][-1]


def references(pool: Path, problems, metas, dtype, workers: int = 8):
    """Cached references for the dtype-cast problems of a pool: list of (X, U)."""
    dtype = np.dtype(dtype)
    cast_problems = [cast(p, dtype) for p in problems]
    hashes = [problem_hash(p) for p in cast_problems]
    cache = pool / f"reference-{dtype.name}.npz"
    stored = {}
    if cache.exists():
        with np.load(cache, allow_pickle=False) as archive:
            keys = json.loads(archive["hashes"].item())
            stored = {key: (archive["X"][i], archive["U"][i]) for i, key in enumerate(keys)}
    missing = [i for i, key in enumerate(hashes) if key not in stored]
    if missing:
        # spawn, not fork: the parent may already hold JAX's threads.
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(workers, mp_context=context) as pool_executor:
            for i, (x, u, _) in zip(missing, pool_executor.map(_reference, [cast_problems[i] for i in missing])):
                stored[hashes[i]] = (x, u)
        keys = sorted(stored)
        tmp = cache.with_suffix(".tmp.npz")
        np.savez(tmp, hashes=json.dumps(keys), X=np.stack([stored[k][0] for k in keys]),
                 U=np.stack([stored[k][1] for k in keys]))
        tmp.replace(cache)
    return [stored[key] for key in hashes], hashes


def batch_indices(pool_size: int, B: int, seed: int) -> np.ndarray:
    """Seeded permutation of the pool tiled cyclically to length B. Batches for increasing B are
    prefixes of one another, so a larger batch adds problems without changing earlier ones."""
    order = np.random.default_rng(seed).permutation(pool_size)
    return order[np.arange(B) % pool_size]


def load_splits(path: Path) -> dict:
    return json.loads(path.read_text()) if path.suffix == ".json" else _toml(path)


def _toml(path: Path) -> dict:
    import tomllib
    return tomllib.loads(path.read_text())
