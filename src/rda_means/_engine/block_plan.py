"""Dense CUDA working-set estimates. This module does not require a GPU."""
from numbers import Integral
from .._auto import ResourceLimitError


def check_rows(rows):
    if isinstance(rows, str) and rows == 'auto':
        return rows
    if isinstance(rows, bool) or not isinstance(rows, Integral) or rows <= 0:
        raise ValueError("gpu_block_rows must be 'auto' or a positive integer")
    return int(rows)


def gpu_budget(cp, free, limit=None):
    """Additional working memory. Respect other users of the default pool."""
    pool = cp.get_default_memory_pool()
    used = int(pool.used_bytes()) if hasattr(pool, 'used_bytes') else 0
    existing = int(pool.get_limit())
    budget = int(free) * 7 // 10
    if limit is not None:
        budget = min(budget, int(limit))
    if existing:
        budget = min(budget, max(0, existing - used))
    return budget, used


def _workspace(d, k, mode):
    # Centers, norms and fixed workspace. Rank includes index/sort/tie scratch.
    base = 24*k*d + 32*k + (16 << 20)
    scratch = 64*k + 32 if mode == 'dense_rank' else 8*k
    return base, scratch


def estimate_bytes(n, d, k, mode='dense_rank'):
    """Unsplit working set with both input precisions cached."""
    n, d, k = map(int, (n, d, k))
    base, scratch = _workspace(d, k, mode)
    return base + 12*n*d + n*scratch


def plan_blocks(n, d, k, budget, rows='auto', mode='dense_rank', *, stream_only=False):
    """Minimize block count within the estimate, preferring reuse on ties."""
    n, d, k, budget = map(int, (n, d, k, budget))
    if min(n, d, k) < 1 or mode not in ('dense', 'dense_rank'):
        raise ValueError('Invalid shape or dense CUDA mode')
    rows = check_rows(rows)
    cap = n if rows == 'auto' else min(rows, n)
    base, scratch = _workspace(d, k, mode)
    plans = []
    for streaming in (False, True):
        if stream_only and not streaming:
            continue
        # Keep float32 and float64 inputs, or transfer one tile at a time.
        fixed = base if streaming else base + 12*n*d
        per_row = scratch + (8*d if streaming else 0)
        size = min(cap, (budget - fixed) // per_row)
        if size < 1:
            continue
        blocks = (n + size - 1) // size
        plans.append(dict(block_rows=size, blocks_per_call=blocks,
                          input_strategy='stream' if streaming else 'resident',
                          estimated_vram_bytes=fixed + per_row*size,
                          vram_budget_bytes=budget))
    if not plans:
        raise ResourceLimitError(
            f'Dense CUDA needs an estimated {base+scratch+8*d} bytes for one row, '
            f'but only {budget} bytes are available.')
    return min(plans, key=lambda p: p['blocks_per_call'])
