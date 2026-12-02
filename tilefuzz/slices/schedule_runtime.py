"""Helpers embedded into schedule-slice harnesses (copied as source text at
import time, like runtime.py), so a generated script stays self-contained.

They build each schedule's physical inputs from the exact logical values:
storage orientation, padding to whole tiles, row pitch, int4 packing and
the block-sparsity mask a kernel reads.
"""
import inspect


def _sched_sparsify(values, seed):
    """Zero 16 x 16 blocks of A and whole 16-wide K bands, deterministically,
    so that K tiles of every tile shape can be skipped."""
    import torch
    g = torch.Generator().manual_seed(seed * 1000003 + 7)
    rows, cols = values.shape
    rb, cb = -(-rows // 16), -(-cols // 16)
    keep = (torch.rand(rb, cb, generator=g) < 0.6) & (torch.rand(1, cb, generator=g) < 0.5)
    mask = keep.repeat_interleave(16, 0).repeat_interleave(16, 1)[:rows, :cols]
    return values * mask.double()


def _sched_store(values, rows, cols, transposed, strided, ld, name):
    """The tensor a kernel takes for logical values (R, C): zero-padded to
    (rows, cols), stored transposed when asked (physical (cols, rows)), with
    `ld` columns of row-pitch padding. Returns the dense storage, its pitched
    view, or with `strided` the logical-orientation view of the transposed
    storage (strides (1, pitch))."""
    import torch
    padded = torch.zeros(rows, cols, dtype=torch.float64)
    padded[:values.shape[0], :values.shape[1]] = values
    physical = padded.t() if transposed else padded
    prow, pcol = physical.shape
    full = torch.zeros(prow, pcol + ld, dtype=torch.float64)
    full[:, :pcol] = physical
    stored = _slice_storage(full, name)
    view = stored[:, :pcol] if ld else stored
    return view.t() if transposed and strided else view


def _sched_pack(values, rows, cols, ld):
    """int4 values (K, N) in [-8, 7], zero-padded to (rows, cols), packed two
    per int8 along K (row 2i in the low nibble), with `ld` columns of pitch."""
    import torch
    padded = torch.zeros(rows, cols, dtype=torch.float64)
    padded[:values.shape[0], :values.shape[1]] = values
    nibbles = padded.to(torch.int64) & 15
    packed = nibbles[0::2] | (nibbles[1::2] << 4)
    packed = torch.where(packed >= 128, packed - 256, packed)
    full = torch.zeros(rows // 2, cols + ld, dtype=torch.float64)
    full[:, :cols] = packed.double()
    stored = _slice_storage(full, 'int8')
    return stored[:, :cols] if ld else stored


def _sched_mask(values, bm, bk, mb, kt):
    """1 where the (bm x bk) tile of A at (row tile, K tile) has a nonzero."""
    import torch
    padded = torch.zeros(mb * bm, kt * bk, dtype=torch.float64)
    rows, cols = min(values.shape[0], mb * bm), min(values.shape[1], kt * bk)
    padded[:rows, :cols] = values[:rows, :cols]
    return (padded.view(mb, bm, kt, bk) != 0).any(dim=3).any(dim=1).to(torch.int32).cuda()


def _sched_output(shape, name):
    """A scratch output (whole tiles) prefilled with 7, like _slice_output."""
    import torch
    return torch.full(tuple(shape), 7.0, dtype=torch.float32, device='cuda').to(getattr(torch, name))


HELPERS = (_sched_sparsify, _sched_store, _sched_pack, _sched_mask, _sched_output)
SCHED_SOURCES = '\n\n'.join(inspect.getsource(fn) for fn in HELPERS)
