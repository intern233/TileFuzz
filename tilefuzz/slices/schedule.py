"""Tiled matrix products in one schedule space: the `schedule` slice.

The computation is fixed by its knobs: C = post((s * A) @ B), where A may be
block-sparse (kind=bsparse: the kernel skips the K tiles whose A block is
zero, read from a mask) and B may be int4 weights packed two per byte along
K (kind=dequant: the kernel unpacks them). The schedule knobs choose how a
kernel computes it, following the variants of TileLang's examples (gemm,
gemm_splitk, gemm_streamk, blocksparse_gemm, dequantize_gemm) and Triton's
matmul tutorials:

  mapping    which program computes which output tile: a 2-D grid in either
             axis order, a rasterization swizzle, a linear, grouped or
             swizzle2d order, persistent programs (T.Persistent or an
             explicit wave loop; tl.range over tiles, optionally flattened),
             split-K or stream-K accumulating into a zeroed workspace with
             atomics, followed by an epilogue kernel;
  hierarchy  where each operand lives when the MMA reads it: shared memory,
             shared memory then registers, or registers loaded from global
             memory; whether C is staged through shared memory;
  movement   tile copies or element loops with explicit masks; transposed
             storage, transposed by the GEMM or while copying; dense,
             strided (T.StridedTensor) and padded-pitch views; swizzled
             shared layouts; Triton pointer arithmetic or tensor
             descriptors, constant or runtime strides;
  pipeline   T.Pipelined with 0-4 stages, a serial loop or a hand-written
             double buffer (one 3-D buffer, or two buffers); tl.range with
             stages, unrolling and accumulator buffering, range or
             static_range;
  boundary   masks, inputs padded to whole tiles, a peeled K tail, clamped
             row and column indices (Triton);
  placement  where the scale s is applied: while loading, in shared memory
             (in place or into a second buffer), in registers, on the
             accumulator.

Every quantity that has to change together with a decision -- the grid, tile
offsets, masks, trip counts, buffers and their shapes, the workspace and its
initialization, the epilogue kernel, the physical inputs -- is derived from
the knobs and never stored, so changing one knob is a coordinated change of
the whole program. Legalization establishes three levels of validity:

  L1 structural  DSL typing and instruction constraints: MMA K granularity,
                 warp partitions, register and shared-memory budgets,
                 descriptor alignment, forms a DSL rejects by design;
  L2 execution   every output tile's K range is covered exactly once (the
                 index arithmetic of the mapping is simulated with the same
                 formulas the kernels spell), only atomic mappings share an
                 output tile, padded storage covers every unmasked read;
  L3 semantic    inputs are small dyadic values and every partial sum is
                 exact in the accumulator and the workspace, so every
                 schedule computes the same bits as the float64 reference.

A program can carry a coordinated mutation (knobs `mut`, `mut_pick`): a
second schedule that differs in one decision and is legalized again. The
harness runs both on the same inputs and compares each with the reference,
so a failure of one and not the other names the decision.
"""
from contextlib import contextmanager

from .base import (CUTILE_OPT_LEVELS, GUARD, HIP_TARGETS, IMPORTS, Slice, cutile_dtype_knobs, launch_options,
                   legalize_cutile_configs, zero)
from .chain import backend_ops, cast_allowed, cast_domain, legalize_steps
from .dtypes import DTYPES, STORAGE, Domain, value_regimes
from .gemm import ACCUMULATORS, MMA, accumulation_exact, mma_k_min, warp_partition
from .runtime import SOURCES
from .schedule_runtime import SCHED_SOURCES


def cdiv(a, b):
    return -(-a // b)


SIZES = (64, 16, 32, 48, 96, 128, 160, 192, 256, 17, 33, 63, 65, 100, 129, 200)
KSIZES = (64, 16, 32, 48, 96, 128, 192, 256, 512, 17, 24, 33, 40, 65, 72, 100, 136, 264)
BLOCK = (64, 32, 16, 128)
BLOCK_K = (32, 16, 64, 128)
KINDS = ('gemm', 'bsparse', 'dequant')
SCALES = (1, -1, 2)
MAPS = {'tilelang': ('grid', 'grid_t', 'raster', 'linear', 'grouped', 'persist', 'waves', 'splitk', 'streamk'),
        'cutile': ('grid', 'grid_t', 'linear', 'grouped', 'persist', 'splitk', 'streamk'),
        'triton': ('grid', 'grid_t', 'linear', 'grouped', 'swz2d', 'persist', 'splitk', 'streamk')}
ATOMIC_MAPS = ('splitk', 'streamk')
BOUNDS = {'tilelang': ('mask', 'tilepad', 'peel'), 'triton': ('mask', 'tilepad', 'peel', 'clamp'),
          'cutile': ('mask', 'tilepad', 'peel')}
PLACES = {'tilelang': ('acc', 'load', 'smem', 'smem2', 'frag'), 'triton': ('acc', 'tile'), 'cutile': ('acc', 'tile')}
# The decisions a coordinated mutation changes, by axis.
MUTATIONS = {
    'tilelang': {'map': ('map',), 'tile': ('bm', 'bn'), 'bk': ('bk',), 'path': ('a_path', 'b_path'),
                 'copy': ('a_copy', 'b_copy'),
                 'layout': ('a_major', 'b_major', 'a_view', 'b_view', 'ld', 'tr_at', 'swz'),
                 'pipe': ('pipe', 'stages'), 'bound': ('bound',), 'epi': ('epi', 'init'), 'place': ('scale_at',),
                 'threads': ('threads', 'policy')},
    'triton': {'map': ('map',), 'tile': ('bm', 'bn'), 'bk': ('bk',),
               'layout': ('a_major', 'b_major', 'ld', 'tview', 'sconst', 'hints'), 'access': ('access',),
               'pipe': ('kloop', 'stages', 'unroll', 'disallow', 'ws'), 'bound': ('bound',),
               'epi': ('epi', 'acc_mode'),
               'place': ('scale_at',), 'warps': ('warps',)},
}
MUTATIONS['cutile'] = {
    'map': ('map',), 'tile': ('bm', 'bn'), 'bk': ('bk',), 'load': ('load',),
    'layout': ('a_major', 'b_major', 'a_view', 'b_view', 'ld'), 'bound': ('bound', 'chk'), 'kloop': ('kloop',),
    'mform': ('mform', 'prec'), 'place': ('scale_at',), 'consts': ('consts',), 'hints': ('lat', 'tma'),
    'epi': ('epi',), 'dq': ('dq',), 'opt': ('opt',), 'idx': ('idx',), 'helper': ('helper',)}
COMPUTATION = ('kind', 'mma_dt', 'acc', 'values', 'm', 'n', 'k', 'ascale', 'post1_op', 'post1_dt', 'out_dt')
SMEM_LIMIT = 64 * 1024
TL_FRAGMENT_LIMIT = 1024  # fragment bytes per thread
TR_ACC_LIMIT = 512  # accumulator bytes per thread
STATIC_TRIPS = 8  # longest K loop spelled with tl.static_range
WS_TARGETS = ('sm90', 'sm100')  # targets automatic warp specialization acts on
# TileLang's HIP lowering needs k_pack and MFMA-specific tiles; the
# schedule slice compiles for CUDA targets.
TL_TARGETS = ('native', 'sm80', 'sm75', 'sm90', 'sm100', 'sm120')


def size(dtype):
    return DTYPES[dtype].bits // 8


# ---- value domains ------------------------------------------------------------

def scaled(domain, c):
    lo, hi = sorted((domain.lo * c, domain.hi * c))
    return Domain(lo, hi, domain.frac)


def product(a, b):
    corners = [x * y for x in (a.lo, a.hi) for y in (b.lo, b.hi)]
    return Domain(min(corners), max(corners), a.frac + b.frac)


def accumulation(term, count):
    """Every partial sum of at most `count` terms (masked, padded and
    skipped terms are zero)."""
    return Domain(min(0, count * term.lo), max(0, count * term.hi), term.frac)


# ---- mapping arithmetic (Python twins of the formulas the kernels spell) ----

def grouped_tile(pid, mb, nb, group):
    """Triton's grouped order (matmul tutorial): `group` rows of tiles at a time."""
    width = group * nb
    first = pid // width * group
    rows = min(mb - first, group)
    return first + pid % width % rows, pid % width // rows


def swizzle2d(i, j, size_i, size_j, size_g):
    """triton.language.swizzle2d."""
    ij = i * size_j + j
    size_gj = size_g * size_j
    off_i = ij // size_gj * size_g
    size_g = min(size_i - off_i, size_g)
    ij = ij % size_gj
    return off_i + ij % size_g, ij // size_g


def wave_tile(tile, mb, group):
    """The explicit persistent loop of TileLang's example_gemm_persistent."""
    return tile // group % mb, tile % group + tile // group // mb * group


def wave_count(mb, nb, group, programs):
    """Waves that reach every tile. The wave formula enumerates an
    mb x (group * ceil(nb / group)) domain, of which the bounds guard keeps
    the valid tiles; ceil(mb * nb / programs) waves, as in the example,
    miss tiles when nb is not a multiple of the group size."""
    return cdiv(mb * group * cdiv(nb, group), programs)


def tile_of(s, pid):
    mb, nb = s['mb'], s['nb']
    if s['map'] == 'linear' or (s['map'] == 'persist' and s['group'] == 1):
        return pid // nb, pid % nb
    if s['map'] == 'swz2d':
        return swizzle2d(pid // nb, pid % nb, mb, nb, s['group'])
    return grouped_tile(pid, mb, nb, s['group'])


def coverage(s):
    """{(tile_m, tile_n): [(k_lo, k_hi), ...]}: the K tile ranges each output
    tile receives, by simulating every program of the mapping."""
    mb, nb, kb, kind = s['mb'], s['nb'], s['kb'], s['map']
    work = {}

    def add(tm, tn, lo, hi):
        if lo < hi:
            work.setdefault((tm, tn), []).append((lo, hi))
    tiles = [(i, j) for i in range(mb) for j in range(nb)]
    if kind in ('grid', 'grid_t', 'raster') or (kind == 'persist' and s['backend'] == 'tilelang'):
        # 2-D grids, the rasterization swizzle and T.Persistent are the DSL's
        for tm, tn in tiles:
            add(tm, tn, 0, kb)
    elif kind in ('linear', 'grouped', 'swz2d'):
        for pid in range(mb * nb):
            add(*tile_of(s, pid), 0, kb)
    elif kind == 'persist':
        for pid in range(s['progs']):
            for tile in range(pid, mb * nb, s['progs']):
                add(*tile_of(s, tile), 0, kb)
    elif kind == 'waves':
        for bid in range(s['progs']):
            for wave in range(s['waves']):
                tm, tn = wave_tile(s['progs'] * wave + bid, mb, s['group'])
                if tm < mb and tn < nb:
                    add(tm, tn, 0, kb)
    elif kind == 'splitk':
        for z in range(s['splits']):
            for tm, tn in tiles:
                add(tm, tn, z * s['per'], min((z + 1) * s['per'], kb))
    elif kind == 'streamk':
        total = mb * nb * kb
        for pid in range(s['progs']):
            it, last = pid * total // s['progs'], (pid + 1) * total // s['progs']
            while it < last:
                tile, k0 = divmod(it, kb)
                k1 = min(kb, k0 + last - it)
                add(tile // nb, tile % nb, k0, k1)
                it += k1 - k0
    else:
        raise ValueError('unknown mapping ' + kind)
    return work


def check_coverage(s):
    """L2: every output tile gets its K range [0, kb) exactly once, and only
    an atomic mapping splits a tile between programs."""
    work = coverage(s)
    expected = {(i, j) for i in range(s['mb']) for j in range(s['nb'])}
    if set(work) != expected:
        raise ValueError(f"mapping {s['map']} reaches {len(work)} of {len(expected)} tiles")
    for tile, ranges in work.items():
        if s['map'] not in ATOMIC_MAPS and len(ranges) != 1:
            raise ValueError(f"mapping {s['map']} computes tile {tile} in {len(ranges)} programs")
        position = 0
        for lo, hi in sorted(ranges):
            if lo != position:
                raise ValueError(f"mapping {s['map']} covers K tiles of {tile} with a gap or overlap at {lo}")
            position = hi
        if position != s['kb']:
            raise ValueError(f"mapping {s['map']} stops tile {tile} at K tile {position} of {s['kb']}")


# ---- code builder ---------------------------------------------------------------

class Code:
    def __init__(self, level=0):
        self.lines, self.level = [], level

    def __call__(self, text):
        self.lines.append('    ' * self.level + text)

    @contextmanager
    def block(self):
        self.level += 1
        try:
            yield
        finally:
            self.level -= 1

    def text(self):
        return '\n'.join(self.lines)


def empty_chain(steps):
    return all(op == 'none' and dtype == target for op, dtype, target, _, _ in steps)


class ScheduleSlice(Slice):
    name = 'schedule'
    backends = ('triton', 'tilelang', 'cutile')
    SIMPLEST = {'bound': 'mask', 'kind': 'gemm', 'map': 'grid', 'mut': 'none', 'mut_pick': 0, 'ascale': 1}
    MUTATE_PROB = 0.5  # share of sampled programs that carry a coordinated mutation

    # ---- knob space -------------------------------------------------------------
    def space(self, backend):
        space = {
            'kind': KINDS, 'mma_dt': MMA, 'acc': ACCUMULATORS, 'values': ('small', 'tiny', 'nonneg', 'half', 'unit'),
            'm': SIZES, 'n': SIZES, 'k': KSIZES, 'ascale': SCALES,
            'post1_op': backend_ops(backend), 'post1_dt': tuple(DTYPES), 'out_dt': STORAGE,
            'bm': BLOCK, 'bn': BLOCK, 'bk': BLOCK_K, 'map': MAPS[backend],
            'progs': (3, 1, 2, 5, 8), 'group': (1, 2, 4, 8), 'splits': (2, 3, 4),
            'a_major': ('k', 'm'), 'b_major': ('n', 'k'), 'ld': (0, 8),
            'bound': BOUNDS[backend], 'scale_at': PLACES[backend],
            'mut': ('none',) + tuple(MUTATIONS[backend]), 'mut_pick': (0, 1, 2),
        }
        if backend == 'tilelang':
            space.update({
                'threads': (128, 64, 256), 'policy': ('Square', 'FullRow', 'FullCol'),
                'panel': (10, 1, 2, 4), 'rorder': ('row', 'column'), 'atom': ('tile', 'elem'),
                'a_path': ('s', 'sr', 'r'), 'b_path': ('s', 'sr', 'r'),
                'a_copy': ('copy', 'par'), 'b_copy': ('copy', 'par'),
                'a_view': ('dense', 'strided'), 'b_view': ('dense', 'strided'),
                'tr_at': ('gemm', 'copy'), 'swz': ('auto', 'swizzle'),
                'pipe': ('pipelined', 'serial', 'double', 'double2'), 'stages': (2, 0, 1, 3, 4),
                'init': ('clear', 'fill', 'clear_accum'), 'epi': ('par', 'copy', 'smem')})
        elif backend == 'cutile':
            # cuTile has no explicit shared memory or threads: the schedule is
            # how tiles are addressed, loaded and multiplied, the loop and the
            # compile-time constants; tileiras chooses the rest
            space.update({
                'load': ('tile', 'order', 'permute', 'gather'), 'a_view': ('dense', 'strided'),
                'b_view': ('dense', 'strided'), 'chk': ('on', 'off'), 'kloop': ('literal', 'num_tiles', 'static'),
                'mform': ('mma', 'matmul', 'op', 'scaled'), 'prec': ('ieee', 'tf32'), 'fastacc': (0, 1),
                'idx': ('i32', 'i64'), 'helper': ('inline', 'plain', 'function'),
                'consts': ('literal', 'param'), 'lat': (0, 2, 8), 'tma': ('auto', 'off', 'on'),
                'dq': ('gather', 'cat'), 'epi': ('direct', 'subtile'), 'opt': CUTILE_OPT_LEVELS})
        else:
            space.update({
                'warps': (4, 1, 2, 8), 'stages': (2, 1, 3, 4), 'flatten': (0, 1),
                'access': ('ptr', 'desc'), 'tview': ('ptr', 'trans'), 'sconst': (1, 0),
                'kloop': ('tlrange', 'range', 'static'), 'unroll': (0, 2), 'disallow': (0, 1), 'hints': (0, 1),
                'acc_mode': ('arg', 'plus', 'ret'), 'prec': ('ieee', 'tf32', 'tf32x3'), 'ws': ('none', 'kloop', 'outer'),
                'epi': ('direct', 'subtile', 'desc')})
        space.update(self.config_space(backend))
        if backend == 'tilelang':
            space['cfg_target'] = TL_TARGETS
        return space

    def sample(self, rng, backend):
        params = super().sample(rng, backend)
        if rng.random() >= self.MUTATE_PROB:
            params['mut'], params['mut_pick'] = 'none', 0
        return params

    # ---- legalization ---------------------------------------------------------
    def legalize(self, params, backend):
        space = self.space(backend)
        for knob, values in space.items():
            if params.get(knob) not in values:
                params[knob] = values[0]
        for knob in list(params):
            if knob not in space:
                del params[knob]
        comp = self.computation(params, backend)
        base = self.schedule(params, comp, backend)
        variant, mutation = self.mutation(params, comp, base, backend)
        return {'backend': backend, 'semantics': comp['semantics'], 'comp': comp,
                'scheds': [base] + ([variant] if variant else []), 'mutation': mutation,
                'in_dt': comp['mma'], 'input_domain': comp['dom'], 'pre': [], 'post': comp['post'],
                'out_dt': comp['out_dt'], 'final_dt': comp['final_dt'], 'operand': 'const'}

    def computation(self, p, backend):
        """L3: dtypes, value regime and scale for which every partial sum of
        every schedule is exact; the epilogue chain and output dtype."""
        kind = p['kind']
        if backend == 'cutile':
            cutile_dtype_knobs(p, ('mma_dt', 'out_dt', 'post1_dt'))
        if kind == 'dequant' and p['mma_dt'] not in ('f16', 'bf16'):
            p['mma_dt'] = 'f16'
        if kind == 'dequant' and p['k'] % 2:
            p['k'] = max(v for v in KSIZES if v % 2 == 0 and v < p['k'])
        mma = p['mma_dt']
        regimes = value_regimes()
        if not regimes[p['values']].fits(mma):
            p['values'] = 'tiny'
        if mma == 'i8':
            p['acc'] = 'i32'
        elif p['acc'] == 'i32' or (p['acc'] == 'f16' and mma != 'f16'):
            p['acc'] = 'f32'
        wide = 'i32' if mma == 'i8' else 'f32'
        while True:
            dom = regimes[p['values']]
            bdom = Domain(-8, 7) if kind == 'dequant' else dom
            adom = scaled(dom, p['ascale'])
            acc_dom = accumulation(product(adom, bdom), p['k'])
            if accumulation_exact(acc_dom, mma, p['acc']):
                break
            if p['acc'] != wide:
                p['acc'] = wide
            elif p['values'] != 'unit':
                p['values'] = 'unit'
            elif p['ascale'] != 1:
                p['ascale'] = 1
            else:
                raise ValueError('no exact accumulator for this product')
        semantics = 'trunc' if backend == 'triton' else 'floor'
        final, out, post = legalize_steps(p, 'post', 1, p['acc'], acc_dom, backend, None, semantics)
        out_dt = p['out_dt']
        if (not cast_allowed(final, out_dt, backend) or not cast_domain(out, out_dt).fits(out_dt)
                or (DTYPES[out_dt].kind == 'uint' and out.lo < 0)):
            out_dt = next(d for d in (final, 'f32', 'f64', 'i64') if DTYPES[d].torch and cast_allowed(final, d, backend)
                          and cast_domain(out, d).fits(d) and (DTYPES[d].kind != 'uint' or out.lo >= 0))
            p['out_dt'] = out_dt
        return {'kind': kind, 'mma': mma, 'acc': p['acc'], 'dom': dom, 'bdom': bdom, 'adom': adom,
                'acc_dom': acc_dom, 'c': p['ascale'], 'm': p['m'], 'n': p['n'], 'k': p['k'], 'post': post,
                'final_dt': final, 'out_dt': out_dt, 'semantics': semantics}

    def schedule(self, p, comp, backend):
        """Legalize the schedule knobs of p in place for the computation;
        returns the schedule with every derived quantity."""
        for _ in range(12):
            before = dict(p)
            if backend == 'tilelang':
                self._tilelang(p, comp)
            elif backend == 'cutile':
                self._cutile(p, comp)
            else:
                self._triton(p, comp)
            if p == before:
                break
        else:
            raise ValueError('schedule legalization does not converge')
        s = self.derive(p, comp, backend)
        check_coverage(s)
        return s

    def mutation(self, params, comp, base, backend):
        """The coordinated mutation: the first candidate change of the axis,
        from the position mut_pick names, whose legalized schedule differs
        from the base. A mutation that changes nothing is dropped."""
        axis = params['mut']
        if axis == 'none':
            params['mut_pick'] = 0
            return None, None
        space = self.space(backend)
        candidates = [(knob, value) for knob in MUTATIONS[backend][axis] for value in space[knob]
                      if value != params[knob]]
        start = params['mut_pick'] * len(candidates) // 3
        key = schedule_key(base)
        for i in range(len(candidates)):
            knob, value = candidates[(start + i) % len(candidates)]
            changed = dict(params)
            changed[knob] = value
            try:
                variant = self.schedule(changed, comp, backend)
            except ValueError:
                continue
            # the named decision itself must change (legalization may move
            # the value it lands on, and other knobs with it)
            if variant[knob] != base[knob] and schedule_key(variant) != key:
                return variant, (knob, variant[knob])
        params['mut'], params['mut_pick'] = 'none', 0
        return None, None

    def _common(self, p, comp, backend):
        """Mapping parameters and boundary forms shared by both DSLs."""
        m, K = p['map'], comp['k']
        if p['bound'] == 'peel' and (K % p['bk'] == 0 or m in ATOMIC_MAPS):
            p['bound'] = 'mask'
        if m != 'splitk':
            p['splits'] = 2

    def _cutile(self, p, comp):
        mma, kind = comp['mma'], comp['kind']
        legalize_cutile_configs(p)
        p['bk'] = max(p['bk'], mma_k_min(mma))
        if kind == 'dequant':
            p['b_major'] = 'n'
        else:
            p['dq'] = 'gather'
        if p['a_major'] == 'k':
            p['a_view'] = 'dense'
        if p['b_major'] == 'n':
            p['b_view'] = 'dense'
        transposed = (p['a_major'] == 'm' and p['a_view'] == 'dense') or (p['b_major'] == 'k' and p['b_view'] == 'dense')
        # `order` and a permute only spell a transposed storage; a plain tile load cannot
        if p['load'] in ('order', 'permute') and not transposed:
            p['load'] = 'tile'
        if p['load'] == 'tile' and transposed:
            p['load'] = 'order'
        m = p['map']
        if m not in ('persist', 'streamk'):
            p['progs'] = 3
        if m not in ('grouped', 'persist'):
            p['group'] = 1
        self._common(p, comp, 'cutile')
        if m == 'splitk':
            # every split takes the same number of K tiles: no split loads a
            # tile entirely outside the array, which cuTile leaves undefined
            kb = cdiv(comp['k'], p['bk'])
            while p['splits'] > 1 and kb % p['splits']:
                p['splits'] -= 1
            if p['splits'] == 1:
                p['map'] = m = 'grid'
                p['splits'] = 2
        # check_bounds=False promises every tile in bounds: whole-tile storage only
        if p['bound'] != 'tilepad' or p['load'] == 'gather':
            p['chk'] = 'on'
        if p['load'] == 'gather':
            p['tma'] = 'auto'  # gather has a latency hint, no TMA
        kb = cdiv(comp['k'], p['bk'])
        if m in ATOMIC_MAPS or p['bound'] == 'peel':
            p['kloop'] = 'literal'
        if p['kloop'] == 'static' and kb > STATIC_TRIPS:
            p['kloop'] = 'literal'
        # block-scaled mma (fp8 operands, e8m0 scales of 2 and 1/2, B = 32) exists on Blackwell only
        if p['mform'] == 'scaled' and not (DTYPES[mma].is_fp8 and p['cfg_target'] in ('sm100', 'sm120')
                                           and p['bk'] % 32 == 0 and kind == 'gemm'):
            p['mform'] = 'mma'
        # ct.matmul and @ keep the operand type: each K tile's products must be exact in it
        term = product(comp['adom'] if p['scale_at'] == 'tile' else comp['dom'], comp['bdom'])
        if p['mform'] not in ('mma', 'scaled') and (mma not in ('f16', 'bf16', 'f32')
                                    or not accumulation(term, p['bk']).fits(mma)):
            p['mform'] = 'mma'
        if mma != 'f32' or p['mform'] != 'mma':
            p['prec'] = 'ieee'
        if not DTYPES[mma].is_fp8 or p['mform'] != 'mma':
            p['fastacc'] = 0
        if comp['c'] == 1 or DTYPES[mma].is_fp8 or not comp['adom'].fits(mma):
            p['scale_at'] = 'acc'
        if m in ATOMIC_MAPS or (p['epi'] == 'subtile' and p['bn'] < 32):
            p['epi'] = 'direct'
        # bounded register and shared-memory footprints (tileiras multi-buffers the operands)
        for _ in range(16):
            if (p['bm'] + p['bn']) * p['bk'] * size(mma) <= 32 * 1024 and p['bm'] * p['bn'] <= 128 * 128:
                break
            if p['bk'] > mma_k_min(mma):
                p['bk'] //= 2
            elif p['bm'] >= p['bn'] and p['bm'] > 16:
                p['bm'] //= 2
            else:
                p['bn'] //= 2

    def _tilelang(self, p, comp):
        mma, acc, kind = comp['mma'], comp['acc'], comp['kind']
        K = comp['k']
        if p['cfg_target'] == 'sm75' and mma != 'f16':
            p['cfg_target'] = 'sm80'
        p['bk'] = max(p['bk'], mma_k_min(mma))
        # layouts: a strided view spells transposed storage in the logical
        # orientation; packed int4 weights are stored K-rows by N columns
        if p['a_major'] == 'k':
            p['a_view'] = 'dense'
        if kind == 'dequant':
            p['b_major'] = 'n'
        if p['b_major'] == 'n':
            p['b_view'] = 'dense'
        a_stored_t = p['a_major'] == 'm' and p['a_view'] == 'dense'
        b_stored_t = p['b_major'] == 'k' and p['b_view'] == 'dense'
        if p['tr_at'] == 'copy' and not ((a_stored_t and p['a_copy'] == 'par') or (b_stored_t and p['b_copy'] == 'par')):
            p['tr_at'] = 'gemm'
        # hand-written double buffers stage at least one operand in shared
        # memory, double-buffer a plain product, and keep a whole-tile loop
        if p['pipe'] in ('double', 'double2') and (kind != 'gemm' or p['bound'] == 'peel'
                                                   or (p['a_path'] == 'r' and p['b_path'] == 'r')):
            p['pipe'] = 'pipelined'
        if p['pipe'] != 'pipelined':
            p['stages'] = 2
        m = p['map']
        if m != 'raster':
            p['panel'], p['rorder'] = 10, 'row'
        if m not in ('persist', 'waves', 'streamk'):
            p['progs'] = 3
        if m not in ('grouped', 'persist', 'waves'):
            p['group'] = 1
        if m not in ATOMIC_MAPS:
            p['atom'] = 'tile'
        elif acc == 'f16':
            p['atom'] = 'elem'  # the region form adds tiles of the workspace dtype
        self._common(p, comp, 'tilelang')
        if p['bound'] == 'peel' and p['pipe'] not in ('pipelined', 'serial'):
            p['bound'] = 'mask'
        if p['init'] == 'clear_accum' and (kind == 'bsparse' or (p['bound'] == 'peel' and K // p['bk'] == 0)):
            p['init'] = 'clear'  # clear_accum=(k == 0) needs an executed first iteration
        if m in ATOMIC_MAPS:
            p['epi'] = 'par'
        self._tilelang_place(p, comp)
        if p['swz'] == 'swizzle' and (p['pipe'] == 'double' or (p['a_path'] == 'r' and p['b_path'] == 'r')):
            p['swz'] = 'auto'  # annotations take two-dimensional shared tiles
        self._tilelang_resources(p, comp)

    def _tilelang_place(self, p, comp):
        """Where the scale runs. Pipeline planning rejects an in-place shared
        write in a pipelined loop (TileLang 0.1.15: "Multiple writes to
        overlapping buffer regions ... not supported"), so in place needs a
        loop without stages; a second shared buffer works with any."""
        if comp['c'] == 1 or DTYPES[comp['mma']].is_fp8 or not comp['adom'].fits(comp['mma']):
            p['scale_at'] = 'acc'
            return
        at = p['scale_at']
        in_smem, in_frag = p['a_path'] in ('s', 'sr'), p['a_path'] in ('sr', 'r')
        if at == 'load' and p['a_copy'] != 'par':
            at = 'smem2' if in_smem else 'frag'
        if at == 'smem' and not (in_smem and (p['pipe'] != 'pipelined' or p['stages'] == 0)):
            at = 'smem2'
        if at == 'smem2' and not in_smem:
            at = 'frag'
        if at == 'frag' and not in_frag:
            at = 'smem2'
        p['scale_at'] = at

    def _tilelang_resources(self, p, comp):
        """L1: warp partition of T.gemm, fragment and shared-memory budgets."""
        kmin = mma_k_min(comp['mma'])
        for _ in range(24):
            bm, bn, bk = p['bm'], p['bn'], p['bk']
            if not warp_partition(bm, bn, p['threads'] // 32, p['policy']):
                for threads in (128, 64, 256):
                    if warp_partition(bm, bn, threads // 32, p['policy']):
                        p['threads'] = threads
                        break
                else:
                    if p['policy'] != 'Square':
                        p['policy'] = 'Square'
                    else:
                        p['bm'], p['bn'] = max(bm, 32), max(bn, 32)
                continue
            if self._tilelang_fragments(p, comp) > TL_FRAGMENT_LIMIT * p['threads']:
                if p['b_path'] != 's':
                    p['b_path'] = 's'
                elif p['a_path'] != 's':
                    p['a_path'] = 's'
                elif p['threads'] < 256 and warp_partition(bm, bn, 8, p['policy']):
                    p['threads'] = 256
                elif bm >= bn and bm > 16:
                    p['bm'] = bm // 2
                elif bn > 16:
                    p['bn'] = bn // 2
                else:
                    break
                continue
            if self._tilelang_smem(p, comp) > SMEM_LIMIT:
                if p['pipe'] == 'pipelined' and p['stages'] > 1:
                    p['stages'] -= 1
                elif bk > kmin:
                    p['bk'] = bk // 2
                elif bm >= bn and bm > 16:
                    p['bm'] = bm // 2
                elif bn > 16:
                    p['bn'] = bn // 2
                else:
                    break
                continue
            break

    @staticmethod
    def _tilelang_fragments(p, comp):
        bm, bn, bk = p['bm'], p['bn'], p['bk']
        total = bm * bn * size(comp['acc'])
        if p['a_path'] != 's':
            total += bm * bk * size(comp['mma'])
        if p['b_path'] != 's':
            total += bk * bn * size(comp['mma'])
        if p['epi'] == 'copy' and not empty_chain(comp['post']):
            total += bm * bn * size(comp['out_dt'])
        return total

    @staticmethod
    def _tilelang_smem(p, comp):
        bm, bn, bk, mma = p['bm'], p['bn'], p['bk'], comp['mma']
        buffers = (max(1, p['stages']) if p['pipe'] == 'pipelined'
                   else 2 if p['pipe'] in ('double', 'double2') else 1)
        a_tile, b_tile = bm * bk * size(mma), bk * bn * size(mma)
        total = 0
        if p['a_path'] != 'r':
            total += a_tile * buffers
        if p['scale_at'] == 'smem2':
            total += a_tile * buffers
        if comp['kind'] == 'dequant' and p['b_copy'] == 'copy':
            total += bk // 2 * bn * buffers
        if p['b_path'] != 'r':
            total += b_tile * buffers
        if p['epi'] == 'smem':
            total += bm * bn * size(comp['out_dt'])
        return total

    def _triton(self, p, comp):
        mma, acc, kind = comp['mma'], comp['acc'], comp['kind']
        p['bk'] = max(p['bk'], mma_k_min(mma))
        if mma != 'f32' or p['cfg_target'] in HIP_TARGETS:  # AMD has no TF32 dot
            p['prec'] = 'ieee'
        if mma == 'i8' and p['acc_mode'] == 'arg':
            p['acc_mode'] = 'ret'
        if kind == 'dequant':
            p['b_major'] = 'n'
        m = p['map']
        if m not in ('persist', 'streamk'):
            p['progs'] = 3
        if m not in ('grouped', 'swz2d', 'persist'):
            p['group'] = 1
        if m != 'persist' or kind == 'bsparse':
            p['flatten'] = 0
        self._common(p, comp, 'triton')
        if p['access'] == 'desc' and not self._triton_desc_ok(p, comp):
            p['access'] = 'ptr'
        if p['access'] == 'desc' and p['bound'] in ('peel', 'clamp'):
            p['bound'] = 'mask'  # descriptors fill out-of-bounds elements with zeros
        transposed = p['a_major'] == 'm' or (p['b_major'] == 'k' and kind != 'dequant')
        if p['access'] == 'desc' or not transposed:
            p['tview'] = 'ptr'
        if p['access'] == 'desc' or p['bound'] == 'clamp':
            p['hints'] = 0  # clamped indices are not contiguous
        if p['kloop'] == 'static' and (m == 'streamk' or self._triton_trips(p, comp) > STATIC_TRIPS):
            p['kloop'] = 'tlrange'
        if p['kloop'] != 'tlrange':
            p['unroll'], p['disallow'] = 0, 0
        if p['kloop'] == 'static' and m != 'persist':
            p['stages'] = 2  # an unrolled K loop leaves the pipeliner nothing to stage
        # automatic warp specialization of the K loop or of the persistent
        # tile loop (tl.range(..., warp_specialize=True)) acts on Hopper and
        # Blackwell only; elsewhere it is ignored, so it is compiled for them
        if (p['cfg_target'] not in WS_TARGETS or (p['ws'] == 'kloop' and p['kloop'] != 'tlrange')
                or (p['ws'] == 'outer' and m != 'persist')):
            p['ws'] = 'none'
        if p['ws'] != 'none' and p['warps'] < 4:
            p['warps'] = 4  # warp-specialized kernels need whole warp groups
        if m in ATOMIC_MAPS:
            p['epi'] = 'direct'
        if p['epi'] == 'subtile' and p['bn'] < 32:
            p['epi'] = 'direct'
        if p['epi'] == 'desc' and not self._triton_out_desc_ok(p, comp):
            p['epi'] = 'direct'
        if comp['c'] == 1 or DTYPES[mma].is_fp8 or not comp['adom'].fits(mma):
            p['scale_at'] = 'acc'
        for _ in range(16):
            if p['bm'] * p['bn'] * size(acc) <= TR_ACC_LIMIT * p['warps'] * 32:
                break
            if p['warps'] < 8:
                p['warps'] *= 2
            elif p['bm'] >= p['bn'] and p['bm'] > 16:
                p['bm'] //= 2
            else:
                p['bn'] //= 2
        for _ in range(16):
            if p['stages'] * (p['bm'] + p['bn']) * p['bk'] * size(mma) <= SMEM_LIMIT:
                break
            if p['stages'] > 1:
                p['stages'] -= 1
            elif p['bk'] > mma_k_min(mma):
                p['bk'] //= 2
            elif p['bm'] >= p['bn'] and p['bm'] > 16:
                p['bm'] //= 2
            else:
                p['bn'] //= 2

    @staticmethod
    def _triton_trips(p, comp):
        kb = cdiv(comp['k'], p['bk'])
        if p['map'] == 'splitk':
            return cdiv(kb, p['splits'])
        if p['bound'] == 'peel':
            return comp['k'] // p['bk']
        return kb

    def _triton_desc_ok(self, p, comp):
        """Descriptor rows and blocks must be 16-byte aligned."""
        dims = storage_dims(p, comp)
        width = size(comp['mma'])
        a_pitch = dims['Ka' if p['a_major'] == 'k' else 'Ma'] + p['ld']
        a_inner = p['bk'] if p['a_major'] == 'k' else p['bm']
        ok = a_pitch * width % 16 == 0 and a_inner * width % 16 == 0
        if comp['kind'] != 'dequant':
            b_pitch = dims['Nb' if p['b_major'] == 'n' else 'Kb'] + p['ld']
            b_inner = p['bn'] if p['b_major'] == 'n' else p['bk']
            ok = ok and b_pitch * width % 16 == 0 and b_inner * width % 16 == 0
        return ok

    def _triton_out_desc_ok(self, p, comp):
        dims = storage_dims(p, comp)
        width = size(comp['out_dt'])
        return dims['No'] * width % 16 == 0 and p['bn'] * width % 16 == 0

    def derive(self, p, comp, backend):
        """The schedule: its knobs and every quantity derived from them."""
        s = dict(p)
        s['backend'] = backend
        M, N, K = comp['m'], comp['n'], comp['k']
        s['mb'], s['nb'], s['kb'] = cdiv(M, p['bm']), cdiv(N, p['bn']), cdiv(K, p['bk'])
        s['per'] = cdiv(s['kb'], p['splits']) if p['map'] == 'splitk' else s['kb']
        s['kbe'] = s['per'] * p['splits'] if p['map'] == 'splitk' else s['kb']
        s['waves'] = wave_count(s['mb'], s['nb'], p['group'], p['progs']) if p['map'] == 'waves' else 0
        s['wdt'] = 'i32' if comp['acc'] == 'i32' else 'f32'
        s.update(storage_dims(p, comp))
        return s

    # ---- harness ------------------------------------------------------------------
    def variants(self, params, backend):
        """The base schedule and, with a coordinated mutation, the mutated one,
        both under the program's compiler configuration."""
        plan = self.legalize(dict(params), backend)
        config = launch_options(params, backend)
        return [('base', {'v': 0, **config})] + ([('mut', {'v': 1, **config})] if len(plan['scheds']) > 1 else [])


    def plan_data(self, params, plan):
        comp = plan['comp']
        return {'post': comp['post'], 'semantics': comp['semantics'], 'out_dt': comp['out_dt'], 'scale': comp['c']}

    def reference(self, params, plan):
        return '\n'.join(['def reference(x, y):', "    r = (x * PLAN['scale']) @ y"]
                         + self.reference_chain('r', 'post', 'None') + ["    return _slice_cast(r, PLAN['out_dt'])"])

    def kernel_source(self, params, plan, backend):
        comp = plan['comp']
        parts = []
        if backend == 'tilelang':
            parts.append('from tilelang.layout import make_swizzled_layout')
            parts.append('_KERNELS = {}\n_INPUTS = {}')
            for i, s in enumerate(plan['scheds']):
                parts.append(TileLangPrinter(s, comp, i).source())
        elif backend == 'cutile':
            parts.append('_INPUTS = {}')
            for i, s in enumerate(plan['scheds']):
                parts.append(CuTilePrinter(s, comp, i).source())
        else:
            parts.append('_INPUTS = {}')
            for i, s in enumerate(plan['scheds']):
                parts.append(TritonPrinter(s, comp, i).source())
        if plan['mutation']:
            knob, value = plan['mutation']
            parts.append(f'MUTATION = {knob!r}, {value!r}')
        launchers = ', '.join(f'launch_{i}' for i in range(len(plan['scheds'])))
        parts.append(f'def launch(x, y, out, options):\n    return ({launchers},)[options["v"]](x, y, out, options)')
        return '\n\n\n'.join(parts)

    def emit(self, program, config):
        params = dict(program.params)
        backend = program.backend
        plan = self.legalize(params, backend)
        if params != program.params:
            raise ValueError('slice program parameters are not legalized')
        seed = config.input_seed if config is not None else 0
        comp = plan['comp']
        M, N, K = comp['m'], comp['n'], comp['k']
        d = comp['dom']
        out_torch = DTYPES[comp['out_dt']].torch
        kernel = self.kernel_source(params, plan, backend)
        x_line = f'    x = _slice_values(({M}, {K}), {d.lo!r}, {d.hi!r}, {d.frac!r}, seed, 1)'
        if comp['kind'] == 'dequant':
            y_line = f'    y = _slice_values(({K}, {N}), -8, 7, 0, seed, 2)'
        else:
            y_line = f'    y = _slice_values(({K}, {N}), {d.lo!r}, {d.hi!r}, {d.frac!r}, seed, 2)'
        lines = [
            'import sys', 'import torch', IMPORTS[backend], '', SOURCES, '', SCHED_SOURCES, '',
            f'PLAN = {self.plan_data(params, plan)!r}', '', kernel, '', self.reference(params, plan), '',
            'def main():',
            f'    seed = {seed!r}',
            f"    compile_only = _slice_target({params.get('cfg_target', 'native')!r}, {backend!r}, "
            f"{params.get('cfg_amd', 'none')!r})",
            x_line,
        ]
        if comp['kind'] == 'bsparse':
            lines.append('    x = _sched_sparsify(x, seed)')
        lines += [
            y_line,
            "    print('TILESMITH_STAGE=reference', file=sys.stderr, flush=True)",
            '    expected = reference(x, y)',
            f'    for label, options in {self.variants(params, backend)!r}:',
            '        previous = None',
            '        for run in range(2):',
            f'            storage, out = _slice_output(({M}, {N}), {out_torch!r}, {GUARD})',
            "            print(f'TILESMITH_STAGE=execute:{label}:{run}', file=sys.stderr, flush=True)",
            '            try:',
            '                launch(x, y, out, options)',
            '                torch.cuda.synchronize()',
            '            except Exception as exc:',
            '                _slice_reject(exc)',
            '                raise',
            '            if compile_only:',
            '                break',
            f'            guard = torch.cat([storage[:{GUARD}].float(), storage[-{GUARD}:].float()])',
            '            if not bool((guard == 7).all()):',
            f"                raise RuntimeError(f'WRONG RESULT: output canary modified by slice={self.name} "
            "variant={label}')",
            '            if previous is not None and not torch.equal(_slice_bits(previous), _slice_bits(out)):',
            f"                raise RuntimeError(f'WRONG RESULT: repeat determinism of slice={self.name} "
            "variant={label}')",
            f"            _slice_compare(out, expected, f'slice={self.name} variant={{label}}')",
            '            previous = out.clone()',
            "    print('ALL PASSED')",
            '',
            "if __name__ == '__main__':",
            '    try:',
            '        main()',
            '    finally:',
            '        _slice_lowering(globals())',
        ]
        return '\n'.join(lines) + '\n'


def schedule_key(s):
    return tuple(sorted((k, v) for k, v in s.items() if k not in ('mut', 'mut_pick')))


def storage_dims(p, comp):
    """Logical extents each tensor is declared with: padded to whole tiles
    with the tilepad boundary (K to every split's tiles), otherwise exact."""
    M, N, K = comp['m'], comp['n'], comp['k']
    bm, bn, bk = p['bm'], p['bn'], p['bk']
    kb = cdiv(K, bk)
    kbe = cdiv(kb, p['splits']) * p['splits'] if p['map'] == 'splitk' else kb
    Mp, Np, Kp = cdiv(M, bm) * bm, cdiv(N, bn) * bn, kbe * bk
    pad = p['bound'] == 'tilepad'
    return {'Mp': Mp, 'Np': Np, 'Kp': Kp, 'Ma': Mp if pad else M, 'Ka': Kp if pad else K,
            'Kb': Kp if pad else K, 'Nb': Np if pad else N, 'Mo': Mp if pad else M, 'No': Np if pad else N}


# ---- TileLang printer -----------------------------------------------------------

class TileLangPrinter:
    def __init__(self, s, comp, index):
        self.s, self.c, self.i = s, comp, index
        self.mma = DTYPES[comp['mma']].tilelang
        self.acc = DTYPES[comp['acc']].tilelang
        self.out = DTYPES[comp['out_dt']].tilelang
        self.dq = comp['kind'] == 'dequant'
        self.sparse = comp['kind'] == 'bsparse'
        a_t = s['a_major'] == 'm' and s['a_view'] == 'dense'
        b_t = s['b_major'] == 'k' and s['b_view'] == 'dense' and not self.dq
        self.a_trc = a_t and s['tr_at'] == 'copy' and s['a_copy'] == 'par'
        self.b_trc = b_t and s['tr_at'] == 'copy' and s['b_copy'] == 'par'
        self.a_trg, self.b_trg = a_t and not self.a_trc, b_t and not self.b_trc
        bm, bn, bk = s['bm'], s['bn'], s['bk']
        self.a_tile = (bk, bm) if self.a_trg else (bm, bk)
        self.b_tile = (bn, bk) if self.b_trg else (bk, bn)
        self.atomic = s['map'] in ATOMIC_MAPS
        self.pad = s['bound'] == 'tilepad'

    # buffer references; slot is '0'/'1'/an index expression (double) or None
    def ref(self, base, slot, elem=None):
        if self.s['pipe'] == 'double' and base in ('As', 'Bs'):
            return f'{base}[{slot}, {elem}]' if elem else f'{base}[{slot}, :, :]'
        if self.s['pipe'] == 'double2' and base in ('As', 'Bs'):
            return f'{base}{slot}[{elem}]' if elem else f'{base}{slot}'
        return f'{base}[{elem}]' if elem else base

    def signature(self):
        s, c = self.s, self.c
        parts = []

        def tensor(name, shape, strides, dtype):
            if strides:
                return f'{name}: T.StridedTensor({tuple(shape)!r}, {tuple(strides)!r}, "{dtype}")'
            return f'{name}: T.Tensor({tuple(shape)!r}, "{dtype}")'
        ld = s['ld']
        Ma, Ka, Kb, Nb = s['Ma'], s['Ka'], s['Kb'], s['Nb']
        if s['a_major'] == 'k':
            parts.append(tensor('A', (Ma, Ka), (Ka + ld, 1) if ld else None, self.mma))
        elif s['a_view'] == 'dense':
            parts.append(tensor('A', (Ka, Ma), (Ma + ld, 1) if ld else None, self.mma))
        else:
            parts.append(tensor('A', (Ma, Ka), (1, Ma + ld), self.mma))
        if self.dq:
            parts.append(tensor('B', (Kb // 2, Nb), (Nb + ld, 1) if ld else None, 'int8'))
        elif s['b_major'] == 'n':
            parts.append(tensor('B', (Kb, Nb), (Nb + ld, 1) if ld else None, self.mma))
        elif s['b_view'] == 'dense':
            parts.append(tensor('B', (Nb, Kb), (Kb + ld, 1) if ld else None, self.mma))
        else:
            parts.append(tensor('B', (Kb, Nb), (1, Kb + ld), self.mma))
        if self.sparse:
            parts.append(f'Mask: T.Tensor(({s["mb"]}, {s["kbe"]}), "int32")')
        if self.atomic:
            parts.append(f'W: T.Tensor(({s["Mp"]}, {s["Np"]}), "{DTYPES[s["wdt"]].tilelang}")')
        else:
            parts.append(f'O: T.Tensor(({s["Mo"]}, {s["No"]}), "{self.out}")')
        return ', '.join(parts)

    def allocations(self, code):
        s, mma = self.s, self.mma
        for name, path, tile in (('A', s['a_path'], self.a_tile), ('B', s['b_path'], self.b_tile)):
            if path != 'r':
                if s['pipe'] == 'double':
                    code(f'{name}s = T.alloc_shared({(2,) + tile!r}, "{mma}")')
                elif s['pipe'] == 'double2':
                    code(f'{name}s0 = T.alloc_shared({tile!r}, "{mma}")')
                    code(f'{name}s1 = T.alloc_shared({tile!r}, "{mma}")')
                else:
                    code(f'{name}s = T.alloc_shared({tile!r}, "{mma}")')
            if name == 'A' and s['scale_at'] == 'smem2':
                code(f'Aq = T.alloc_shared({tile!r}, "{mma}")')
            if name == 'B' and self.dq and s['b_copy'] == 'copy':
                code(f'Ps = T.alloc_shared(({s["bk"] // 2}, {s["bn"]}), "int8")')
            if path != 's':
                code(f'{name}f = T.alloc_fragment({tile!r}, "{mma}")')
        code(f'Cl = T.alloc_fragment(({s["bm"]}, {s["bn"]}), "{self.acc}")')
        if not self.atomic and s['epi'] == 'copy' and not empty_chain(self.c['post']):
            code(f'Co = T.alloc_fragment(({s["bm"]}, {s["bn"]}), "{self.out}")')
        if not self.atomic and s['epi'] == 'smem':
            code(f'Cs = T.alloc_shared(({s["bm"]}, {s["bn"]}), "{self.out}")')
        if s['map'] == 'streamk':
            code('it = T.alloc_local((1,), "int32")')
        if s['swz'] == 'swizzle':
            layouts = []
            if s['a_path'] != 'r':
                names = ('As0', 'As1') if s['pipe'] == 'double2' else ('As',)
                layouts += [(n, not self.a_trg) for n in names]
            if s['scale_at'] == 'smem2':
                layouts.append(('Aq', not self.a_trg))
            if s['b_path'] != 'r':
                names = ('Bs0', 'Bs1') if s['pipe'] == 'double2' else ('Bs',)
                layouts += [(n, self.b_trg) for n in names]
            code('T.annotate_layout({' + ', '.join(f'{n}: make_swizzled_layout({n}, k_major={k})'
                                                   for n, k in layouts) + '})')
        if s['map'] == 'raster':
            code(f'T.use_swizzle(panel_size={s["panel"]}, order="{s["rorder"]}")')

    # -- one operand tile -------------------------------------------------------
    def a_element(self, pm, kt, i, j, tail):
        """(source expression, bounds condition or None) of A tile element (i, j)."""
        s, c = self.s, self.c
        bm, bk = s['bm'], s['bk']
        if self.a_trg:  # storage-orientation tile (bk, bm)
            row, col = f'{pm} * {bm} + {j}', f'{kt} * {bk} + {i}'
            src = f'A[{col}, {row}]'
        else:
            row, col = f'{pm} * {bm} + {i}', f'{kt} * {bk} + {j}'
            src = f'A[{col}, {row}]' if self.a_trc else f'A[{row}, {col}]'
        return src, self.condition(row, c['m'], col, c['k'], tail)

    def b_element(self, pn, kt, i, j, tail):
        s, c = self.s, self.c
        bn, bk = s['bn'], s['bk']
        if self.dq:
            krow, col = f'{kt} * {bk} + {i}', f'{pn} * {bn} + {j}'
            return f'B[({krow}) // 2, {col}]', self.condition(col, c['n'], krow, c['k'], tail)
        if self.b_trg:  # storage-orientation tile (bn, bk)
            n, k = f'{pn} * {bn} + {i}', f'{kt} * {bk} + {j}'
            src = f'B[{n}, {k}]'
        else:
            k, n = f'{kt} * {bk} + {i}', f'{pn} * {bn} + {j}'
            src = f'B[{n}, {k}]' if self.b_trc else f'B[{k}, {n}]'
        return src, self.condition(n, c['n'], k, c['k'], tail)

    def condition(self, outer, outer_extent, inner_k, k_extent, tail):
        bound = self.s['bound']
        if bound == 'tilepad':
            return None
        if bound == 'peel' and not tail:
            return f'{outer} < {outer_extent}'
        return f'{outer} < {outer_extent} and {inner_k} < {k_extent}'

    def unpack(self, packed, i):
        return f'T.cast(((((T.cast({packed}, "int32") >> (4 * ({i} % 2))) & 15) ^ 8) - 8), "{self.mma}")'

    def load_a(self, code, pm, kt, slot, tail):
        s = self.s
        dst = 'Af' if s['a_path'] == 'r' else 'As'
        rows, cols = self.a_tile
        if s['a_copy'] == 'copy':
            r0, c0 = (f'{kt} * {s["bk"]}', f'{pm} * {s["bm"]}') if self.a_trg else (f'{pm} * {s["bm"]}', f'{kt} * {s["bk"]}')
            if dst == 'As' and s['pipe'] == 'double':
                code(f'T.copy(A[{r0}:{r0} + {rows}, {c0}:{c0} + {cols}], {self.ref("As", slot)})')
            else:
                code(f'T.copy(A[{r0}, {c0}], {self.ref(dst, slot)})')
            return
        src, cond = self.a_element(pm, kt, 'i', 'j', tail)
        if s['scale_at'] == 'load':
            src = f'{src} * T.cast({self.c["c"]}, "{self.mma}")'
        value = f'T.if_then_else({cond}, {src}, T.cast(0, "{self.mma}"))' if cond else src
        code(f'for i, j in T.Parallel({rows}, {cols}):')
        with code.block():
            code(f'{self.ref(dst, slot, "i, j")} = {value}')

    def load_b(self, code, pn, kt, slot, tail):
        s = self.s
        dst = 'Bf' if s['b_path'] == 'r' else 'Bs'
        rows, cols = self.b_tile
        if self.dq:
            if s['b_copy'] == 'copy':
                code(f'T.copy(B[{kt} * {s["bk"] // 2}, {pn} * {s["bn"]}], Ps)')
                code(f'for i, j in T.Parallel({rows}, {cols}):')
                with code.block():
                    code(f'{self.ref(dst, slot, "i, j")} = {self.unpack("Ps[i // 2, j]", "i")}')
                return
            src, cond = self.b_element(pn, kt, 'i', 'j', tail)
            value = self.unpack(src, 'i')
            if cond:
                value = f'T.if_then_else({cond}, {value}, T.cast(0, "{self.mma}"))'
            code(f'for i, j in T.Parallel({rows}, {cols}):')
            with code.block():
                code(f'{self.ref(dst, slot, "i, j")} = {value}')
            return
        if s['b_copy'] == 'copy':
            r0, c0 = (f'{pn} * {s["bn"]}', f'{kt} * {s["bk"]}') if self.b_trg else (f'{kt} * {s["bk"]}', f'{pn} * {s["bn"]}')
            if dst == 'Bs' and s['pipe'] == 'double':
                code(f'T.copy(B[{r0}:{r0} + {rows}, {c0}:{c0} + {cols}], {self.ref("Bs", slot)})')
            else:
                code(f'T.copy(B[{r0}, {c0}], {self.ref(dst, slot)})')
            return
        src, cond = self.b_element(pn, kt, 'i', 'j', tail)
        value = f'T.if_then_else({cond}, {src}, T.cast(0, "{self.mma}"))' if cond else src
        code(f'for i, j in T.Parallel({rows}, {cols}):')
        with code.block():
            code(f'{self.ref(dst, slot, "i, j")} = {value}')

    def prepare(self, code, slot):
        """Consumer side of one K tile: shared-to-register copies and the
        scale, in dependency order; returns the GEMM operands."""
        s, c = self.s, self.c
        rows, cols = self.a_tile
        scale = f'T.cast({c["c"]}, "{self.mma}")'
        a_op = self.ref('As', slot) if s['a_path'] != 'r' else 'Af'
        if s['scale_at'] == 'smem':
            code(f'for i, j in T.Parallel({rows}, {cols}):')
            with code.block():
                code(f'{self.ref("As", slot, "i, j")} = {self.ref("As", slot, "i, j")} * {scale}')
        if s['scale_at'] == 'smem2':
            code(f'for i, j in T.Parallel({rows}, {cols}):')
            with code.block():
                code(f'Aq[i, j] = {self.ref("As", slot, "i, j")} * {scale}')
            a_op = 'Aq'
        if s['a_path'] == 'sr':
            code(f'T.copy({a_op}, Af)')
            a_op = 'Af'
        if s['scale_at'] == 'frag':
            code(f'for i, j in T.Parallel({rows}, {cols}):')
            with code.block():
                code(f'Af[i, j] = Af[i, j] * {scale}')
        b_op = self.ref('Bs', slot) if s['b_path'] != 'r' else 'Bf'
        if s['b_path'] == 'sr':
            code(f'T.copy({b_op}, Bf)')
            b_op = 'Bf'
        return a_op, b_op

    def gemm(self, code, a_op, b_op, clear):
        s = self.s
        options = [f'transpose_A={self.a_trg}', f'transpose_B={self.b_trg}',
                   f'policy=T.GemmWarpPolicy.{s["policy"]}']
        if clear:
            options.append('clear_accum=(k == 0)')
        code(f'T.gemm({a_op}, {b_op}, Cl, {", ".join(options)})')

    def iteration(self, code, pm, pn, kt, tail=False):
        """One K tile of a pipelined or serial loop (or the peeled tail)."""
        s = self.s
        if self.sparse:
            code(f'if Mask[{pm}, {kt}] != 0:')
            code.level += 1
        self.load_a(code, pm, kt, None, tail)
        self.load_b(code, pn, kt, None, tail)
        a_op, b_op = self.prepare(code, None)
        self.gemm(code, a_op, b_op, s['init'] == 'clear_accum' and not tail)
        if self.sparse:
            code.level -= 1

    def k_loop(self, code, pm, pn, kbase, trip):
        s, c = self.s, self.c

        def kt(k):
            return k if kbase == '0' else f'({kbase} + {k})'
        if s['pipe'] in ('pipelined', 'serial'):
            count = c['k'] // s['bk'] if s['bound'] == 'peel' else trip
            loop = (f'T.Pipelined({count}, num_stages={s["stages"]})' if s['pipe'] == 'pipelined'
                    else f'T.serial({count})')
            code(f'for k in {loop}:')
            with code.block():
                self.iteration(code, pm, pn, kt('k'))
            if s['bound'] == 'peel':
                self.iteration(code, pm, pn, str(c['k'] // s['bk']), tail=True)
            return
        # hand-written double buffering of the shared-memory operands; an
        # operand loaded into registers is loaded where it is consumed
        a_smem, b_smem = s['a_path'] != 'r', s['b_path'] != 'r'

        def produce(slot, k):
            if a_smem:
                self.load_a(code, pm, kt(k), slot, False)
            if b_smem:
                self.load_b(code, pn, kt(k), slot, False)

        def consume(slot):
            if not a_smem:
                self.load_a(code, pm, kt('k'), slot, False)
            if not b_smem:
                self.load_b(code, pn, kt('k'), slot, False)
            a_op, b_op = self.prepare(code, slot)
            self.gemm(code, a_op, b_op, s['init'] == 'clear_accum')
        produce('0', '0')
        code(f'for k in T.serial({trip}):')
        with code.block():
            if s['pipe'] == 'double':
                code(f'if k + 1 < {trip}:')
                with code.block():
                    produce('(k + 1) % 2', '(k + 1)')
                consume('k % 2')
            else:
                for parity in (0, 1):
                    code('if k % 2 == 0:' if parity == 0 else 'else:')
                    with code.block():
                        code(f'if k + 1 < {trip}:')
                        with code.block():
                            produce(str(1 - parity), '(k + 1)')
                        consume(str(parity))

    def epilogue(self, code, pm, pn):
        s, c = self.s, self.c
        bm, bn = s['bm'], s['bn']
        if s['scale_at'] == 'acc' and c['c'] != 1:
            code(f'for i, j in T.Parallel({bm}, {bn}):')
            with code.block():
                code(f'Cl[i, j] = Cl[i, j] * T.cast({c["c"]}, "{self.acc}")')
        if self.atomic:
            wdt = DTYPES[s['wdt']].tilelang
            if s['atom'] == 'tile':
                code(f'T.atomic_add(W[{pm} * {bm}, {pn} * {bn}], Cl)')
            else:
                code(f'for i, j in T.Parallel({bm}, {bn}):')
                with code.block():
                    code(f'T.atomic_add(W[{pm} * {bm} + i, {pn} * {bn} + j], T.cast(Cl[i, j], "{wdt}"))')
            return
        chain = Slice.tilelang_chain('Cl[i, j]', c['post'], None)
        value = f'T.cast({chain}, "{self.out}")'
        at = f'O[{pm} * {bm}, {pn} * {bn}]'
        if s['epi'] == 'par':
            code(f'for i, j in T.Parallel({bm}, {bn}):')
            with code.block():
                if self.pad:
                    code(f'O[{pm} * {bm} + i, {pn} * {bn} + j] = {value}')
                else:
                    code(f'if {pm} * {bm} + i < {c["m"]} and {pn} * {bn} + j < {c["n"]}:')
                    with code.block():
                        code(f'O[{pm} * {bm} + i, {pn} * {bn} + j] = {value}')
            return
        staged = 'Co' if s['epi'] == 'copy' else 'Cs'
        if empty_chain(c['post']):
            if s['epi'] == 'copy':
                code(f'T.copy(Cl, {at})')
                return
            code('T.copy(Cl, Cs)')
        else:
            code(f'for i, j in T.Parallel({bm}, {bn}):')
            with code.block():
                code(f'{staged}[i, j] = {value}')
        code(f'T.copy({staged}, {at})')

    def tile(self, code, pm, pn, kbase, trip):
        init = {'clear': 'T.clear(Cl)', 'fill': 'T.fill(Cl, 0)', 'clear_accum': 'T.fill(Cl, 7)'}[self.s['init']]
        code(init)
        self.k_loop(code, pm, pn, kbase, trip)
        self.epilogue(code, pm, pn)

    def kernel_body(self):
        s = self.s
        mb, nb, kb = s['mb'], s['nb'], s['kb']
        P, g = s['progs'], s['group']
        code = Code(3)
        m = s['map']
        grid, ids = {
            'grid': (f'{nb}, {mb}', '(bx, by)'), 'raster': (f'{nb}, {mb}', '(bx, by)'),
            'grid_t': (f'{mb}, {nb}', '(bx, by)'), 'linear': (f'{mb * nb}', 'pid'), 'grouped': (f'{mb * nb}', 'pid'),
            'persist': (f'{P}', 'bid'), 'waves': (f'{P}', 'bid'), 'splitk': (f'{nb}, {mb}, {s["splits"]}', '(bx, by, bz)'),
            'streamk': (f'{P}', 'pid')}[m]
        code(f'with T.Kernel({grid}, threads={s["threads"]}) as {ids}:')
        with code.block():
            self.allocations(code)
            if m in ('grid', 'raster'):
                self.tile(code, 'by', 'bx', '0', kb)
            elif m == 'grid_t':
                self.tile(code, 'bx', 'by', '0', kb)
            elif m == 'linear':
                code(f'pm = pid // {nb}')
                code(f'pn = pid % {nb}')
                self.tile(code, 'pm', 'pn', '0', kb)
            elif m == 'grouped':
                code(f'first = pid // {g * nb} * {g}')
                code(f'rows = T.min({mb} - first, {g})')
                code(f'pm = first + pid % {g * nb} % rows')
                code(f'pn = pid % {g * nb} // rows')
                self.tile(code, 'pm', 'pn', '0', kb)
            elif m == 'persist':
                code(f'for pm, pn in T.Persistent([{mb}, {nb}], {P}, bid, group_size={g}):')
                with code.block():
                    self.tile(code, 'pm', 'pn', '0', kb)
            elif m == 'waves':
                code(f'for w in T.serial({s["waves"]}):')
                with code.block():
                    code(f'tile = {P} * w + bid')
                    code(f'pm = tile // {g} % {mb}')
                    code(f'pn = tile % {g} + tile // {g} // {mb} * {g}')
                    code(f'if pm < {mb} and pn < {nb}:')
                    with code.block():
                        self.tile(code, 'pm', 'pn', '0', kb)
            elif m == 'splitk':
                self.tile(code, 'by', 'bx', f'bz * {s["per"]}', s['per'])
            else:  # streamk
                total = mb * nb * kb
                code(f'it[0] = pid * {total} // {P}')
                code(f'last = (pid + 1) * {total} // {P}')
                code('while it[0] < last:')
                with code.block():
                    code(f'tile = it[0] // {kb}')
                    code(f'k0 = it[0] % {kb}')
                    code(f'k1 = T.min({kb}, k0 + (last - it[0]))')
                    code(f'pm = tile // {nb}')
                    code(f'pn = tile % {nb}')
                    self.tile(code, 'pm', 'pn', 'k0', 'k1 - k0')
                    code('it[0] = it[0] + (k1 - k0)')
        return code.text()

    def epilogue_kernel(self):
        s, c = self.s, self.c
        M, N = c['m'], c['n']
        wdt = DTYPES[s['wdt']].tilelang
        chain = Slice.tilelang_chain(f'T.cast(W[by * 32 + i, bx * 32 + j], "{self.acc}")', c['post'], None)
        return f'''def build_e{self.i}(configs):
    @tilelang.jit(pass_configs=configs)
    def kern():
        @T.prim_func
        def main(W: T.Tensor(({s["Mp"]}, {s["Np"]}), "{wdt}"), O: T.Tensor(({M}, {N}), "{self.out}")):
            with T.Kernel({cdiv(N, 32)}, {cdiv(M, 32)}, threads=128) as (bx, by):
                for i, j in T.Parallel(32, 32):
                    if by * 32 + i < {M} and bx * 32 + j < {N}:
                        O[by * 32 + i, bx * 32 + j] = T.cast({chain}, "{self.out}")
        return main
    return kern()'''

    def launcher(self):
        s, c = self.s, self.c
        name = DTYPES[c['mma']].torch
        a = (f"_sched_store(x, {s['Ma']}, {s['Ka']}, {s['a_major'] == 'm'}, {s['a_view'] == 'strided'}, "
             f"{s['ld']}, {name!r})")
        if self.dq:
            b = f"_sched_pack(y, {s['Kb']}, {s['Nb']}, {s['ld']})"
        else:
            b = (f"_sched_store(y, {s['Kb']}, {s['Nb']}, {s['b_major'] == 'k'}, {s['b_view'] == 'strided'}, "
                 f"{s['ld']}, {name!r})")
        inputs = [a, b] + ([f"_sched_mask(x * PLAN['scale'], {s['bm']}, {s['bk']}, {s['mb']}, {s['kbe']})"]
                           if self.sparse else [])
        i = self.i
        lines = [f'def launch_{i}(x, y, out, options):',
                 f'    if {i} not in _INPUTS:',
                 f'        _INPUTS[{i}] = [{", ".join(inputs)}]',
                 f'    if {i} not in _KERNELS:',
                 f"        _KERNELS[{i}] = build_{i}(options.get('pass_configs'))"]
        if self.atomic:
            torch_w = 'torch.int32' if s['wdt'] == 'i32' else 'torch.float32'
            lines += [f"    W = torch.zeros(({s['Mp']}, {s['Np']}), dtype={torch_w}, device='cuda')",
                      f'    _KERNELS[{i}](*_INPUTS[{i}], W)',
                      f"    if 'e{i}' not in _KERNELS:",
                      f"        _KERNELS['e{i}'] = build_e{i}(options.get('pass_configs'))",
                      f"    _KERNELS['e{i}'](W, out)"]
        elif self.pad:
            lines += [f"    O = _sched_output(({s['Mp']}, {s['Np']}), {DTYPES[c['out_dt']].torch!r})",
                      f'    _KERNELS[{i}](*_INPUTS[{i}], O)',
                      f"    out.copy_(O[:{c['m']}, :{c['n']}])"]
        else:
            lines.append(f'    _KERNELS[{i}](*_INPUTS[{i}], out)')
        return '\n'.join(lines)

    def source(self):
        parts = [f'''def build_{self.i}(configs):
    @tilelang.jit(pass_configs=configs)
    def kern():
        @T.prim_func
        def main({self.signature()}):
{self.kernel_body()}
        return main
    return kern()''']
        if self.atomic:
            parts.append(self.epilogue_kernel())
        parts.append(self.launcher())
        return '\n\n\n'.join(parts)


# ---- Triton printer ---------------------------------------------------------------

class TritonPrinter:
    def __init__(self, s, comp, index):
        self.s, self.c, self.i = s, comp, index
        self.mma = DTYPES[comp['mma']].triton
        self.acc = DTYPES[comp['acc']].triton
        self.out = DTYPES[comp['out_dt']].triton
        self.dq = comp['kind'] == 'dequant'
        self.sparse = comp['kind'] == 'bsparse'
        self.atomic = s['map'] in ATOMIC_MAPS
        self.pad = s['bound'] == 'tilepad'
        self.desc = s['access'] == 'desc'
        a_pitch = (s['Ka'] if s['a_major'] == 'k' else s['Ma']) + s['ld']
        b_pitch = (s['Nb'] if s['b_major'] == 'n' or self.dq else s['Kb']) + s['ld']
        o_pitch = s['Np'] if self.atomic else s['No']
        self.pitches = (a_pitch, b_pitch, o_pitch)
        if s['sconst']:
            self.sa, self.sb, self.so = (str(v) for v in self.pitches)
        else:
            self.sa, self.sb, self.so = 'sa', 'sb', 'so'

    def grid(self):
        s = self.s
        mb, nb = s['mb'], s['nb']
        return {'grid': (nb, mb), 'grid_t': (mb, nb), 'linear': (mb * nb,), 'grouped': (mb * nb,),
                'swz2d': (mb * nb,), 'persist': (s['progs'],), 'splitk': (nb, mb, s['splits']),
                'streamk': (s['progs'],)}[s['map']]

    def mask(self, outer, extent_outer, k, tail, transposed=False, k_extent=None):
        """Load mask of a (outer, K) or, transposed, (K, outer) tile."""
        bound = self.s['bound']
        K = self.c['k'] if k_extent is None else k_extent
        if transposed:
            o, kk = f'{outer}[None, :]', f'{k}[:, None]'
        else:
            o, kk = f'{outer}[:, None]', f'{k}[None, :]'
        if bound == 'tilepad':
            return ''
        if bound == 'clamp':
            return f'{kk} < {K}'
        if bound == 'peel' and not tail:
            return f'{o} < {extent_outer}'
        return f'({o} < {extent_outer}) & ({kk} < {K})'

    def load(self, ptr, mask, dtype):
        if not mask:
            return f'tl.load({ptr})'
        return f'tl.load({ptr}, mask={mask}, other={zero(dtype)})'

    def loads(self, code, kt, tail):
        s, c = self.s, self.c
        bm, bn, bk = s['bm'], s['bn'], s['bk']
        code(f'rk = {kt} * {bk} + tl.arange(0, {bk})')
        mma = c['mma']
        if self.desc:
            if s['a_major'] == 'k':
                code(f'a = da.load([pm * {bm}, {kt} * {bk}])')
            else:
                code(f'a = tl.trans(da.load([{kt} * {bk}, pm * {bm}]))')
        elif s['a_major'] == 'k':
            code(f'a = {self.load(f"A + ra[:, None] * {self.sa} + rk[None, :]", self.mask("rm", c["m"], "rk", tail), mma)}')
        elif s['tview'] == 'trans':
            code(f'a = tl.trans({self.load(f"A + rk[:, None] * {self.sa} + ra[None, :]", self.mask("rm", c["m"], "rk", tail, True), mma)})')
        else:
            code(f'a = {self.load(f"A + rk[None, :] * {self.sa} + ra[:, None]", self.mask("rm", c["m"], "rk", tail), mma)}')
        if self.dq:
            half = bk // 2
            code(f'rh = {kt} * {half} + tl.arange(0, {half})')
            mask = self.mask('rn', c['n'], 'rh', tail, True, c['k'] // 2)
            code(f'packed = {self.load(f"B + rh[:, None] * {self.sb} + rb[None, :]", mask, "i8")}')
            code('low = (packed << 4) >> 4')
            code('high = packed >> 4')
            code(f'b = tl.reshape(tl.permute(tl.join(low, high), (0, 2, 1)), ({bk}, {bn})).to({self.mma})')
        elif self.desc:
            if s['b_major'] == 'n':
                code(f'b = db.load([{kt} * {bk}, pn * {bn}])')
            else:
                code(f'b = tl.trans(db.load([pn * {bn}, {kt} * {bk}]))')
        elif s['b_major'] == 'n':
            code(f'b = {self.load(f"B + rk[:, None] * {self.sb} + rb[None, :]", self.mask("rn", c["n"], "rk", tail, True), mma)}')
        elif s['tview'] == 'trans':
            code(f'b = tl.trans({self.load(f"B + rb[:, None] * {self.sb} + rk[None, :]", self.mask("rn", c["n"], "rk", tail), mma)})')
        else:
            code(f'b = {self.load(f"B + rb[None, :] * {self.sb} + rk[:, None]", self.mask("rn", c["n"], "rk", tail, True), mma)}')
        if s['scale_at'] == 'tile':
            code(f'a = (a * {c["c"]}).to({self.mma})')

    def dot(self, code):
        s, c = self.s, self.c
        options = f', out_dtype={self.acc}'
        if c['mma'] == 'f32':
            options += f", input_precision='{s['prec']}'"
        if s['acc_mode'] == 'arg':
            code(f'acc = tl.dot(a, b, acc{options})')
        elif s['acc_mode'] == 'plus':
            code(f'acc = acc + tl.dot(a, b{options})')
        else:
            code(f'acc += tl.dot(a, b{options})')

    def iteration(self, code, kt, tail=False):
        if self.sparse:
            code(f'if tl.load(MASK + pm * {self.s["kbe"]} + {kt}) != 0:')
            with code.block():
                self.loads(code, kt, tail)
                self.dot(code)
        else:
            self.loads(code, kt, tail)
            self.dot(code)

    def k_loop(self, code, kbase, trip):
        s, c = self.s, self.c
        count = c['k'] // s['bk'] if s['bound'] == 'peel' else trip
        if s['kloop'] == 'tlrange':
            options = f'num_stages={s["stages"]}'
            if s['unroll']:
                options += f', loop_unroll_factor={s["unroll"]}'
            if s['disallow']:
                options += ', disallow_acc_multi_buffer=True'
            if s['ws'] == 'kloop':
                options += ', warp_specialize=True'
            code(f'for kk in tl.range(0, {count}, {options}):')
        elif s['kloop'] == 'range':
            code(f'for kk in range(0, {count}):')
        else:
            code(f'for kk in tl.static_range({count}):')
        with code.block():
            kt = 'kk' if kbase == '0' else f'({kbase} + kk)'
            self.iteration(code, kt)
        if s['bound'] == 'peel':
            self.iteration(code, str(c['k'] // s['bk']), tail=True)

    def store(self, code, value, rows, cols, extent_ok):
        mask = '' if not extent_ok else f', mask=({rows}[:, None] < {self.c["m"]}) & ({cols}[None, :] < {self.c["n"]})'
        code(f'tl.store(O + {rows}[:, None] * {self.so} + {cols}[None, :], {value}{mask})')

    def epilogue(self, code):
        s, c = self.s, self.c
        bm, bn = s['bm'], s['bn']
        if s['scale_at'] == 'acc' and c['c'] != 1:
            code(f'acc = acc * {c["c"]}')
        if self.atomic:
            wdt = DTYPES[s['wdt']].triton
            code(f"tl.atomic_add(O + rm[:, None] * {self.so} + rn[None, :], acc.to({wdt}), sem='relaxed')")
            return
        for line in Slice.triton_chain('acc', c['post'], (bm, bn), None):
            code(line)
        if s['epi'] == 'desc':
            code(f'do = tl.make_tensor_descriptor(O, shape=[{s["Mo"]}, {s["No"]}], strides=[{self.so}, 1], '
                 f'block_shape=[{bm}, {bn}])')
            code(f'do.store([pm * {bm}, pn * {bn}], acc.to({self.out}))')
        elif s['epi'] == 'subtile':
            half = bn // 2
            code(f'halves = tl.permute(tl.reshape(acc, ({bm}, 2, {half})), (0, 2, 1))')
            code('c0, c1 = tl.split(halves)')
            code(f'rn0 = pn * {bn} + tl.arange(0, {half})')
            code(f'rn1 = rn0 + {half}')
            self.store(code, f'c0.to({self.out})', 'rm', 'rn0', not self.pad)
            self.store(code, f'c1.to({self.out})', 'rm', 'rn1', not self.pad)
        else:
            self.store(code, f'acc.to({self.out})', 'rm', 'rn', not self.pad)

    def tile(self, code, kbase, trip):
        s, c = self.s, self.c
        bm, bn = s['bm'], s['bn']
        code(f'rm = pm * {bm} + tl.arange(0, {bm})')
        code(f'rn = pn * {bn} + tl.arange(0, {bn})')
        if s['bound'] == 'clamp':
            code(f'ra = tl.where(rm < {c["m"]}, rm, 0)')
            code(f'rb = tl.where(rn < {c["n"]}, rn, 0)')
        else:
            code('ra = rm')
            code('rb = rn')
        if s['hints']:
            code(f'ra = tl.max_contiguous(tl.multiple_of(ra, {bm}), {bm})')
            code(f'rb = tl.max_contiguous(tl.multiple_of(rb, {bn}), {bn})')
        code(f'acc = tl.zeros(({bm}, {bn}), dtype={self.acc})')
        self.k_loop(code, kbase, trip)
        self.epilogue(code)

    def tile_ids(self, code, pid):
        s = self.s
        mb, nb, g = s['mb'], s['nb'], s['group']
        if s['map'] == 'swz2d':
            code(f'pm, pn = tl.swizzle2d({pid} // {nb}, {pid} % {nb}, {mb}, {nb}, {g})')
        elif s['map'] == 'linear' or g == 1:
            code(f'pm = {pid} // {nb}')
            code(f'pn = {pid} % {nb}')
        else:
            code(f'first = {pid} // {g * nb} * {g}')
            code(f'rows = tl.minimum({mb} - first, {g})')
            code(f'pm = first + {pid} % {g * nb} % rows')
            code(f'pn = {pid} % {g * nb} // rows')

    def kernel(self):
        s = self.s
        args = ['A', 'B'] + (['MASK'] if self.sparse else []) + ['O']
        if not s['sconst']:
            args += ['sa', 'sb', 'so']
        code = Code(1)
        if self.desc:
            dims = s
            if s['a_major'] == 'k':
                code(f'da = tl.make_tensor_descriptor(A, shape=[{dims["Ma"]}, {dims["Ka"]}], strides=[{self.sa}, 1], '
                     f'block_shape=[{s["bm"]}, {s["bk"]}])')
            else:
                code(f'da = tl.make_tensor_descriptor(A, shape=[{dims["Ka"]}, {dims["Ma"]}], strides=[{self.sa}, 1], '
                     f'block_shape=[{s["bk"]}, {s["bm"]}])')
            if not self.dq:
                if s['b_major'] == 'n':
                    code(f'db = tl.make_tensor_descriptor(B, shape=[{dims["Kb"]}, {dims["Nb"]}], '
                         f'strides=[{self.sb}, 1], block_shape=[{s["bk"]}, {s["bn"]}])')
                else:
                    code(f'db = tl.make_tensor_descriptor(B, shape=[{dims["Nb"]}, {dims["Kb"]}], '
                         f'strides=[{self.sb}, 1], block_shape=[{s["bn"]}, {s["bk"]}])')
        m = s['map']
        kb = s['kb']
        if m == 'grid':
            code('pn = tl.program_id(0)')
            code('pm = tl.program_id(1)')
            self.tile(code, '0', kb)
        elif m == 'grid_t':
            code('pm = tl.program_id(0)')
            code('pn = tl.program_id(1)')
            self.tile(code, '0', kb)
        elif m in ('linear', 'grouped', 'swz2d'):
            code('pid = tl.program_id(0)')
            self.tile_ids(code, 'pid')
            self.tile(code, '0', kb)
        elif m == 'persist':
            flatten = (', flatten=True' if s['flatten'] else '') + (', warp_specialize=True' if s['ws'] == 'outer' else '')
            code(f'for tile in tl.range(tl.program_id(0), {s["mb"] * s["nb"]}, {s["progs"]}{flatten}):')
            with code.block():
                self.tile_ids(code, 'tile')
                self.tile(code, '0', kb)
        elif m == 'splitk':
            code('pn = tl.program_id(0)')
            code('pm = tl.program_id(1)')
            code('z = tl.program_id(2)')
            self.tile(code, f'z * {s["per"]}', s['per'])
        else:  # streamk
            total, P = s['mb'] * s['nb'] * kb, s['progs']
            code('pid = tl.program_id(0)')
            code(f'it = pid * {total} // {P}')
            code(f'last = (pid + 1) * {total} // {P}')
            code('while it < last:')
            with code.block():
                code(f'tile = it // {kb}')
                code(f'k0 = it % {kb}')
                code(f'k1 = tl.minimum({kb}, k0 + (last - it))')
                code(f'pm = tile // {s["nb"]}')
                code(f'pn = tile % {s["nb"]}')
                self.tile(code, 'k0', 'k1 - k0')
                code('it += k1 - k0')
        return f'@triton.jit\ndef kernel_{self.i}({", ".join(args)}):\n{code.text()}'

    def epilogue_kernel(self):
        s, c = self.s, self.c
        M, N = c['m'], c['n']
        code = Code(1)
        code('rm = tl.program_id(1) * 32 + tl.arange(0, 32)')
        code('rn = tl.program_id(0) * 32 + tl.arange(0, 32)')
        code(f'inside = (rm[:, None] < {M}) & (rn[None, :] < {N})')
        code(f'acc = tl.load(W + rm[:, None] * {s["Np"]} + rn[None, :], mask=inside, other=0).to({self.acc})')
        for line in Slice.triton_chain('acc', c['post'], (32, 32), None):
            code(line)
        code(f'tl.store(O + rm[:, None] * {N} + rn[None, :], acc.to({self.out}), mask=inside)')
        return f'@triton.jit\ndef epilogue_{self.i}(W, O):\n{code.text()}'

    def launcher(self):
        s, c = self.s, self.c
        name = DTYPES[c['mma']].torch
        a = f"_sched_store(x, {s['Ma']}, {s['Ka']}, {s['a_major'] == 'm'}, False, {s['ld']}, {name!r})"
        if self.dq:
            b = f"_sched_pack(y, {s['Kb']}, {s['Nb']}, {s['ld']})"
        else:
            b = f"_sched_store(y, {s['Kb']}, {s['Nb']}, {s['b_major'] == 'k'}, False, {s['ld']}, {name!r})"
        inputs = [a, b] + ([f"_sched_mask(x * PLAN['scale'], {s['bm']}, {s['bk']}, {s['mb']}, {s['kbe']})"]
                           if self.sparse else [])
        i = self.i
        strides = '' if s['sconst'] else ', ' + ', '.join(str(v) for v in self.pitches)
        options = f"num_warps={s['warps']}, num_stages={s['stages']}, **config"
        lines = [f'def launch_{i}(x, y, out, options):',
                 "    config = {k: v for k, v in options.items() if k != 'v'}",
                 f'    if {i} not in _INPUTS:',
                 f'        _INPUTS[{i}] = [{", ".join(inputs)}]']
        if self.desc or s['epi'] == 'desc':
            lines.append("    triton.set_allocator(lambda size, align, stream: torch.empty(size, dtype=torch.int8, "
                         "device='cuda'))")
        grid = self.grid()
        if self.atomic:
            torch_w = 'torch.int32' if s['wdt'] == 'i32' else 'torch.float32'
            lines += [f"    W = torch.zeros(({s['Mp']}, {s['Np']}), dtype={torch_w}, device='cuda')",
                      f'    kernel_{i}[{grid!r}](*_INPUTS[{i}], W{strides}, {options})',
                      f"    epilogue_{i}[({cdiv(c['n'], 32)}, {cdiv(c['m'], 32)})](W, out, num_warps=4, **config)"]
        elif self.pad:
            lines += [f"    O = _sched_output(({s['Mp']}, {s['Np']}), {DTYPES[c['out_dt']].torch!r})",
                      f'    kernel_{i}[{grid!r}](*_INPUTS[{i}], O{strides}, {options})',
                      f"    out.copy_(O[:{c['m']}, :{c['n']}])"]
        else:
            lines.append(f'    kernel_{i}[{grid!r}](*_INPUTS[{i}], out{strides}, {options})')
        return '\n'.join(lines)

    def source(self):
        parts = [self.kernel()]
        if self.atomic:
            parts.append(self.epilogue_kernel())
        parts.append(self.launcher())
        return '\n\n\n'.join(parts)


# ---- cuTile printer ---------------------------------------------------------------

class CuTilePrinter:
    """One schedule as cuTile kernels: tiles addressed by tile-space index
    (ct.load, optionally with a transposing `order` or followed by a
    permute) or by element indices (ct.gather), multiplied with ct.mma,
    ct.matmul or @, accumulated over a K loop of literal, array-derived or
    compile-time-unrolled trip count; tile sizes literal or ct.Constant
    parameters; split-K and stream-K add into a whole-tile workspace with
    ct.atomic_add and an epilogue kernel finishes."""

    def __init__(self, s, comp, index):
        self.s, self.c, self.i = s, comp, index
        self.mma = DTYPES[comp['mma']].cutile
        self.acc = DTYPES[comp['acc']].cutile
        self.out = DTYPES[comp['out_dt']].cutile
        self.dq = comp['kind'] == 'dequant'
        self.sparse = comp['kind'] == 'bsparse'
        self.atomic = s['map'] in ATOMIC_MAPS
        self.pad = s['bound'] == 'tilepad'
        self.a_t = s['a_major'] == 'm' and s['a_view'] == 'dense'
        self.b_t = s['b_major'] == 'k' and s['b_view'] == 'dense' and not self.dq
        if s['consts'] == 'param':
            self.TM, self.TN, self.TK = 'TM', 'TN', 'TK'
        else:
            self.TM, self.TN, self.TK = str(s['bm']), str(s['bn']), str(s['bk'])

    def load_options(self):
        s = self.s
        options = ''
        if s['chk'] == 'off':
            options += ', check_bounds=False'
        else:
            options += ', padding_mode=ct.PaddingMode.ZERO'
        if s['lat']:
            options += f", latency={s['lat']}"
        if s['tma'] != 'auto':
            options += f", allow_tma={s['tma'] == 'on'}"
        return options

    def index_tiles(self, code, kt):
        """Element index tiles of the gather form (or the gathered unpack)."""
        TM, TN, TK = self.TM, self.TN, self.TK
        code(f'ri = ct.reshape(ct.arange({TM}, dtype=ct.int32), ({TM}, 1)) + pm * {TM}')
        code(f'kj = ct.reshape(ct.arange({TK}, dtype=ct.int32), (1, {TK})) + {kt} * {TK}')
        code(f'ki = ct.reshape(ct.arange({TK}, dtype=ct.int32), ({TK}, 1)) + {kt} * {TK}')
        code(f'nj = ct.reshape(ct.arange({TN}, dtype=ct.int32), (1, {TN})) + pn * {TN}')

    def loads(self, code, kt):
        s, TM, TN, TK = self.s, self.TM, self.TN, self.TK
        gather = s['load'] == 'gather'
        if gather or (self.dq and s['dq'] == 'gather'):
            self.index_tiles(code, kt)
        opts = self.load_options()
        if gather:
            code('a = ct.gather(A, (kj, ri))' if self.a_t else 'a = ct.gather(A, (ri, kj))')
        elif self.a_t and s['load'] == 'permute':
            code(f'a = ct.permute(ct.load(A, index=({kt}, pm), shape=({TK}, {TM}){opts}), (1, 0))')
        elif self.a_t:
            code(f'a = ct.load(A, index=(pm, {kt}), shape=({TM}, {TK}), order=(1, 0){opts})')
        else:
            code(f'a = ct.load(A, index=(pm, {kt}), shape=({TM}, {TK}){opts})')
        if self.dq:
            if s['dq'] == 'gather':
                code('p = ct.astype(ct.gather(B, (ki // 2, nj)), ct.int32)')
                code(f'b = ct.astype(((((p >> (4 * (ki % 2))) & 15) ^ 8) - 8), {self.mma})')
            else:
                half = f'{TK} // 2' if s['consts'] == 'param' else str(s['bk'] // 2)
                code(f'p = ct.astype(ct.load(B, index=({kt}, pn), shape=({half}, {TN}){opts}), ct.int32)')
                code('low = ((p & 15) ^ 8) - 8')
                code('high = (((p >> 4) & 15) ^ 8) - 8')
                code(f'b = ct.astype(ct.reshape(ct.cat((ct.expand_dims(low, 1), ct.expand_dims(high, 1)), 1), '
                     f'({TK}, {TN})), {self.mma})')
        elif gather:
            code('b = ct.gather(B, (nj, ki))' if self.b_t else 'b = ct.gather(B, (ki, nj))')
        elif self.b_t and s['load'] == 'permute':
            code(f'b = ct.permute(ct.load(B, index=(pn, {kt}), shape=({TN}, {TK}){opts}), (1, 0))')
        elif self.b_t:
            code(f'b = ct.load(B, index=({kt}, pn), shape=({TK}, {TN}), order=(1, 0){opts})')
        else:
            code(f'b = ct.load(B, index=({kt}, pn), shape=({TK}, {TN}){opts})')

    def multiply_lines(self, helper):
        """The scale, conversions and the product of one K tile; a helper
        reads the tile shapes from its arguments."""
        s, c = self.s, self.c
        lines = []
        if s['scale_at'] == 'tile':
            shape = 'a.shape' if helper else f'({self.TM}, {self.TK})'
            lines.append(f"a = a * ct.full({shape}, {c['c']}, {self.mma})")
        if s['prec'] == 'tf32':
            lines += ['a = ct.astype(a, ct.tfloat32)', 'b = ct.astype(b, ct.tfloat32)']
        if s['mform'] == 'mma':
            fast = ', use_fast_acc=True' if s['fastacc'] else ''
            lines.append(f'acc = ct.mma(a, b, acc{fast})')
        elif s['mform'] == 'scaled':
            # power-of-two block scales whose product is one: the product is unchanged
            m, k, n = (('a.shape[0]', 'a.shape[1]', 'b.shape[1]') if helper else (self.TM, self.TK, self.TN))
            lines.append(f'acc = ct.mma_scaled(a, ct.full(({m}, {k} // 32), 2.0, ct.float8_e8m0fnu), b, '
                         f'ct.full(({k} // 32, {n}), 0.5, ct.float8_e8m0fnu), acc)')
        else:
            product = 'ct.matmul(a, b)' if s['mform'] == 'matmul' else '(a @ b)'
            if c['acc'] != c['mma']:
                product = f'ct.astype({product}, {self.acc})'
            lines.append(f'acc = acc + {product}')
        return lines

    def helper_source(self):
        """The K-tile step as a tile function: unannotated (cuTile adds tile
        to the execution space of a function a kernel calls) or ct.function."""
        if self.s['helper'] == 'inline':
            return None
        head = ['@ct.function'] if self.s['helper'] == 'function' else []
        body = ['    ' + line for line in self.multiply_lines(True)] + ['    return acc']
        return '\n'.join(head + [f'def mstep_{self.i}(a, b, acc):'] + body)

    def multiply(self, code):
        if self.s['helper'] != 'inline':
            code(f'acc = mstep_{self.i}(a, b, acc)')
            return
        for line in self.multiply_lines(False):
            code(line)

    def iteration(self, code, kt):
        if self.sparse:
            code(f'if ct.gather(Mask, (pm, {kt})) != 0:')
            with code.block():
                self.loads(code, kt)
                self.multiply(code)
        else:
            self.loads(code, kt)
            self.multiply(code)

    def k_loop(self, code, kbase=None, kend=None):
        s, c = self.s, self.c
        if kbase is not None:
            code(f'for kt in range({kbase}, {kend}):')
            with code.block():
                self.iteration(code, 'kt')
            return
        if s['bound'] == 'peel':
            code(f"for kt in range({c['k'] // s['bk']}):")
            with code.block():
                self.iteration(code, 'kt')
            self.iteration(code, str(c['k'] // s['bk']))
            return
        kb = s['kb']
        if s['kloop'] == 'static':
            head = f'ct.static_iter(range({kb}))'
        elif s['kloop'] == 'num_tiles':
            if s['a_major'] == 'k' or s['a_view'] == 'strided':
                head = f'range(ct.num_tiles(A, axis=1, shape=({self.TM}, {self.TK})))'
            elif self.dq:
                head = f"range(ct.num_tiles(B, axis=0, shape=({self.TK} // 2, {self.TN})))"
            elif s['b_major'] == 'n' or s['b_view'] == 'strided':
                head = f'range(ct.num_tiles(B, axis=0, shape=({self.TK}, {self.TN})))'
            else:
                head = f'range(ct.num_tiles(A, axis=0, shape=({self.TK}, {self.TM})))'
        else:
            head = f'range({kb})'
        code(f'for kt in {head}:')
        with code.block():
            self.iteration(code, 'kt')

    def finish(self, code):
        s, c = self.s, self.c
        bm, bn = s['bm'], s['bn']
        if s['scale_at'] == 'acc' and c['c'] != 1:
            code(f"acc = acc * ct.full(({bm}, {bn}), {c['c']}, {self.acc})")
        if self.atomic:
            wdt = DTYPES[s['wdt']].cutile
            code(f'rw = ct.reshape(ct.arange({self.TM}, dtype=ct.int32), ({self.TM}, 1)) + pm * {self.TM}')
            code(f'cw = ct.reshape(ct.arange({self.TN}, dtype=ct.int32), (1, {self.TN})) + pn * {self.TN}')
            value = 'acc' if s['wdt'] == c['acc'] else f'ct.astype(acc, {wdt})'
            code(f'ct.atomic_add(W, (rw, cw), {value}, memory_order=ct.MemoryOrder.RELAXED)')
            return
        for line in Slice.cutile_chain('acc', c['post'], (bm, bn), None):
            code(line)
        if s['epi'] == 'subtile':
            half = bn // 2
            for h in (0, 1):
                code(f'ct.store(O, index=(pm, 2 * pn + {h}), tile=ct.astype(ct.extract(acc, (0, {h}), '
                     f'({bm}, {half})), {self.out}))')
        else:
            code(f'ct.store(O, index=(pm, pn), tile=ct.astype(acc, {self.out}))')

    def tile(self, code, kbase=None, kend=None):
        code(f"acc = ct.full(({self.TM}, {self.TN}), 0, {self.acc})")
        self.k_loop(code, kbase, kend)
        self.finish(code)

    def tile_ids(self, code, pid):
        s = self.s
        mb, nb, g = s['mb'], s['nb'], s['group']
        if g == 1:
            code(f'pm = {pid} // {nb}')
            code(f'pn = {pid} % {nb}')
        else:
            code(f'first = {pid} // {g * nb} * {g}')
            code(f'rows = min({mb} - first, {g})')
            code(f'pm = first + {pid} % {g * nb} % rows')
            code(f'pn = {pid} % {g * nb} // rows')

    def kernel(self):
        s = self.s
        mb, nb, kb = s['mb'], s['nb'], s['kb']
        args = ['A', 'B'] + (['Mask'] if self.sparse else []) + (['W'] if self.atomic else ['O'])
        if s['idx'] == 'i64':
            # 64-bit shapes, strides and index arithmetic for every array
            args = [f'{name}: ct.IndexedWithInt64' for name in args]
        if s['consts'] == 'param':
            args += ['TM: ct.Constant[int]', 'TN: ct.Constant[int]', 'TK: ct.Constant[int]']
        code = Code(1)
        m = s['map']
        if m == 'grid':
            code('pn = ct.bid(0)')
            code('pm = ct.bid(1)')
            self.tile(code)
        elif m == 'grid_t':
            code('pm = ct.bid(0)')
            code('pn = ct.bid(1)')
            self.tile(code)
        elif m in ('linear', 'grouped'):
            self.tile_ids(code, 'ct.bid(0)')
            self.tile(code)
        elif m == 'persist':
            code(f'for t in range(ct.bid(0), {mb * nb}, ct.num_blocks(0)):')
            with code.block():
                self.tile_ids(code, 't')
                self.tile(code)
        elif m == 'splitk':
            code('pn = ct.bid(0)')
            code('pm = ct.bid(1)')
            code('z = ct.bid(2)')
            self.tile(code, f"z * {s['per']}", f"min((z + 1) * {s['per']}, {kb})")
        else:  # streamk
            total, programs = mb * nb * kb, s['progs']
            code('pid = ct.bid(0)')
            code(f'it = pid * {total} // {programs}')
            code(f'last = (pid + 1) * {total} // {programs}')
            code('while it < last:')
            with code.block():
                code(f'tile = it // {kb}')
                code(f'k0 = it % {kb}')
                code(f'k1 = min({kb}, k0 + (last - it))')
                code(f'pm = tile // {nb}')
                code(f'pn = tile % {nb}')
                self.tile(code, 'k0', 'k1')
                code('it = it + (k1 - k0)')
        return f"@ct.kernel\ndef kernel_{self.i}({', '.join(args)}):\n{code.text()}"

    def grid(self):
        s = self.s
        mb, nb = s['mb'], s['nb']
        return {'grid': (nb, mb, 1), 'grid_t': (mb, nb, 1), 'linear': (mb * nb, 1, 1), 'grouped': (mb * nb, 1, 1),
                'persist': (s['progs'], 1, 1), 'splitk': (nb, mb, s['splits']), 'streamk': (s['progs'], 1, 1)}[s['map']]

    def epilogue_kernel(self):
        s, c = self.s, self.c
        code = Code(1)
        code('w = ct.load(W, index=(ct.bid(1), ct.bid(0)), shape=(32, 32), padding_mode=ct.PaddingMode.ZERO)')
        code(f'acc = ct.astype(w, {self.acc})' if s['wdt'] != c['acc'] else 'acc = w')
        for line in Slice.cutile_chain('acc', c['post'], (32, 32), None):
            code(line)
        code(f'ct.store(O, index=(ct.bid(1), ct.bid(0)), tile=ct.astype(acc, {self.out}))')
        return f'@ct.kernel\ndef epilogue_{self.i}(W, O):\n{code.text()}'

    def launcher(self):
        s, c = self.s, self.c
        name = DTYPES[c['mma']].torch
        a = (f"_sched_store(x, {s['Ma']}, {s['Ka']}, {s['a_major'] == 'm'}, {s['a_view'] == 'strided'}, "
             f"{s['ld']}, {name!r})")
        if self.dq:
            b = f"_sched_pack(y, {s['Kb']}, {s['Nb']}, {s['ld']})"
        else:
            b = (f"_sched_store(y, {s['Kb']}, {s['Nb']}, {s['b_major'] == 'k'}, {s['b_view'] == 'strided'}, "
                 f"{s['ld']}, {name!r})")
        inputs = [a, b] + ([f"_sched_mask(x * PLAN['scale'], {s['bm']}, {s['bk']}, {s['mb']}, {s['kbe']})"]
                           if self.sparse else [])
        consts = f", {s['bm']}, {s['bn']}, {s['bk']}" if s['consts'] == 'param' else ''
        i = self.i
        lines = [f'def launch_{i}(x, y, out, options):',
                 f"    options = dict(options, opt_level={s['opt']})",
                 f'    if {i} not in _INPUTS:',
                 f'        _INPUTS[{i}] = [{", ".join(inputs)}]']
        grid = self.grid()
        if self.atomic:
            torch_w = 'torch.int32' if s['wdt'] == 'i32' else 'torch.float32'
            egrid = (cdiv(c['n'], 32), cdiv(c['m'], 32), 1)
            lines += [f"    W = torch.zeros(({s['Mp']}, {s['Np']}), dtype={torch_w}, device='cuda')",
                      f'    _slice_cutile_launch(kernel_{i}, {grid!r}, (*_INPUTS[{i}], W{consts}), options)',
                      f'    _slice_cutile_launch(epilogue_{i}, {egrid!r}, (W, out), options)']
        elif self.pad:
            lines += [f"    O = _sched_output(({s['Mp']}, {s['Np']}), {DTYPES[c['out_dt']].torch!r})",
                      f'    _slice_cutile_launch(kernel_{i}, {grid!r}, (*_INPUTS[{i}], O{consts}), options)',
                      f"    out.copy_(O[:{c['m']}, :{c['n']}])"]
        else:
            lines.append(f'    _slice_cutile_launch(kernel_{i}, {grid!r}, (*_INPUTS[{i}], out{consts}), options)')
        return '\n'.join(lines)

    def source(self):
        helper = self.helper_source()
        parts = ([helper] if helper else []) + [self.kernel()]
        if self.atomic:
            parts.append(self.epilogue_kernel())
        parts.append(self.launcher())
        return '\n\n\n'.join(parts)
