"""One-knob-at-a-time reduction of a failing slice program.

A failing knob assignment is reduced by resetting one knob at a time to its
simplest value and keeping the reset when the failure persists (ddmin at
knob granularity). The knobs left away from their simplest values form the
failure's core: two reproducers of one mechanism through different dtype
paths reduce to the same core, so the core, not the full assignment, names a
wrong-result mechanism (cf. test-case reduction for deduplication, Donaldson
et al., PLDI'21), and the scheduler can steer away from it.
"""
from . import SLICES, make_program

# Simplest value per knob; dtype-step knobs default to "no conversion".
SIMPLEST = {
    'pair': 0, 'tail': 'none', 'dynamic': 0, 'operand': 'const', 'values': 'small', 'warps': 4,
    'threads': 128, 'stage': 'fragment', 'shape': None, 'kind': None, 'axis': 0, 'keep': 0,
    'reverse': 0, 'clear': 1, 'scope': 'fragment', 'batch': 1, 'nanprop': 0, 'dst': 'inplace',
    'mma_dt': 'f16', 'trans_a': 0, 'trans_b': 0, 'acc': 'f32', 'm': 32, 'n': 32, 'k': 32,
    'kloop': 1, 'stages': 1, 'acc_mode': 'ret', 'prec': 'ieee', 'bm': 64, 'bn': 64, 'bk': 32,
    'gm': 1, 'gn': 1, 'gk': 1, 'areg': 0, 'kpack': 1, 'policy': 'Square', 'loop': 'pipelined',
    'clear_accum': 0, 'op': 'add', 'blocks': 1, 'slots': 16, 'contention': 'mod', 'mask': 0,
    'sem': 'relaxed', 'in_dt': 'f32', 'via': 'none', 'mix': 'wide', 'rows': 1, 'mode': 'rtne', 'block': 128,
    'cfg_occupancy': 0, 'cfg_ctas': 1, 'cfg_worker_warps': 0, 'cfg_pdl': 'none', 'cfg_static': 0,
    'cfg_emi': 'none', 'cfg_opt_extra': 'none', 'cfg_pass2': 'none', 'cfg_amd2': 'none', 'opt': 3, 'lat': 0, 'tma': 'auto',
    'split': 1, 'tloop': 1, 'promote': 0, 'scalars': 0,
    'causal': 0, 'qtail': 0, 'ktail': 0, 'nnz': 1, 'bound': 'full', 'kmode': 'trans', 'pmode': 'cast',
    'amode': 'scale', 'div': 'ieee',
}
# Cheap, rarely essential knobs first; the operation-defining ones last.
# Conversions are reset front to back: a reset step's conversion moves to
# the next step, then to the output store, where one conversion remains.
ORDER = ('cfg_target', 'cfg_emi', 'cfg_amd2', 'cfg_amd', 'cfg_pass2', 'cfg_pass', 'cfg_opt_extra', 'cfg_maxnreg',
         'cfg_fusion', 'cfg_stages', 'cfg_ftz',
         'cfg_occupancy', 'cfg_ctas', 'cfg_worker_warps', 'cfg_pdl', 'cfg_static', 'pair', 'warps2', 'threads2',
         'opt2', 'opt', 'lat', 'tma',
         'scalars', 'promote', 'split', 'tloop',
         # cuTile-only forms of the atomic, memory, round and math slices
         # (reset to their first value, the default form)
         'ldmo', 'stmo', 'mscope', 'trim', 'walk', 'steps', 'gridc', 'org', 'shift', 'bcast', 'colform', 'swapform',
         'skip', 'branch', 'old', 'upd', 'load', 'cast', 'idx_dt', 'oob', 'iters', 'dest', 'form', 'bounds',
         'pad', 'then', 'mode2', 'vmode', 'spell', 'twin', 'ftz', 'ydt', 'rmode',
         'tail', 'dynamic', 'operand', 'values', 'warps', 'threads',
         'post2_op', 'post1_op', 'pre3_op', 'pre2_op', 'pre1_op', 'pre1_dt', 'pre2_dt', 'pre3_dt',
         'post1_dt', 'post2_dt', 'out_dt', 'stage', 'scope', 'batch', 'nanprop', 'dst', 'keep', 'clear',
         'shape', 'axis', 'reverse', 'sem', 'mask', 'contention', 'slots', 'blocks', 'n',
         'via', 'rows', 'cols', 'axis_flip', 'dyn_stride', 'regime', 'layout', 'block', 'mix', 'mode', 'yform', 'widen',
         'hint', 'cache', 'evict', 'volatile', 'scache', 'sevict', 'coalesced', 'disable_tma', 'padding',
         'fill', 'transform', 'grid', 'origin', 'row_pad', 'col_extent', 'row_extent', 'view', 'tile', 'access',
         'store', 'op3', 'arg3', 'scope3', 'op2', 'arg2', 'scope2', 'op1', 'arg1', 'scope1', 'source',
         'inner', 'ws', 'flatten', 'disallow', 'unroll', 'sched', 'order', 'accform', 'addr', 'dyn', 'coef',
         'trips', 'inputs', 'stage_in', 'body',
         'nnz', 'qtail', 'ktail', 'bound', 'div', 'kmode', 'pmode', 'amode', 'causal', 'sq', 'sk', 'd',
         'acc_mode', 'kloop', 'stages', 'loop', 'kpack', 'areg', 'policy', 'clear_accum', 'gm', 'gn',
         'gk', 'm', 'k', 'bm', 'bn', 'bk', 'trans_a', 'trans_b', 'prec', 'acc', 'mid_stage', 'stage2', 'stage3',
         'kind', 'core_dt', 'op', 'acc_dt', 'in_dt', 'dt', 'mma_dt', 'fn')

# cuTile layout and loop knobs: spelling and hint knobs right after the
# configuration knobs (the target stays first), the early exit last
_AFTER_CONFIG = ORDER.index('cfg_static') + 1
ORDER = (ORDER[:_AFTER_CONFIG] + ('check', 'chk', 'carry', 'cmp', 'iloop', 'ybase', 'sink', 'helper', 'style3',
                                  'style2', 'style1', 'lorder') + ORDER[_AFTER_CONFIG:] + ('exit',))
# schedule slice: the coordinated mutation first, then spellings, then the
# decisions of the schedule (mapping last but one), then the product itself
_BEFORE_TAIL = ORDER.index('tail')
ORDER = (ORDER[:_BEFORE_TAIL] + ('mut', 'mut_pick', 'hints', 'sconst', 'tview', 'rorder', 'panel', 'swz', 'ld',
                                 'consts', 'idx', 'helper', 'fastacc', 'dq', 'mform',
                                 'a_view', 'b_view', 'tr_at', 'atom', 'init', 'epi', 'scale_at',
                                 'a_copy', 'b_copy', 'a_path', 'b_path', 'pipe', 'a_major',
                                 'b_major', 'progs', 'group', 'splits', 'map', 'ascale')
         + ORDER[_BEFORE_TAIL:])


def simplest(slice_, knob, params, plan):
    """The simplest value of knob in the current assignment, or None."""
    space = slice_.space(plan['backend'])
    if knob not in space:
        return None
    own = slice_.SIMPLEST.get(knob)
    if isinstance(own, dict):
        own = own.get(plan['backend'])
    if own is not None and own in space[knob]:
        return own
    if knob.endswith('_op'):
        return 'none'
    if knob in ('warps2', 'threads2', 'opt2'):
        return params[knob[:-1]]
    if knob[:3] in ('pre', 'pos') and knob.endswith('_dt'):
        steps = plan['pre'] if knob.startswith('pre') else plan['post']
        index = int(knob[-4]) - 1
        return steps[index][1] if index < len(steps) else None
    if knob == 'out_dt':
        return plan.get('final_dt', plan.get('out_dt'))
    if knob == 'core_dt':
        return plan['pre'][-1][2] if plan['pre'] else plan['in_dt']
    if knob == 'scope' and 'sem' in space:
        return 'gpu'
    value = SIMPLEST.get(knob)
    return space[knob][0] if value is None else value


def minimize(program, still_fails, budget=28):
    """(reduced program, core, tests used); still_fails runs one test."""
    slice_ = SLICES[program.slice]
    current = program
    used = 0
    tried = set()
    for _ in range(3):  # until a pass keeps nothing, budget permitting
        before = current
        for knob in ORDER:
            if used >= budget:
                break
            params = dict(current.params)
            if knob not in params:
                continue
            plan = slice_.legalize(dict(params), current.backend)
            value = simplest(slice_, knob, params, plan)
            if value is None or value == params[knob]:
                continue
            params[knob] = value
            candidate = make_program(current.slice, params, current.backend)
            key = tuple(sorted(candidate.params.items()))
            if candidate.params == current.params or key in tried:
                continue
            tried.add(key)
            used += 1
            if still_fails(candidate):
                current = candidate
        if current is before or used >= budget:
            break
    return current, core(current), used


def core(program):
    """Knobs of a (reduced) program that it could not do without: those away
    from their simplest value whose reset changes the legalized program. A
    knob that legalization forces (a TileLang thread count the tile size
    dictates, a stage the slice fixes) is not part of the core."""
    slice_ = SLICES[program.slice]
    params = dict(program.params)
    plan = slice_.legalize(dict(params), program.backend)
    kept = {}
    for knob, value in sorted(params.items()):
        simple = simplest(slice_, knob, params, plan)
        if knob in ('warps2', 'threads2', 'opt2') and not params.get('pair'):
            continue
        if simple is None:
            kept[knob] = value
        elif simple != value:
            reset = dict(params, **{knob: simple})
            slice_.legalize(reset, program.backend)
            if reset != params:
                kept[knob] = value
    return kept


def signature(program):
    """Canonical name of a reduced program: its executed dtype path (input
    dtype, operations, conversions, output conversion) and its other core
    knobs. A conversion spelled at the first chain step or at the output
    store is one conversion here, so both reductions get one name."""
    slice_ = SLICES[program.slice]
    params = dict(program.params)
    plan = slice_.legalize(dict(params), program.backend)
    if 'pre' not in plan:  # a slice without an elementwise chain
        return f"{program.slice} " + ' '.join(f'{k}={v}' for k, v in sorted(core(program).items()))
    path = [plan['in_dt']]

    def steps(chain):
        for op, dtype, target, source, _ in chain:
            if op != 'none':
                path.append(op + ('(y)' if source in ('input', 'implicit') else ''))
            if target != dtype:
                path.append('>' + target)
    steps(plan['pre'])
    path.append('|')
    steps(plan['post'])
    if plan['out_dt'] != plan.get('final_dt', plan['out_dt']):
        path.append('>' + plan['out_dt'])
    chain = {'in_dt', 'out_dt'} | {k for k in params if k[:3] in ('pre', 'pos') and k[-3:] in ('_op', '_dt')}
    knobs = ' '.join(f'{k}={v}' for k, v in sorted(core(program).items()) if k not in chain)
    return f"{program.slice} {' '.join(path)} {knobs}".strip()


def matches(params, kept):
    """True when `params` matches every knob in `kept` (symmetric on cfg_pass/cfg_pass2 and cfg_amd/cfg_amd2)."""
    from .knob_schema import SYMMETRIC_KNOB_PAIRS

    sym_sets = {}
    for a, b in SYMMETRIC_KNOB_PAIRS:
        vals = {params.get(a, 'none'), params.get(b, 'none')} - {'none', None}
        sym_sets[a] = vals
        sym_sets[b] = vals
    for k, v in kept.items():
        if k in sym_sets and v not in ('none', None):
            if v not in sym_sets[k]:
                return False
        elif params.get(k) != v:
            return False
    return True
