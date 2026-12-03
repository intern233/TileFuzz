"""Feature-slice generation (FFTG-style focused generators per DSL feature).

Each slice owns a discrete knob space. A program is a legalized assignment
of its knobs; tilefuzz/slices/scheduler.py chooses slices and knob
assignments by interaction coverage and estimated bug-species discovery.
"""
from .cast import CastSlice
from .reduce import ReduceSlice
from .scan import ScanSlice
from .gemm import GemmSlice
from .atomic import AtomicSlice
from .round import RoundSlice
from .mathfn import MathSlice
from .layout import LayoutSlice
from .loop import LoopSlice
from .memory import MemorySlice
from .attention import AttentionSlice
from .attnbwd import AttnbwdSlice
from .edge import EdgeSlice
from .schedule import ScheduleSlice
from .dynshape import DynShapeSlice
from .thread import ThreadSlice
from .compose import ComposeSlice
from .scaled import ScaledSlice
from .warp import WarpSlice
from .conv import ConvSlice
from .gmm import GmmSlice
from .wspec import WspecSlice
from .decode import DecodeSlice
from .bsparse import BsparseSlice
from .pyfront import PyfrontSlice
from .linattn import LinattnSlice
from .moe import MoeSlice
from .gluon import GluonSlice
from .tlayout import TlayoutSlice
from .special import SpecialSlice
from .strided import StridedSlice
from .base import drop_inert_configs, pdl_rewrite
from .emi import emi_rewrite
from .conv import conv_dims

SLICES = {s.name: s for s in (CastSlice(), ReduceSlice(), ScanSlice(), GemmSlice(), AtomicSlice(), RoundSlice(),
                              MathSlice(), LayoutSlice(), LoopSlice(), MemorySlice(), AttentionSlice(),
                              EdgeSlice(), ScheduleSlice(), DynShapeSlice(), ThreadSlice(), ComposeSlice(),
                              WarpSlice(), ScaledSlice(), ConvSlice(), GmmSlice(), WspecSlice(), DecodeSlice(), BsparseSlice(), PyfrontSlice(),
                              LinattnSlice(), MoeSlice(), GluonSlice(), TlayoutSlice(), AttnbwdSlice(),
                              SpecialSlice(), StridedSlice())}


def available(backend, names=None):
    chosen = [n for n in (names or SLICES) if n in SLICES and backend in SLICES[n].backends]
    if names and len(chosen) != len(names):
        unknown = sorted(set(names) - set(chosen))
        raise ValueError(f'Unknown or unsupported slices for {backend}: {unknown}')
    return chosen


def validate_program(program):
    if program.slice not in SLICES:
        raise ValueError('Unknown slice: ' + str(program.slice))
    slice_ = SLICES[program.slice]
    if program.backend not in slice_.backends:
        raise ValueError(f'Slice {program.slice} does not support backend {program.backend!r}')
    params = dict(program.params)
    slice_.legalize(params, program.backend)
    drop_inert_configs(params)
    if params != program.params:
        raise ValueError('Slice parameters are not a legalized assignment')


def make_program(name, params, backend):
    """Legalize params (in place on a copy) and wrap them as a program."""
    from tilefuzz.program import SliceProgram
    params = dict(params)
    # Legalization should be idempotent; iterate to a fixed point so a slice
    # that is not stays emittable instead of failing in emit.
    for _ in range(4):
        before = dict(params)
        SLICES[name].legalize(params, backend)
        drop_inert_configs(params)
        if params == before:
            break
    else:
        raise ValueError(f'Slice {name} parameters do not reach a legalized fixed point')
    return SliceProgram(name, params, backend)


def emit_slice(program, config):
    code = SLICES[program.slice].emit(program, config)
    code = emi_rewrite(code, program.params.get('cfg_emi', 'none'), program.backend)
    if program.backend in ('cutile', 'triton'):
        code = pdl_rewrite(code, program.params.get('cfg_pdl', 'none'), program.backend)
    return code


def slice_origin(program):
    """The focus of a slice program, separating wrong-result mechanisms that
    share the checker's message: its core knobs and dtype path."""
    p = program.params
    if program.slice == 'special':
        return f"special {p['op']} {p['dt']}>{p['out_dt']} {p['regime']} n{p['n']}"
    if program.slice == 'strided':
        return f"strided {p['layout']} {p['op']} {p['dt']}>{p['out_dt']} {p['rows']}x{p['cols']} dyn={p['dyn_stride']}"
    if program.slice == 'gemm':
        return f"gemm {p['mma_dt']}>{p['acc']} tA{p['trans_a']} tB{p['trans_b']}"
    if program.slice == 'atomic':
        return f"atomic {p['op']} {p['in_dt']} {p['contention']} slots{p['slots']}"
    if program.slice == 'round':
        return f"round {p['src']}>{p['via']}>{p['dst']} {p.get('mode', 'rtne')}"
    if program.slice == 'special':
        features.add(f"path:special {params['op']}@{params['dt']}>{params['out_dt']}")
        features.add(f"path:special regime={params['regime']} n={params['n']}")
        return features
    if program.slice == 'strided':
        features.add(f"path:strided {params['layout']}@{params['op']} {params['dt']}>{params['out_dt']}")
        features.add(f"path:strided {params['rows']}x{params['cols']} dyn={params['dyn_stride']}")
        return features
    if program.slice == 'math':
        return f"math {p['fn']} {p['in_dt']} {p['values']}" + (' widen' if p['widen'] else '')
    if program.slice == 'layout':
        ops = ','.join(p[f'op{i}'] for i in (1, 2, 3) if p[f'op{i}'] != 'none')
        return f"layout {p['source']} {p['dt']} {ops}".strip()
    if program.slice == 'loop':
        return f"loop {p['loop']} {p['body']} {p['in_dt']}>{p['acc_dt']}"
    if program.slice == 'memory':
        return f"memory {p['access']} {p['dt']} {p['view']} mask={p['mask']}"
    if program.slice == 'edge':
        return f"edge {p['case']} {p['dt']}"
    if program.slice == 'schedule':
        loop = p.get('pipe', p.get('kloop'))
        return f"schedule {p['kind']} {p['mma_dt']}>{p['acc']} map={p['map']} loop={loop} mut={p['mut']}"
    if program.slice == 'scaled':
        return f"scaled {p['fa']}{'*s' if p['sa'] else ''} x {p['fb']}{'*s' if p['sb'] else ''} kloop={p['kloop']}"
    if program.slice == 'gmm':
        return (f"gmm {p['lookup']} {p['dt']}>{p['out_dt']} sizes={p['sizes']} tB{p['trans_b']}")
    if program.slice == 'pyfront':
        forms = ','.join(f"{p[f'step{i}_form']}:{p[f'step{i}_op']}" for i in range(1, p['steps'] + 1))
        return f"pyfront {forms} {p['dt']}"
    if program.slice == 'bsparse':
        return (f"bsparse {p['kind']} {p['mode']}:{p.get('stage', 'global')} {p['mdt']} {p['dt']}>{p['out_dt']} "
                f"causal{p['causal']}")
    if program.slice == 'gluon':
        ops = ','.join(f"{p[f'op{i}']}@{p[f'l{i}']}" for i in range(1, p['steps'] + 1))
        return f"gluon {ops} {p['dt']}>{p['out_dt']} load={p['l0']} store={p['ls']}"
    if program.slice == 'tlayout':
        chain = ','.join(f"{p[f'op{i}']}@{p[f's{i}']}" for i in range(1, p['steps'] + 1))
        return f"tlayout {chain} {p['dt']} load={p['load']} store={p['store']}"
    if program.slice == 'moe':
        return (f"moe E{p['experts']} k{p['k']} {p['ldt']}>{p['out_dt']} vals={p['vals']} w={p['wmode']} "
                f"tie={p['tie']} sel={p.get('sel', 'explicit')}")
    if program.slice == 'linattn':
        return (f"linattn {p['form']} {p['layout']} {p['dt']}>{p['out_dt']} lens={p['lens']} kt={p['kt']} "
                f"order={p['order']}")
    if program.slice == 'decode':
        return (f"decode {p['layout']}:{p['gather']} {p['dt']}>{p['out_dt']} lens={p['lens']} "
                f"S{p['splits']} {p['combine']}")
    if program.slice == 'wspec':
        return f"wspec {p['form']} {p['copy']} {p['dt']}>{p['out_dt']} prod{p['prod']} tB{p['trans_b']}"
    if program.slice == 'conv':
        how = p.get('gather', 'ptr')
        return (f"conv {how} {p['dt']}>{p['out_dt']} k{p['ks']}s{p['stride']}d{p['dil']}p{p['pad']} "
                f"tW{p['trans_w']}")
    if program.slice == 'compose':
        ops = ','.join(p[f'op{i}'] for i in range(1, 5) if p[f'op{i}'] != 'none')
        return f"compose {ops} {p['in_dt']}>{p['out_dt']} store={p['store']}"
    if program.slice == 'warp':
        ops = '>'.join(p[f'op{i}'] for i in (1, 2, 3) if p[f'op{i}'] != 'none')
        return f"warp {ops} {p['dt']} hold={p['hold']} threads={p['threads']}"
    if program.slice == 'thread':
        return f"thread {p['red']} {p['dt']}>{p['out_dt']} tdim={p['tdim']} load={p['load']}"
    if program.slice == 'dynshape':
        return f"dynshape {p['kind']} {p['dt']}>{p['out_dt']} dyn={p['dyn']} rt={p['rt']}"
    if program.slice == 'attnbwd':
        return (f"attnbwd {p['grad']} {p['dt']}>{p['out_dt']} causal{p['causal']} "
                + ' '.join(f'{k}={p[k]}' for k in ('tmode', 'pmode', 'acc', 'stage', 'loop') if k in p))
    if program.slice == 'attention':
        return (f"attention {p['dt']}>{p['out_dt']} causal{p['causal']} "
                + ' '.join(f'{k}={p[k]}' for k in ('kmode', 'pmode', 'amode', 'loop') if k in p))
    path = '>'.join([p['in_dt']] + [p[f'pre{i}_dt'] for i in (1, 2, 3) if f'pre{i}_dt' in p])
    ops = ','.join(p[f'pre{i}_op'] for i in (1, 2, 3) if p.get(f'pre{i}_op', 'none') != 'none')
    if program.slice in ('reduce', 'scan'):
        return f"{program.slice} {p['kind']} {p['core_dt']} ax{p['axis']} from {path} {ops}".strip()
    return f"cast {path}>{p['out_dt']} {ops}".strip()


def path_features(program):
    """Position-free features of the executed program (see
    _path_features), plus the compilation target when it is not the GPU in
    use: a defect of one backend's lowering recurs across its programs."""
    features = _path_features(program)
    target = program.params.get('cfg_target', 'native')
    if target != 'native':
        features.add(f'path:target {target}')
    return features


def _path_features(program):
    """Position-free features of the executed program: every operation with
    the dtype it computes in, every conversion as a source>target pair and
    the core operation, wherever in the chain they occur. A defect in one
    conversion is reached from any chain position; knob features name the
    position and cannot generalize across them."""
    slice_ = SLICES[program.slice]
    params = dict(program.params)
    plan = slice_.legalize(params, program.backend)
    features = set()

    def conversion(source, target):
        if source != target:
            features.add(f'path:conv {source}>{target}')

    def chain(steps):
        for op, dtype, target, _, _ in steps:
            if op != 'none':
                features.add(f'path:op {op}@{dtype}')
            conversion(dtype, target)
    if program.slice == 'special':
        features.add(f"path:special {params['op']}@{params['dt']}>{params['out_dt']}")
        features.add(f"path:special regime={params['regime']} n={params['n']}")
        return features
    if program.slice == 'strided':
        features.add(f"path:strided {params['layout']}@{params['op']} {params['dt']}>{params['out_dt']}")
        features.add(f"path:strided {params['rows']}x{params['cols']} dyn={params['dyn_stride']}")
        return features
    if program.slice == 'math':
        fn = plan['fn']
        features.add(f"path:math {params['fn']}@{params['in_dt']}")
        features.add(f'path:sem {fn.sem}:{fn.mode}@{params["in_dt"]}>{plan["store"]}')
        return features
    if program.slice == 'layout':
        source = f"{plan['source']}@{plan['in_dt']}"
        features.add(f'path:layout-source {source}')
        previous = plan['source']
        for step in plan['steps']:
            features.add(f"path:layout {step['op']}@{step['dt']}")
            features.add(f"path:layout {previous}>{step['op']}")
            if 'scope' in step:
                features.add(f"path:layout {step['op']}>{step['scope']}")
            previous = step['op']
        conversion(plan['final_dt'], plan['out_dt'])
        return features
    if program.slice == 'loop':
        options = [k for k in ('stages', 'unroll', 'flatten', 'disallow', 'ws', 'sched', 'inner') if params.get(k)
                   not in (None, 0, 'none')]
        features.add(f"path:loop {params['loop']}>{plan['body']}@{plan['acc_dt']}")
        for option in options:
            features.add(f"path:loop {params['loop']}+{option}={params[option]}")
        if 'addr' in params:
            features.add(f"path:loop addr={params['addr']}>{plan['body']}")
        conversion(plan['in_dt'], plan['acc_dt'])
        return features
    if program.slice == 'memory':
        features.add(f"path:memory {params['access']}@{params['dt']}")
        features.add(f"path:memory {params['access']}>{params['view']}>{params['mask']}")
        for knob in ('hint', 'cache', 'evict', 'scache', 'sevict', 'coalesced', 'padding', 'transform'):
            if params.get(knob) not in (None, 'none', 0, 'zero'):
                features.add(f"path:memory {params['access']}+{knob}={params[knob]}")
        return features
    if program.slice == 'edge':
        features.add(f"path:edge {params['case']}@{params['dt']}")
        return features
    if program.slice == 'schedule':
        # the decisions a schedule is made of, each with the product it
        # computes; a coordinated mutation adds the decision it changes
        dot = f"{params['kind']}:{params['mma_dt']}>{params['acc']}"
        features.add(f'path:schedule {dot}')
        for knob in ('map', 'bound', 'scale_at', 'epi', 'pipe', 'kloop', 'access', 'a_path', 'b_path', 'a_copy',
                     'b_copy', 'init', 'atom', 'ws', 'load', 'mform', 'consts', 'dq', 'chk', 'idx', 'helper'):
            if knob in params:
                features.add(f"path:schedule {knob}={params[knob]}@{dot}")
        if 'stages' in params and (params.get('pipe') == 'pipelined' or 'kloop' in params):
            features.add(f"path:schedule stages={params['stages']}>{params['map']}")
        if plan['mutation']:
            features.add(f"path:schedule mutate {plan['mutation'][0]}")
        chain(plan['post'])
        conversion(plan['final_dt'], plan['out_dt'])
        return features
    if program.slice == 'scaled':
        features.add(f"path:scaled {params['fa']}x{params['fb']} sa{params['sa']} sb{params['sb']}")
        features.add(f"path:scaled k{params['k']} kloop{params['kloop']} acc={params['acc']} fast{params['fast']}")
        features.add(f"path:scaled tile {params['m']}x{params['n']} w{params['warps']} st{params['stages']}")
        return features
    if program.slice == 'gmm':
        look = params['lookup'] + (':' + params['scan'] if params.get('scan', 'range') != 'range' else '')
        features.add(f"path:gmm {look}@{params['dt']}>{params['out_dt']}")
        features.add(f"path:gmm sizes={params['sizes']} tB{params['trans_b']}")
        for knob in ('epi', 'loop', 'acc', 'policy'):
            if knob in params:
                features.add(f"path:gmm {look} {knob}={params[knob]}")
        if params['k'] % params['bk'] or params['n'] % params['bn']:
            features.add(f"path:gmm tails k{params['k'] % params['bk']} n{params['n'] % params['bn']}")
        return features
    if program.slice == 'pyfront':
        for i in range(1, params['steps'] + 1):
            form, op, opnd = params[f'step{i}_form'], params[f'step{i}_op'], params[f'step{i}_opnd']
            features.add(f"path:pyfront {form}@{op}:{opnd}")
            features.add(f"path:pyfront {form}@{params['dt']}")
            if i > 1:
                features.add(f"path:pyfront {params[f'step{i - 1}_form']}>{form}")
        return features
    if program.slice == 'bsparse':
        how = f"{params['kind']}:{params['mode']}"
        features.add(f"path:bsparse {how}@{params['dt']}>{params['out_dt']}")
        features.add(f"path:bsparse {how} mdt={params['mdt']} order={params['order']} density={params['density']}")
        for knob in ('stage', 'loop', 'stages', 'epi', 'causal'):
            if knob in params:
                features.add(f"path:bsparse {how} {knob}={params[knob]}")
        return features
    if program.slice == 'gluon':
        previous = params['l0']
        for i in range(1, params['steps'] + 1):
            op, lay = params[f'op{i}'], params[f'l{i}']
            features.add(f'path:gluon {op}@{lay}')
            features.add(f'path:gluon convert {previous}>{lay}')
            if op in ('smem', 'smemT', 'halves', 'mma'):
                features.add(f"path:gluon {op} shared={params[f's{i}']}")
            if op == 'mma':
                features.add(f"path:gluon mma {params['mdt']} warps={plan['mma_warps']}")
            previous = lay
        if params['ls'] != 'same':
            features.add(f"path:gluon convert {previous}>{params['ls']}")
        features.add(f"path:gluon tile {params['bm']}x{params['bn']} w{params['warps']} mask={params['mask']}")
        features.add(f"path:gluon io {params['dt']}>{params['out_dt']}")
        return features
    if program.slice == 'tlayout':
        def layout(i):
            return params[f'f{i}'] if params[f's{i}'] == 'frag' else 'shared:' + params[f'h{i}']
        previous = layout(0)
        for i in range(1, params['steps'] + 1):
            op = params[f'op{i}']
            features.add(f'path:tlayout {op}@{layout(i)}')
            features.add(f'path:tlayout {previous}>{layout(i)}')
            previous = layout(i)
        features.add(f"path:tlayout tile {params['bm']}x{params['bn']} t{params['threads']} {params['dt']}")
        features.add(f"path:tlayout io load={params['load']} store={params['store']} first={layout(0)}")
        return features
    if program.slice == 'moe':
        how = f"{params.get('sel', 'explicit')}:{params['tie']}:{params['wmode']}"
        features.add(f"path:moe {how}@{params['ldt']}>{params['out_dt']}")
        features.add(f"path:moe {how} E{params['experts']} k{params['k']} vals={params['vals']} y={params['ylayout']}")
        features.add(f"path:moe {how} bt{params['bt']} d{params['d']} ydt={params['ydt']}")
        if 'loop' in params:
            features.add(f"path:moe {how} loop={params['loop']}")
        return features
    if program.slice == 'linattn':
        how = f"{params['form']}:{params['layout']}"
        features.add(f"path:linattn {how}@{params['dt']}>{params['out_dt']}")
        features.add(f"path:linattn {how} lens={params['lens']} kt={params['kt']} order={params['order']} "
                     f"mask={params['mask']}")
        features.add(f"path:linattn {how} bc{params['bc']} dk{params['dk']} bv{params['bv']}")
        for knob in ('pstage', 'scast', 'load', 'loop', 'stages', 'acc', 'ostore'):
            if knob in params:
                features.add(f"path:linattn {how} {knob}={params[knob]}")
        return features
    if program.slice == 'decode':
        how = f"{params['layout']}:{params['gather']}"
        features.add(f"path:decode {how}@{params['dt']}>{params['out_dt']}")
        features.add(f"path:decode {how} lens={params['lens']} S{params['splits']} {params['combine']}")
        features.add(f"path:decode {how} page{params['page']} bn{params['bn']} table={params['table']}")
        features.add(f"path:decode gqa grp{params['grp']} bh{params['bh']} hk{params['hk']}")
        for knob in ('loop', 'stages', 'div'):
            if knob in params:
                features.add(f"path:decode {how} {knob}={params[knob]}")
        return features
    if program.slice == 'wspec':
        form = f"{params['form']}:{params['copy']}"
        features.add(f"path:wspec {form}@{params['dt']}>{params['out_dt']}")
        for knob in ('loop', 'stages', 'prod', 'trans_b', 'epi', 'clear', 'spell'):
            features.add(f"path:wspec {form} {knob}={params[knob]}")
        features.add(f"path:wspec tile {params['bm']}x{params['bn']}x{params['bk']} kt{params['kt']}")
        return features
    if program.slice == 'conv':
        how = params.get('gather', 'ptr')
        features.add(f"path:convolution {how}@{params['dt']}>{params['out_dt']}")
        features.add(f"path:convolution {how} k{params['ks']} s{params['stride']} d{params['dil']} p{params['pad']}")
        _, _, m, kd = conv_dims(params)
        tails = ''.join(t for t, ragged in (('m', m % params['bm']), ('k', kd % params['bk']),
                                            ('n', params['f'] % params['bn'])) if ragged)
        features.add(f"path:convolution {how} tails={tails or 'none'}")
        for knob in ('wview', 'oview', 'epi', 'trans_w', 'loop', 'acc', 'prec', 'amask', 'store'):
            if knob in params:
                features.add(f"path:convolution {how} {knob}={params[knob]}")
        return features
    if program.slice == 'compose':
        previous = 'load:' + params['load']
        for i in range(1, 5):
            op = params[f'op{i}']
            if op == 'none':
                continue
            # TileLang steps name a scope; Triton/cuTile steps have none, so their
            # argument (sum/max, axis, layout round trip) takes its place
            where = params[f'scope{i}'] if f'scope{i}' in params else f"a{params[f'arg{i}']}"
            features.add(f"path:compose {op}@{where}")
            features.add(f"path:compose {previous}>{op}")
            previous = op
        features.add(f"path:compose {previous}>store:{params['store']}")
        return features
    if program.slice == 'warp':
        previous = 'load'
        for i in (1, 2, 3):
            op = params[f'op{i}']
            if op == 'none':
                continue
            features.add(f"path:warp {op}@{params['dt']} w={params[f'w{i}']}")
            features.add(f"path:warp {previous}>{op}")
            previous = op
        for knob in ('hold', 'syncw', 'lane', 'loop', 'tail'):
            features.add(f"path:warp {knob}={params[knob]}")
        return features
    if program.slice == 'thread':
        red = params['red']
        features.add(f"path:thread {red}@{params['dt']}>{params['out_dt']}")
        for knob in ('tdim', 'load', 'acc', 'cast', 'tk', 'repl', 'rloop'):
            features.add(f"path:thread {red} {knob}={params[knob]}")
        if params['ntail'] or params['ktail']:
            features.add(f"path:thread {red} tail n{params['ntail']}k{params['ktail']}")
        return features
    if program.slice == 'dynshape':
        kind = params['kind']
        features.add(f"path:dynshape {kind}@{params['dt']}>{params['out_dt']}")
        features.add(f"path:dynshape {kind} dyn={params['dyn']} rt={params['rt']}")
        for knob in ('loop', 'path', 'epi', 'front', 'trans_b', 'policy'):
            features.add(f"path:dynshape {kind} {knob}={params[knob]}")
        return features
    if program.slice == 'attnbwd':
        grad = params['grad']
        features.add(f"path:attnbwd {grad}@{params['dt']}>{params['out_dt']}")
        features.add(f"path:attnbwd {grad} causal={params['causal']} bound={params['bound']}")
        for knob in ('acc', 'tmode', 'pmode', 'stage', 'loop'):
            if knob in params:
                features.add(f"path:attnbwd {grad} {knob}={params[knob]}")
        if params['qtail'] or params['ktail']:
            features.add(f"path:attnbwd {grad} tail q{params['qtail']}k{params['ktail']}")
        return features
    if program.slice == 'attention':
        features.add(f"path:attention {params['dt']}>{params['out_dt']}")
        features.add(f"path:attention causal={params['causal']} bound={params['bound']}")
        for knob in ('kmode', 'pmode', 'amode', 'loop', 'policy'):
            if knob in params:
                features.add(f"path:attention {knob}={params[knob]}")
        if params['qtail'] or params['ktail']:
            features.add(f"path:attention tail q{params['qtail']}k{params['ktail']}")
        return features
    if program.slice == 'round':
        via = params['via']
        if via != 'none':
            conversion(params['src'], via)
        conversion(via if via != 'none' else params['src'], params['dst'])
        features.add(f"path:round {params.get('mode', 'rtne')}>{params['dst']}")
        return features
    chain(plan.get('pre', []))
    current = plan['pre'][-1][2] if plan.get('pre') else plan.get('in_dt')
    if program.slice in ('reduce', 'scan'):
        conversion(current, plan['core_dt'])
        features.add(f"path:{program.slice} {plan['kind']}@{plan['core_dt']}")
    elif program.slice == 'gemm':
        features.add(f"path:dot {params['mma_dt']}>{params['acc']}")
    elif program.slice == 'atomic':
        features.add(f"path:atomic {params['op']}@{params['in_dt']}")
    chain(plan.get('post', []))
    final = plan.get('final_dt', plan['post'][-1][2] if plan.get('post') else current)
    conversion(final, plan['out_dt'])
    if not features:  # a chain without operations or conversions copies its input
        features.add(f"path:copy {plan['in_dt']}")
    return features
