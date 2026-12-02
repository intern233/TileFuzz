"""Front-end language forms (cuTile, Triton).

cuTile compiles a Python subset: besides tile operations, a kernel may call
module-level helper functions (with keyword and default arguments, several
return values, nested calls, `**kwargs` forwarding), define closures that
capture kernel variables, pack and unpack tuples, read frozen dataclass
instances and Enum members, unroll loops with ct.static_iter, and branch on
compile-time constants (cuda-tile's tests: test_helper_function,
test_closure, test_dataclass, test_tuple, test_static_iter, test_enum,
test_dict, test_global_variables, test_constfold). The other slices write
flat kernel bodies, so this front end (name resolution, type inference,
inlining, constant folding, code motion) only sees straight-line code.

A program is a chain of 1-4 steps `x = op(x, b)` on a loaded tile x, with b
the second input tile y, y * c or a constant c, and op one of add, sub,
mul, max, min. Each step is spelled in one language form: inline, helper,
keyword/default-argument helper, nested helper, multi-return helper,
closure, tuple pack/unpack, dataclass field, Enum-selected branch,
constant-condition branch, **kwargs forwarding, ct.static_iter repetition,
or a Python range loop. The reference applies the same steps in float64;
inputs and constants are small integers and the chain is short, so the
result is exact in int32 and float32.

Runtime control flow (RUNTIME_FORMS): cutile-python main moved the HIR, the
hir2ir loop and the control-flow operations (Loop, IfElse, Break, Continue,
Return, the dummies of conditionally defined variables) to C++ (64fbf38).
These forms branch on the block id and on N, a runtime scalar argument of
the kernel: an if/else, a conditional expression, a chained comparison, a
while loop left by break or by its condition, a for loop with continue or
break, nested loops, early returns of a helper (also from inside a loop), a
loop-carried tuple, a variable assigned in both branches, one assigned and
read only inside its branch (undefined after it), a loop on a flag, and a
constant set before a break. The reference runs the same Python control
flow block by block with the same block id and N, so the kernel must
reproduce its paths exactly.

Triton (TRITON_FORMS): its front end (compiler/code_generator.py) turns the
same Python into scf.if / scf.while / scf.for, and an early return of a
helper into a branch between blocks; the other slices write flat kernel
bodies, so none of it was tested. Triton main reworked it in 2026: chained
comparisons (#12002), n-ary and/or that drop compile-time operands, while
conditions normalized to i1, loop-carried variables found by a dry run of
the loop body, signed loop bounds (#12350), keyword-only arguments
(#11418). It has no break, continue, return inside a loop, closures,
**kwargs or dataclass / Enum globals, so its forms drop those and add
keyword-only helper arguments, augmented assignment, the walrus operator, a
tuple comprehension, tl.range with loop_unroll_factor (a constant and a
runtime trip count), tl.condition(disable_licm), nested and/or, a chained
comparison whose first link is constant, a while loop inside a for loop
and a helper with an early return called inside a runtime loop. N is a
plain int argument, so Triton specializes N = 1 to a constant and marks
N = 0 divisible by 16: the same forms then fold differently.

TileLang (TILELANG_FORMS): on main, T.prim_func and T.macro come from the
eager front end (tilelang/language/eager: an AST rewrite of the kernel's
Python, then an IR builder), which lowers if / while / for over T.serial,
range and T.Pipelined with runtime break and continue (tirx.break_loop /
continue_loop), conditional expressions, and / or, chained comparisons,
augmented assignment, the walrus operator, comprehensions and Python
iterables, and expands macros. A step updates the fragment x element by
element in a T.Parallel loop; the forms wrap it in block-uniform control
flow on bid and N (a T.int32 kernel argument), or branch inside the loop
per element (ternary, condvar, undefvar, elemif). A macro cannot return
from control flow and a variable assigned in a branch must be a
T.alloc_var (both rejected by the front end with that advice), so the
early returns become macros returning an alloc_var set on every path
(earlyret, loopret, retloop), condvar assigns an alloc_var, and loop
counters and flags are alloc_vars.
"""
from .base import (CUTILE_OPT_LEVELS, GUARD, IMPORTS, Slice, legalize_cutile_configs, pair_variants,
                   triton_offsets)
from .dtypes import DTYPES

OPS = ('add', 'sub', 'mul', 'max', 'min')
RUNTIME_FORMS = ('rtif', 'ternary', 'chaincmp', 'whilebreak', 'whilecond', 'forcontinue', 'forbreak', 'nestedloop',
                 'earlyret', 'loopret', 'carrytuple', 'condvar', 'undefvar', 'whileflag', 'constloop')
# cuTile: loadif / loadelse reload Y with ct.load inside a runtime loop (under the trip-k branch, or every trip
# before an if / else), with the latency / allow_tma hints of the knobs ylat / ytma: loads in loops are what
# tileiras pipelines (no num_stages in cuTile). 2026-11-27, around the defects these forms found (a load in a
# branch of a runtime loop crashing libnvvm; a latency hint on loop loads failing tileiras 13.5) and the Tile IR
# 13.4 / 13.5 known issue on loaded tiles carried between iterations: loadcarry carries the loaded tile across trips
# (the next trip's load issued before the carried tile's last use), loadnest loads under an if of the inner of two
# runtime loops, loadwhile loads in a while loop left by break.
CUTILE_LOAD = ('loadif', 'loadelse', 'loadcarry', 'loadnest', 'loadwhile')
FORMS = ('inline', 'helper', 'kwhelper', 'default', 'nested', 'multiret', 'closure', 'tuple', 'dataclass', 'enum',
         'ifconst', 'kwargs', 'static_iter', 'range') + RUNTIME_FORMS + CUTILE_LOAD
# Triton: no break / continue / return in a loop (code_generator has no visit_Break), closure, **kwargs, dataclass
# or Enum global; the runtime forms below rewrite cuTile's loop exits as guarded steps
TRITON_RUNTIME_FORMS = ('rtif', 'ternary', 'chaincmp', 'whilecond', 'earlyret', 'carrytuple', 'condvar', 'undefvar',
                        'whileflag', 'forif', 'unrollif', 'nestedif', 'boolop', 'chainmix', 'forwhile', 'retloop',
                        'whilecount', 'condlicm', 'pipeloadif', 'pipeloadelse', 'pipeloadmask', 'pipeloadcarry',
                        'pipeloadnest')
# pipeloadif / pipeloadelse / pipeloadmask reload Y with tl.load every trip of a runtime tl.range(..., num_stages=S)
# loop: the load's mask depends on the trip (j < trips, or j == k for pipeloadmask) so it is not hoisted, and the
# software pipeliner turns it into cp.async stages (32-bit elements and wider) around the trip-k / if-else step.
# 2026-11-27: pipeloadcarry carries the loaded tile across the pipelined trips (prefetch: the next trip's load before
# the carried tile's use); pipeloadnest pipelines the inner of two tl.range loops (with pflat: the outer one
# flatten=True, which merges the nest into one pipelined loop)
PIPELOAD = ('pipeloadif', 'pipeloadelse', 'pipeloadmask', 'pipeloadcarry', 'pipeloadnest')
TRITON_FORMS = ('inline', 'helper', 'kwhelper', 'default', 'nested', 'multiret', 'tuple', 'ifconst', 'static_iter',
                'range', 'kwonly', 'augassign', 'walrus', 'listcomp', 'tlrange') + TRITON_RUNTIME_FORMS
# TileLang (eager front end): its own forms elemif (an if inside the T.Parallel loop), carryvar (an alloc_var
# counter carried through a T.serial loop), pipecontinue / pipeif (continue / an if in a runtime T.Pipelined loop),
# exprmacro (a macro returning an element expression) and unroll (T.unroll); pipecopyif / pipecopyelse /
# pipecopycont reload Y into a shared buffer every trip of a runtime T.Pipelined loop (an async-copy stage the
# software pipeliner splits into prologue / steady state / epilogue) and read it under if, if/else (1 or 2 trips)
# or continue (the last one is tl_pipelined_loop_exit_outside_loop: the continue lands outside the loop)
TILELANG_RUNTIME_FORMS = ('rtif', 'ternary', 'chaincmp', 'boolop', 'chainmix', 'whilebreak', 'whilecond', 'whileflag',
                          'whilecount', 'forcontinue', 'forbreak', 'nestedloop', 'forif', 'nestedif', 'forwhile',
                          'condvar', 'undefvar', 'constloop', 'earlyret', 'loopret', 'retloop', 'elemif', 'carryvar',
                          'pipecontinue', 'pipeif', 'pipecopyif', 'pipecopyelse', 'pipecopycont', 'pipecopynest',
                          'pipecopystage')
# 2026-11-27: pipecopynest pipelines the copy in a T.Pipelined loop nested in a runtime T.serial loop, the step
# under an if on both trip variables; pipecopystage is pipecopyif with the explicit order / stage annotation of the
# loop's two statements (copy at stage 0, step at stage 1)
PIPECOPY = ('pipecopyif', 'pipecopyelse', 'pipecopycont', 'pipecopynest', 'pipecopystage')
TILELANG_FORMS = ('inline', 'helper', 'kwhelper', 'default', 'nested', 'multiret', 'tuple', 'ifconst', 'static_iter',
                  'range', 'augassign', 'walrus', 'listcomp', 'exprmacro', 'unroll') + TILELANG_RUNTIME_FORMS
ALL_RUNTIME_FORMS = frozenset(RUNTIME_FORMS + TRITON_RUNTIME_FORMS + TILELANG_RUNTIME_FORMS + CUTILE_LOAD)
TWICE = ('static_iter', 'range', 'tlrange', 'unroll')   # forms that apply their step twice
EITHER = ('rtif', 'ternary', 'chaincmp', 'earlyret', 'loopret', 'constloop', 'boolop', 'chainmix')   # op or OTHER[op]
MAYBE = ('whilecond', 'forcontinue', 'carrytuple', 'undefvar', 'forif', 'unrollif', 'forwhile', 'condlicm',
         'elemif', 'carryvar', 'pipecontinue', 'pipeif', 'pipecopyif', 'pipecopycont', 'pipeloadif',
         'pipeloadmask', 'loadif', 'loadcarry', 'loadnest', 'loadwhile', 'pipeloadcarry', 'pipeloadnest',
         'pipecopynest', 'pipecopystage')  # op or not
OPNDS = ('y', 'c', 'yc')
SPELL = {'add': '{a} + {b}', 'sub': '{a} - {b}', 'mul': '{a} * {b}',
         'max': 'ct.maximum({a}, {b})', 'min': 'ct.minimum({a}, {b})'}
TORCH = {'add': '{a} + {b}', 'sub': '{a} - {b}', 'mul': '{a} * {b}',
         'max': 'torch.maximum({a}, {b})', 'min': 'torch.minimum({a}, {b})'}
# Triton's spelling; _while and _unrolled spell condlicm's loop condition and unrollif's loop (the reference and
# cuTile tables leave them plain)
TRITON_SPELL = {'add': '{a} + {b}', 'sub': '{a} - {b}', 'mul': '{a} * {b}',
                'max': 'tl.maximum({a}, {b})', 'min': 'tl.minimum({a}, {b})',
                '_while': 'tl.condition({c}, disable_licm=True)', '_unrolled': 'tl.range({n}, loop_unroll_factor=2)'}
TILELANG_SPELL = {'add': '{a} + {b}', 'sub': '{a} - {b}', 'mul': '{a} * {b}',
                  'max': 'T.max({a}, {b})', 'min': 'T.min({a}, {b})'}
AUGMENTED = {'add': '+=', 'sub': '-=', 'mul': '*='}
# the other op an Enum / constant branch would take
OTHER = {'add': 'sub', 'sub': 'add', 'mul': 'add', 'max': 'min', 'min': 'max'}
SHAPES = ((128,), (64,), (16, 32), (256,), (8, 8, 4))


class PyfrontSlice(Slice):
    name = 'pyfront'
    backends = ('cutile', 'triton', 'tilelang')
    SIMPLEST = {'steps': 1, 'step1_form': 'inline', 'step1_op': 'add', 'step1_opnd': 'y', 'dt': 'i32'}

    def space(self, backend):
        space = {'dt': ('i32', 'f32', 'f16', 'i16'), 'shape': tuple(range(len(SHAPES))), 'blocks': (2, 1, 3),
                 'steps': (2, 1, 3, 4)}
        if backend == 'triton':
            space['warps'] = space['warps2'] = (4, 1, 2, 8)
            space['pstages'] = (2, 3, 1)   # num_stages of the pipeload forms' tl.range
            space['pflat'] = (0, 1)   # pipeloadnest: flatten=True on the outer tl.range
        elif backend == 'tilelang':
            space['threads'] = space['threads2'] = (128, 32, 64, 256)
            # where x and y live: shared memory makes TileLang place the barriers around the control flow
            space['x_scope'] = space['y_scope'] = ('fragment', 'shared')
        else:
            space['opt'] = space['opt2'] = CUTILE_OPT_LEVELS
        # N, the runtime scalar argument the runtime forms branch on
        space.update({'pair': (0, 1), 'rt_n': (2, 1, 0, 3)})
        forms = {'triton': TRITON_FORMS, 'tilelang': TILELANG_FORMS}.get(backend, FORMS)
        for i in range(1, 5):
            space[f'step{i}_form'] = forms
            space[f'step{i}_op'] = OPS
            space[f'step{i}_opnd'] = OPNDS
            space[f'step{i}_c'] = (2, 3, -1, 1)
            space[f'step{i}_k'] = (1, 0, 2)   # the constant a runtime condition compares with
        space.update(self.config_space(backend))
        if backend == 'cutile':   # last, so the earlier knobs keep their order
            space['ylat'] = (0, 2, 9)   # latency hint of the load forms' ct.load (0: none)
            space['ytma'] = ('auto', 'off')
        return space

    def legalize(self, params, backend):
        space = self.space(backend)
        for knob, values in space.items():
            if params.get(knob) not in values:
                params[knob] = values[0]
        for knob in list(params):
            if knob not in space:
                del params[knob]
        p = params
        for i in range(1, 5):
            if i > p['steps']:
                for knob in ('form', 'op', 'opnd', 'c', 'k'):
                    p[f'step{i}_{knob}'] = space[f'step{i}_{knob}'][0]
                continue
            form, op = p[f'step{i}_form'], p[f'step{i}_op']
            if form == 'augassign' and op not in AUGMENTED:
                op = p[f'step{i}_op'] = 'add'   # no augmented max / min
            if op in ('max', 'min') and p[f'step{i}_opnd'] == 'c':
                p[f'step{i}_opnd'] = 'y'  # tile-tile max/min only
            if form in ('dataclass', 'default'):
                p[f'step{i}_opnd'] = 'c'  # the constant lives in the dataclass / default argument
                if op in ('max', 'min'):
                    p[f'step{i}_op'] = 'add'
            if form in PIPELOAD + CUTILE_LOAD and p[f'step{i}_opnd'] == 'c':
                p[f'step{i}_opnd'] = 'yc'   # the reloaded Y must be read, or the load is dead and nothing pipelines
            if form == 'condvar' and p[f'step{i}_opnd'] == 'c':
                # both branches assign a tile: a constant in one would merge into a runtime int
                p[f'step{i}_opnd'] = 'yc'
            if p[f'step{i}_opnd'] == 'y' and form != 'condvar':   # condvar's other branch reads y * c
                p[f'step{i}_c'] = 2
            if form not in ALL_RUNTIME_FORMS:
                p[f'step{i}_k'] = space[f'step{i}_k'][0]
        if not self.runtime(p):
            p['rt_n'] = space['rt_n'][0]   # no runtime branch: the kernel takes no N
        if 'pstages' in p and not any(p[f'step{i}_form'] in PIPELOAD for i in range(1, p['steps'] + 1)):
            p['pstages'] = space['pstages'][0]
        if 'pflat' in p and not any(p[f'step{i}_form'] == 'pipeloadnest' for i in range(1, p['steps'] + 1)):
            p['pflat'] = space['pflat'][0]
        if 'ylat' in p and not any(p[f'step{i}_form'] in CUTILE_LOAD for i in range(1, p['steps'] + 1)):
            p['ylat'], p['ytma'] = space['ylat'][0], space['ytma'][0]
        if backend == 'cutile':
            legalize_cutile_configs(p)
        if backend == 'tilelang':
            # TileLang lays a fragment out over all threads of the block: the thread count must divide its size
            size = 1
            for n in SHAPES[p['shape']]:
                size *= n
            for knob in ('threads', 'threads2'):
                if size % p[knob]:
                    p[knob] = max(t for t in (32, 64, 128, 256) if size % t == 0)
        pair_variants(p, backend)
        steps = self.steps(p)
        lo, hi = bounds(steps)
        limit = {'i32': 2 ** 24, 'f32': 2 ** 24, 'f16': 2048, 'i16': 2 ** 15 - 1}[p['dt']]
        if max(-lo, hi) > limit:
            p['dt'] = 'i32'
        return {'backend': backend, 'in_dt': p['dt'], 'out_dt': p['dt'], 'steps': steps,
                'pre': [], 'post': [], 'semantics': 'floor'}

    def steps(self, p):
        return [(p[f'step{i}_form'], p[f'step{i}_op'], p[f'step{i}_opnd'], p[f'step{i}_c'], p[f'step{i}_k'])
                for i in range(1, p['steps'] + 1)]

    @staticmethod
    def runtime(p):
        """True when a step branches on the block id and the runtime N."""
        return any(p[f'step{i}_form'] in ALL_RUNTIME_FORMS for i in range(1, p['steps'] + 1))

    def input_shapes(self, plan):
        return None

    # ---- harness ------------------------------------------------------------
    def emit(self, program, config):
        params = dict(program.params)
        backend = program.backend
        plan = self.legalize(params, backend)
        if params != program.params:
            raise ValueError('slice program parameters are not legalized')
        from .runtime import SOURCES
        seed = config.input_seed if config is not None else 0
        p = params
        shape = SHAPES[p['shape']]
        full = (shape[0] * p['blocks'],) + shape[1:]
        torch_dt = DTYPES[p['dt']].torch
        lines = [
            'import sys', 'import torch', IMPORTS[backend], 'from dataclasses import dataclass',
            'from enum import Enum', '', SOURCES, '', self.kernel_source(p, plan, backend), '',
            self.reference(p, plan['steps'], shape), '',
            'def main():',
            f'    seed = {seed!r}',
            f"    compile_only = _slice_target({p.get('cfg_target', 'native')!r}, {backend!r}, "
            f"{p.get('cfg_amd', 'none')!r})",
            f'    x = _slice_values({full!r}, -2, 2, 0, seed, 1)',
            f'    y = _slice_values({full!r}, -2, 2, 0, seed, 2)',
            "    print('TILESMITH_STAGE=reference', file=sys.stderr, flush=True)",
            '    expected = reference(x, y)',
            f'    X, Y = _slice_storage(x, {torch_dt!r}), _slice_storage(y, {torch_dt!r})',
            f'    for label, options in {self.variants(p, backend)!r}:',
            '        previous = None',
            '        for run in range(2):',
            f'            storage, out = _slice_output({full!r}, {torch_dt!r}, {GUARD})',
            "            print(f'TILESMITH_STAGE=execute:{label}:{run}', file=sys.stderr, flush=True)",
            '            try:',
            '                launch(X, Y, out, options)',
            '                torch.cuda.synchronize()',
            '            except Exception as exc:',
            '                _slice_reject(exc)',
            '                raise',
            '            if compile_only:',
            '                break',
            f'            guard = torch.cat([storage[:{GUARD}].float(), storage[-{GUARD}:].float()])',
            '            if not bool((guard == 7).all()):',
            "                raise RuntimeError(f'WRONG RESULT: output canary modified by slice=pyfront variant={label}')",
            '            if previous is not None and not torch.equal(_slice_bits(previous), _slice_bits(out)):',
            "                raise RuntimeError(f'WRONG RESULT: repeat determinism of slice=pyfront variant={label}')",
            "            _slice_compare(out, expected, f'slice=pyfront variant={label}')",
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

    def kernel_source(self, params, plan, backend):
        """The module-level helpers, the kernel and launch(): the harness
        without them is the same in both DSLs when the forms are (cross-DSL
        twins compare exactly that, twin.semantics)."""
        p = params
        shape = SHAPES[p['shape']]
        args = f"X, Y, out, {p['rt_n']}" if self.runtime(p) else 'X, Y, out'
        if backend == 'triton':
            module, kernel = self.triton_source(p, plan['steps'], shape)
            launch = f"    kernel[({p['blocks']},)]({args}, **options)"
        elif backend == 'tilelang':
            module, kernel = self.tilelang_source(p, plan['steps'], shape)
            launch = '\n'.join([
                "    key = (options['threads'], repr(sorted(options.get('pass_configs', {}).items())))",
                '    if key not in _KERNELS:',
                "        _KERNELS[key] = build(options['threads'], options.get('pass_configs'))",
                f"    _KERNELS[key]({args})"])
            kernel += '\n\n\n_KERNELS = {}\n'
        else:
            module, kernel = self.cutile_source(p, plan['steps'], shape)
            launch = f"    _slice_cutile_launch(kernel, ({p['blocks']}, 1, 1), ({args}), options)"
        return '\n'.join([module, '', kernel, '', 'def launch(X, Y, out, options):', launch])

    def cutile_source(self, p, steps, shape):
        module, body = [], []
        index = '(bid,' + ' 0,' * (len(shape) - 1) + ')'
        for i, (form, op, opnd, c, k) in enumerate(steps, 1):
            b = {'y': 'y', 'c': str(c), 'yc': f'y * {c}'}[opnd]
            spell = SPELL[op]
            if form in CUTILE_LOAD:
                hints = (f", latency={p['ylat']}" if p['ylat'] else '') + (', allow_tma=False' if p['ytma'] == 'off' else '')
                body += cutile_load_step(i, form, op, opnd, c, k, f'ct.load(Y, index={index}, shape={shape!r}{hints})')
            elif form in RUNTIME_FORMS:
                extra, lines = runtime_step(i, form, op, opnd, c, k, SPELL, KERNEL_OPERANDS, 'h')
                module += extra
                body += lines
            elif form == 'inline':
                body.append(f'x = {spell.format(a="x", b=b)}')
            elif form == 'helper':
                module += [f'def h{i}(a, b):', f'    return {spell.format(a="a", b="b")}', '']
                body.append(f'x = h{i}(x, {b})')
            elif form == 'kwhelper':
                module += [f'def h{i}(a, b):', f'    return {spell.format(a="a", b="b")}', '']
                body.append(f'x = h{i}(b={b}, a=x)')
            elif form == 'default':
                module += [f'def h{i}(a, b={c}):', f'    return {spell.format(a="a", b="b")}', '']
                body.append(f'x = h{i}(x)')
            elif form == 'nested':
                module += [f'def inner{i}(a, b):', f'    return {spell.format(a="a", b="b")}', '',
                           f'def h{i}(a, b):', f'    return inner{i}(a, b)', '']
                body.append(f'x = h{i}(x, {b})')
            elif form == 'multiret':
                module += [f'def h{i}(a, b):', f'    return {spell.format(a="a", b="b")}, b', '']
                body.append(f'x, _u{i} = h{i}(x, {b})')
            elif form == 'closure':
                body += [f'def f{i}(a):', f'    return {spell.format(a="a", b=b)}', f'x = f{i}(x)']
            elif form == 'tuple':
                body += [f't{i} = (x, {b})', f'a{i}, b{i} = t{i}', f'x = {spell.format(a=f"a{i}", b=f"b{i}")}']
            elif form == 'dataclass':
                module += ['@dataclass(frozen=True)', f'class P{i}:', f'    k: int = {c}', '']
                body += [f'p{i} = P{i}()', f'x = {spell.format(a="x", b=f"p{i}.k")}']
            elif form == 'enum':
                module += [f'class Mode{i}(Enum):', '    FIRST = 0', '    SECOND = 1', '',
                           f'MODE{i} = Mode{i}.SECOND', '']
                other = SPELL[OTHER[op]]
                body += [f'if MODE{i} == Mode{i}.SECOND:', f'    x = {spell.format(a="x", b=b)}', 'else:',
                         f'    x = {other.format(a="x", b=b)}']
            elif form == 'ifconst':
                module += [f'K{i} = {c}', '']
                other = SPELL[OTHER[op]]
                cond = f'K{i} > 0' if c > 0 else f'K{i} < 0'
                body += [f'if {cond}:', f'    x = {spell.format(a="x", b=b)}', 'else:',
                         f'    x = {other.format(a="x", b=b)}']
            elif form == 'kwargs':
                module += [f'def leaf{i}(a, b):', f'    return {spell.format(a="a", b="b")}', '',
                           f'def fwd{i}(f, **kwargs):', '    return f(**kwargs)', '']
                body.append(f'x = fwd{i}(leaf{i}, a=x, b={b})')
            elif form == 'static_iter':
                body += [f'for _j{i} in ct.static_iter(range(2)):', f'    x = {spell.format(a="x", b=b)}']
            else:  # range: a runtime loop carrying the tile
                body += [f'for _j{i} in range(2):', f'    x = {spell.format(a="x", b=b)}']
        kernel = ['@ct.kernel', 'def kernel(X, Y, OUT, N):' if self.runtime(p) else 'def kernel(X, Y, OUT):',
                  '    bid = ct.bid(0)',
                  f'    x = ct.load(X, index={index}, shape={shape!r})',
                  f'    y = ct.load(Y, index={index}, shape={shape!r})']
        kernel += ['    ' + line for line in body]
        kernel.append(f'    ct.store(OUT, index={index}, tile=x)')
        return '\n'.join(module), '\n'.join(kernel)

    def triton_source(self, p, steps, shape):
        """(module, kernel) in Triton: block bid holds the shape[0] rows from
        bid * shape[0] on, a contiguous run of prod(shape) elements."""
        module, body = [], []
        offs, _, _ = triton_offsets(shape, shape, False)
        size = 1
        for n in shape:
            size *= n
        for i, (form, op, opnd, c, k) in enumerate(steps, 1):
            b = KERNEL_OPERANDS[opnd].format(c=c)
            spell = TRITON_SPELL[op]
            do = spell.format(a='x', b=b)
            first = spell.format(a='a', b='b')
            if form in PIPELOAD:
                body += pipeload_step(i, form, op, opnd, c, k, p['pstages'], p.get('pflat', 0))
            elif form in ALL_RUNTIME_FORMS:
                extra, lines = runtime_step(i, form, op, opnd, c, k, TRITON_SPELL, KERNEL_OPERANDS, 'h')
                module += jit(extra)
                body += lines
            elif form == 'inline':
                body.append(f'x = {do}')
            elif form == 'helper':
                module += jit([f'def h{i}(a, b):', f'    return {first}', ''])
                body.append(f'x = h{i}(x, {b})')
            elif form == 'kwhelper':
                module += jit([f'def h{i}(a, b):', f'    return {first}', ''])
                body.append(f'x = h{i}(b={b}, a=x)')
            elif form == 'default':
                module += jit([f'def h{i}(a, b={c}):', f'    return {first}', ''])
                body.append(f'x = h{i}(x)')
            elif form == 'nested':
                module += jit([f'def inner{i}(a, b):', f'    return {first}', '',
                               f'def h{i}(a, b):', f'    return inner{i}(a, b)', ''])
                body.append(f'x = h{i}(x, {b})')
            elif form == 'multiret':
                module += jit([f'def h{i}(a, b):', f'    return {first}, b', ''])
                body.append(f'x, _u{i} = h{i}(x, {b})')
            elif form == 'tuple':
                body += [f't{i} = (x, {b})', f'a{i}, b{i} = t{i}', f'x = {spell.format(a=f"a{i}", b=f"b{i}")}']
            elif form == 'ifconst':   # a module-level tl.constexpr (a plain global is rejected)
                module += [f'K{i} = tl.constexpr({c})', '']
                other = TRITON_SPELL[OTHER[op]].format(a='x', b=b)
                cond = f'K{i} > 0' if c > 0 else f'K{i} < 0'
                body += [f'if {cond}:', f'    x = {do}', 'else:', f'    x = {other}']
            elif form == 'static_iter':
                body += [f'for _j{i} in tl.static_range(2):', f'    x = {do}']
            elif form == 'range':
                body += [f'for _j{i} in range(2):', f'    x = {do}']
            elif form == 'tlrange':   # the loop unroller on a constant trip count
                body += [f'for _j{i} in tl.range(2, loop_unroll_factor=2):', f'    x = {do}']
            elif form == 'kwonly':
                module += jit([f'def h{i}(a, *, b):', f'    return {first}', ''])
                body.append(f'x = h{i}(x, b={b})')
            elif form == 'augassign':
                body.append(f'x {AUGMENTED[op]} {b}')
            elif form == 'walrus':
                body.append(f'x = (t{i} := {do})')
            elif form == 'listcomp':   # a comprehension over a tuple of tuples, tuple targets (#11076)
                body.append(f'x = [{spell.format(a=f"a{i}", b=f"b{i}")} for a{i}, b{i} in ((x, {b}),)][0]')
            else:
                raise ValueError(f'pyfront form {form} has no Triton spelling')
        kernel = ['@triton.jit', 'def kernel(X, Y, OUT, N):' if self.runtime(p) else 'def kernel(X, Y, OUT):',
                  '    bid = tl.program_id(0)',
                  f'    offs = bid * {size} + {offs}',
                  '    x = tl.load(X + offs)',
                  '    y = tl.load(Y + offs)']
        kernel += ['    ' + line for line in body]
        kernel.append('    tl.store(OUT + offs, x)')
        return '\n'.join(module), '\n'.join(kernel)

    def tilelang_source(self, p, steps, shape):
        """(module, build()) in TileLang: block bid copies its shape[0] rows into
        the fragments x and y, every step updates x element by element in a
        T.Parallel loop (indices p0, p1, p2), and x is copied back."""
        dt = DTYPES[p['dt']].tilelang
        rows = shape[0]
        full = (rows * p['blocks'],) + shape[1:]
        region = f'bid * {rows}:(bid + 1) * {rows}' + ', :' * (len(shape) - 1)
        loop = Elementwise(shape, dt, region)
        module, body = [], []
        for i, (form, op, opnd, c, k) in enumerate(steps, 1):
            extra, lines = tilelang_step(i, form, op, opnd, c, k, loop)
            module += extra
            body += lines
        n = ', N: T.int32' if self.runtime(p) else ''
        tensor = f'T.Tensor({full!r}, "{dt}")'
        kernel = ['def build(threads, configs):',
                  '    @tilelang.jit(pass_configs=configs)',
                  '    def kern():',
                  '        @T.prim_func',
                  f'        def main(X: {tensor}, Y: {tensor}, OUT: {tensor}{n}):',
                  f"            with T.Kernel({p['blocks']}, threads=threads) as bid:",
                  f"                x = T.alloc_{p['x_scope']}({shape!r}, \"{dt}\")",
                  f"                y = T.alloc_{p['y_scope']}({shape!r}, \"{dt}\")"]
        if any(form in PIPECOPY for form, *_ in steps):   # the buffer the pipelined copies reload every trip
            kernel.append(f'                ys = T.alloc_shared({shape!r}, "{dt}")')
        kernel += [f'                T.copy(X[{region}], x)',
                   f'                T.copy(Y[{region}], y)']
        kernel += ['                ' + line for line in body]
        kernel += [f'                T.copy(x, OUT[{region}])',
                   '        return main',
                   '    return kern()']
        return '\n'.join(module), '\n'.join(kernel)

    def reference(self, p, steps, shape):
        """reference(x, y): the steps in float64 (exact: small integers), one
        block of shape[0] rows at a time, so the runtime forms take the same
        path as in the kernel for each block id (bid) and N."""
        module, body = [], []
        for i, (form, op, opnd, c, k) in enumerate(steps, 1):
            if form in ALL_RUNTIME_FORMS:
                extra, lines = runtime_step(i, form, op, opnd, c, k, TORCH, REFERENCE_OPERANDS, '_ref_h')
                module += extra
                body += lines
                continue
            b = REFERENCE_OPERANDS[opnd].format(c=c)
            for _ in range(2 if form in TWICE else 1):
                body.append(f"x = {TORCH[op].format(a='x', b=b)}")
        rows = shape[0]
        return '\n'.join(module + [
            'def _ref_block(x, y, bid, N):'] + ['    ' + line for line in body] + ['    return x', '', '',
            'def reference(x, y):',
            '    """The same steps in float64, block by block (exact: small integers)."""',
            f"    blocks = [_ref_block(x[b * {rows}:(b + 1) * {rows}], y[b * {rows}:(b + 1) * {rows}], b, {p['rt_n']})",
            f"              for b in range({p['blocks']})]",
            '    return torch.cat(blocks)'])


# The second operand of a step: the kernel spells the constant as an int, the
# float64 reference as a float.
KERNEL_OPERANDS = {'y': 'y', 'c': '{c}', 'yc': 'y * {c}'}
REFERENCE_OPERANDS = {'y': 'y', 'c': '{c}.0', 'yc': '(y * {c})'}


def pipeload_step(i, form, op, opnd, c, k, stages, flat=0):
    """Kernel lines of a Triton pipeload step: Y reloaded into yv<i> every
    trip of a runtime tl.range(..., num_stages=stages) loop under a mask that
    depends on the trip, and x = op(x, b) with b read from the reload."""
    b = {'y': f'yv{i}', 'c': str(c), 'yc': f'yv{i} * {c}'}[opnd]
    do = TRITON_SPELL[op].format(a='x', b=b)
    other = TRITON_SPELL[OTHER[op]].format(a='x', b=b)
    if form == 'pipeloadcarry':   # the loaded tile is loop-carried: the next trip's load comes before its use
        return [f'yv{i} = tl.load(Y + offs)', f'for j{i} in tl.range(N + 1, num_stages={stages}):',
                f'    nx{i} = tl.load(Y + offs, mask=j{i} < N + 1, other=0)', f'    if j{i} == {k}:',
                f'        x = {do}', f'    yv{i} = nx{i}']
    if form == 'pipeloadnest':   # the inner loop pipelined; flatten merges the nest
        outer = f'tl.range(N + 1, flatten=True)' if flat else 'tl.range(N + 1)'
        return [f'for j{i} in {outer}:', f'    for l{i} in tl.range(2, num_stages={stages}):',
                f'        yv{i} = tl.load(Y + offs, mask=l{i} < 2, other=0)',
                f'        if j{i} == {k} and l{i} == bid % 2:', f'            x = {do}']
    if form == 'pipeloadelse':
        trips = '(N + bid) % 2 + 1'
        return [f'for j{i} in tl.range({trips}, num_stages={stages}):',
                f'    yv{i} = tl.load(Y + offs, mask=j{i} < {trips}, other=0)',
                f'    if j{i} == bid % 2:', f'        x = {do}', '    else:', f'        x = {other}']
    mask = f'j{i} == {k}' if form == 'pipeloadmask' else f'j{i} < N + 1'
    return [f'for j{i} in tl.range(N + 1, num_stages={stages}):',
            f'    yv{i} = tl.load(Y + offs, mask={mask}, other=0)',
            f'    if j{i} == {k}:', f'        x = {do}']


def cutile_load_step(i, form, op, opnd, c, k, load):
    """Kernel lines of a cuTile load step: Y reloaded into yv<i> by `load`
    inside a runtime loop, under the trip-k branch (loadif) or every trip
    before an if / else on the block id (loadelse); x = op(x, b) reads it."""
    b = {'y': f'yv{i}', 'c': str(c), 'yc': f'yv{i} * {c}'}[opnd]
    do = SPELL[op].format(a='x', b=b)
    if form == 'loadcarry':   # the loaded tile carried across trips, the next load before its last use
        return [f'yv{i} = {load}', f'for j{i} in range(N + 1):', f'    nx{i} = {load}', f'    if j{i} == {k}:',
                f'        x = {do}', f'    yv{i} = nx{i}']
    if form == 'loadnest':   # under an if of the inner of two runtime loops
        return [f'for j{i} in range(N + 1):', f'    for l{i} in range(2):', f'        if j{i} == {k} and l{i} == bid % 2:',
                f'            yv{i} = {load}', f'            x = {do}']
    if form == 'loadwhile':   # every trip of a while loop left by break after the step
        return [f'j{i} = 0', f'while j{i} <= N:', f'    yv{i} = {load}', f'    if j{i} == {k}:', f'        x = {do}',
                '        break', f'    j{i} += 1']
    if form == 'loadelse':
        other = SPELL[OTHER[op]].format(a='x', b=b)
        return [f'for j{i} in range((N + bid) % 2 + 1):', f'    yv{i} = {load}', f'    if j{i} == bid % 2:',
                f'        x = {do}', '    else:', f'        x = {other}']
    return [f'for j{i} in range(N + 1):', f'    if j{i} == {k}:', f'        yv{i} = {load}', f'        x = {do}']


def condvar_other(opnd):
    """The operand condvar's second branch assigns: the other tile operand."""
    return 'y' if opnd == 'yc' else 'yc'


def runtime_step(i, form, op, opnd, c, k, table, operands, prefix):
    """(module lines, body lines) of step i in runtime form `form`: x = op(x, b)
    under conditions on the block id `bid` and the runtime scalar N (k is the
    step's constant). table spells the operations (SPELL for the kernel, TORCH
    for the reference), operands the second operand; prefix keeps the
    reference's module-level helpers apart from the kernel's."""
    b = operands[opnd].format(c=c)
    do = table[op].format(a='x', b=b)
    other = table[OTHER[op]].format(a='x', b=b)
    first, second = table[op].format(a='a', b='b'), table[OTHER[op]].format(a='a', b='b')
    module = []
    if form == 'rtif':
        body = [f'if (N + bid) % 3 != {k}:', f'    x = {do}', 'else:', f'    x = {other}']
    elif form == 'ternary':
        body = [f'x = {do} if N + bid > {k} else {other}']
    elif form == 'chaincmp':
        body = [f'if {k} <= N + bid < {k + 2}:', f'    x = {do}', 'else:', f'    x = {other}']
    elif form == 'whilebreak':   # leaves through break, after 1 or 2 trips
        body = [f'i{i} = 0', 'while True:', f'    if i{i} == (N + bid) % 2:', f'        x = {do}', '        break',
                f'    i{i} += 1']
    elif form == 'whilecond':   # leaves through its condition; op on trip k if there is one
        body = [f'i{i} = 0', f'while i{i} < N:', f'    if i{i} == {k}:', f'        x = {do}', f'    i{i} += 1']
    elif form == 'forcontinue':
        body = [f'for j{i} in range(N + 1):', f'    if j{i} != {k}:', '        continue', f'    x = {do}']
    elif form == 'forbreak':
        body = [f'for j{i} in range(3):', f'    if j{i} == (N + bid) % 3:', f'        x = {do}', '        break']
    elif form == 'nestedloop':   # break leaves the inner loop only
        body = [f'for j{i} in range(2):', f'    for l{i} in range(2):',
                f'        if j{i} == N % 2 and l{i} == bid % 2:', f'            x = {do}', '            break']
    elif form == 'earlyret':
        module = [f'def {prefix}{i}(a, b, n):', f'    if n > {k}:', f'        return {first}', f'    return {second}', '']
        body = [f'x = {prefix}{i}(x, {b}, N + bid)']
    elif form == 'loopret':   # returns from inside the loop, or after it when n % 3 == 2
        module = [f'def {prefix}{i}(a, b, n):', '    for j in range(2):', '        if j == n % 3:',
                  f'            return {first}', f'    return {second}', '']
        body = [f'x = {prefix}{i}(x, {b}, N + bid)']
    elif form == 'carrytuple':
        body = [f'acc{i} = (x, 0)', f'for j{i} in range(N + 1):', f'    v{i}, n{i} = acc{i}', f'    if n{i} == {k}:',
                f"        v{i} = {table[op].format(a=f'v{i}', b=b)}", f'    acc{i} = (v{i}, n{i} + 1)',
                f'x, _n{i} = acc{i}']
    elif form == 'condvar':
        alt = operands[condvar_other(opnd)].format(c=c)
        body = [f'if bid % 2 == {k % 2}:', f'    t{i} = {b}', 'else:', f'    t{i} = {alt}',
                f"x = {table[op].format(a='x', b=f't{i}')}"]
    elif form == 'undefvar':
        # t is defined in one branch only and read only there: cuTile's valid undefined variable (a read
        # under a second, identical `if` is rejected as "potentially undefined": the check is path-insensitive)
        body = [f'if (N + bid) % 2 == {k % 2}:', f'    t{i} = {do}', f'    x = t{i}']
    elif form == 'whileflag':
        body = [f'done{i} = False', f'while not done{i}:', f'    x = {do}', f'    done{i} = True']
    elif form == 'constloop':   # a constant assigned before each break selects the branch
        body = [f'm{i} = 0', 'while True:', f'    if N > {k}:', f'        m{i} = 1', '        break', f'    m{i} = 2',
                '    break', f'if m{i} == 1:', f'    x = {do}', 'else:', f'    x = {other}']
    # Triton's forms (no break / continue / return in a loop)
    elif form == 'forif':   # forcontinue without continue: the trip-k test guards the step
        body = [f'for j{i} in range(N + 1):', f'    if j{i} == {k}:', f'        x = {do}']
    elif form == 'unrollif':   # the same loop unrolled twice: a runtime trip count leaves a remainder
        loop = table.get('_unrolled', 'range({n})').format(n='N + 1')
        body = [f'for j{i} in {loop}:', f'    if j{i} == {k}:', f'        x = {do}']
    elif form == 'nestedif':   # nested loops, the step on exactly one (j, l) pair
        body = [f'for j{i} in range(2):', f'    for l{i} in range(2):',
                f'        if j{i} == N % 2 and l{i} == bid % 2:', f'            x = {do}']
    elif form == 'boolop':   # and inside or, over runtime comparisons
        body = [f'if N > {k} and bid >= 0 or N + bid < 0:', f'    x = {do}', 'else:', f'    x = {other}']
    elif form == 'chainmix':   # a chained comparison whose first link is constant
        body = [f'if 0 <= {k} < N + bid <= 9:', f'    x = {do}', 'else:', f'    x = {other}']
    elif form == 'forwhile':   # a while loop inside a for loop
        body = [f'for j{i} in range(2):', f'    i{i} = 0', f'    while i{i} < N:',
                f'        if i{i} == {k} and j{i} == bid % 2:', f'            x = {do}', f'        i{i} += 1']
    elif form == 'retloop':   # earlyret's helper, called inside a runtime loop
        module, _ = runtime_step(i, 'earlyret', op, opnd, c, k, table, operands, prefix)
        body = [f'for j{i} in range(2):', f'    x = {prefix}{i}(x, {b}, N + bid + j{i})']
    elif form == 'whilecount':   # 1 or 2 trips, the step on the last one
        body = [f'i{i} = 0', f'while i{i} <= (N + bid) % 2:', f'    if i{i} == (N + bid) % 2:', f'        x = {do}',
                f'    i{i} += 1']
    elif form == 'condlicm':   # whilecond under tl.condition(..., disable_licm=True)
        cond = table.get('_while', '{c}').format(c=f'i{i} < N')
        body = [f'i{i} = 0', f'while {cond}:', f'    if i{i} == {k}:', f'        x = {do}', f'    i{i} += 1']
    # TileLang's own forms (the kernel spells them in tilelang_step; this is their reference)
    elif form == 'elemif':
        body = [f'if N + bid > {k}:', f'    x = {do}']
    elif form in ('carryvar', 'pipeif'):   # forif through an alloc_var counter / a T.Pipelined loop
        return runtime_step(i, 'forif', op, opnd, c, k, table, operands, prefix)
    elif form in ('pipecontinue', 'pipecopycont'):
        return runtime_step(i, 'forcontinue', op, opnd, c, k, table, operands, prefix)
    elif form in ('pipecopyif', 'pipecopynest', 'pipecopystage'):   # the step once if k <= N
        return runtime_step(i, 'forif', op, opnd, c, k, table, operands, prefix)
    elif form in ('pipeloadif', 'pipeloadmask', 'loadif', 'loadcarry', 'loadnest', 'loadwhile', 'pipeloadcarry',
                  'pipeloadnest'):   # Triton's / cuTile's (pipeload_step, cutile_load_step): the step once if k <= N
        return runtime_step(i, 'forif', op, opnd, c, k, table, operands, prefix)
    elif form in ('pipecopyelse', 'pipeloadelse', 'loadelse'):   # 1 or 2 trips, op on the trip bid % 2 and the other op elsewhere
        body = [f'for j{i} in range((N + bid) % 2 + 1):', f'    if j{i} == bid % 2:', f'        x = {do}', '    else:',
                f'        x = {other}']
    else:
        raise ValueError('unknown runtime form ' + form)
    return module, body


class Elementwise:
    """A T.Parallel loop over a fragment of `shape`: `index` is its index tuple
    and `step(expr)` the loop assigning expr to every element of x."""

    def __init__(self, shape, dt, region=None):
        self.names = ', '.join(f'p{d}' for d in range(len(shape)))
        self.extents = ', '.join(str(n) for n in shape)
        self.dt = dt
        self.region = region   # the block's rows of X / Y / OUT

    def at(self, name):
        return f'{name}[{self.names}]'

    def head(self):
        return f'for {self.names} in T.Parallel({self.extents}):'

    def step(self, expr):
        return [self.head(), f"    {self.at('x')} = {expr}"]

    def const(self, c):
        return f'T.cast({c}, "{self.dt}")'

    def operand(self, opnd, c, y='y'):
        return {'y': self.at(y), 'c': self.const(c), 'yc': f'{self.at(y)} * {self.const(c)}'}[opnd]


def indent(lines, depth=1):
    return ['    ' * depth + line for line in lines]


def tilelang_step(i, form, op, opnd, c, k, loop):
    """(module lines, kernel body lines) of step i in TileLang: x = op(x, b)
    element by element (b is y, a constant or y * c), spelled in `form`."""
    b = loop.operand(opnd, c)
    spell, other_spell = TILELANG_SPELL[op], TILELANG_SPELL[OTHER[op]]
    xe = loop.at('x')
    do, other = spell.format(a=xe, b=b), other_spell.format(a=xe, b=b)
    first, second = spell.format(a='a', b='b'), other_spell.format(a='a', b='b')
    step, otherwise = loop.step(do), loop.step(other)

    def branches(cond):
        return [f'if {cond}:'] + indent(step) + ['else:'] + indent(otherwise)

    def counter(name):
        return [f'{name} = T.alloc_var(T.int32)', f'{name} = 0']
    module, body = [], []
    # static forms
    if form == 'inline':
        body = step
    elif form in ('helper', 'kwhelper'):   # a macro updating the fragment in place
        inner = spell.format(a=loop.at('a'), b=loop.operand(opnd, c))
        module = ['@T.macro', f'def h{i}(a, y):', '    ' + loop.head(), f"        {loop.at('a')} = {inner}", '']
        body = [f'h{i}(x, y)' if form == 'helper' else f'h{i}(y=y, a=x)']
    elif form == 'default':   # the constant is the macro's default argument (legalize: operand c)
        inner = spell.format(a=loop.at('a'), b=f'T.cast(c, "{loop.dt}")')
        module = ['@T.macro', f'def h{i}(a, c={c}):', '    ' + loop.head(), f"        {loop.at('a')} = {inner}", '']
        body = [f'h{i}(x)']
    elif form == 'nested':   # a fragment macro calling an element macro
        module = ['@T.macro', f'def inner{i}(a, b):', f'    return {first}', '',
                  '@T.macro', f'def h{i}(a, y):', '    ' + loop.head(),
                  f"        {loop.at('a')} = inner{i}({loop.at('a')}, {loop.operand(opnd, c)})", '']
        body = [f'h{i}(x, y)']
    elif form == 'multiret':   # an element macro returning two values
        module = ['@T.macro', f'def h{i}(a, b):', f'    return {first}, b', '']
        body = [loop.head(), f'    v{i}, _u{i} = h{i}({xe}, {b})', f'    {xe} = v{i}']
    elif form == 'exprmacro':
        module = ['@T.macro', f'def h{i}(a, b):', f'    return {first}', '']
        body = loop.step(f'h{i}({xe}, {b})')
    elif form == 'tuple':
        body = [loop.head(), f'    t{i} = ({xe}, {b})', f'    a{i}, b{i} = t{i}',
                f"    {xe} = {spell.format(a=f'a{i}', b=f'b{i}')}"]
    elif form == 'ifconst':   # a module-level Python constant decides at trace time
        module = [f'K{i} = {c}', '']
        body = [f'if K{i} {">" if c > 0 else "<"} 0:'] + indent(step) + ['else:'] + indent(otherwise)
    elif form == 'static_iter':   # a Python iterable: unrolled while tracing
        body = [f'for _s{i} in (0, 1):'] + indent(step)
    elif form == 'range':   # Python range: a T.serial loop
        body = [f'for _j{i} in range(2):'] + indent(step)
    elif form == 'unroll':
        body = [f'for _j{i} in T.unroll(2):'] + indent(step)
    elif form == 'augassign':
        body = [loop.head(), f'    {xe} {AUGMENTED[op]} {b}']
    elif form == 'walrus':
        body = loop.step(f'(t{i} := {do})')
    elif form == 'listcomp':
        body = loop.step(f"[{spell.format(a=f'a{i}', b=f'b{i}')} for a{i}, b{i} in (({xe}, {b}),)][0]")
    # runtime forms: block-uniform control flow on bid and N around the step
    elif form == 'rtif':
        body = branches(f'(N + bid) % 3 != {k}')
    elif form == 'chaincmp':
        body = branches(f'{k} <= N + bid < {k + 2}')
    elif form == 'boolop':
        body = branches(f'N > {k} and bid >= 0 or N + bid < 0')
    elif form == 'chainmix':
        body = branches(f'0 <= {k} < N + bid <= 9')
    elif form == 'whilebreak':   # `while True` is rejected (infinite loop): a bound the break always beats
        body = counter(f'i{i}') + [f'while i{i} < 4:', f'    if i{i} == (N + bid) % 2:'] + indent(step, 2) + [
            '        break', f'    i{i} += 1']
    elif form == 'whilecond':
        body = counter(f'i{i}') + [f'while i{i} < N:', f'    if i{i} == {k}:'] + indent(step, 2) + [f'    i{i} += 1']
    elif form == 'whileflag':
        body = [f'done{i} = T.alloc_var("bool")', f'done{i} = False', f'while not done{i}:'] + indent(step) + [
            f'    done{i} = True']
    elif form == 'whilecount':
        body = counter(f'i{i}') + [f'while i{i} <= (N + bid) % 2:', f'    if i{i} == (N + bid) % 2:'] + indent(
            step, 2) + [f'    i{i} += 1']
    elif form == 'forcontinue':
        body = [f'for j{i} in T.serial(N + 1):', f'    if j{i} != {k}:', '        continue'] + indent(step)
    elif form == 'forbreak':
        body = [f'for j{i} in T.serial(3):', f'    if j{i} == (N + bid) % 3:'] + indent(step, 2) + ['        break']
    elif form in ('nestedloop', 'nestedif'):   # nestedloop leaves the inner loop by break
        body = [f'for j{i} in T.serial(2):', f'    for l{i} in T.serial(2):',
                f'        if j{i} == N % 2 and l{i} == bid % 2:'] + indent(step, 3)
        body += ['            break'] if form == 'nestedloop' else []
    elif form == 'forif':   # Python range with a runtime bound
        body = [f'for j{i} in range(N + 1):', f'    if j{i} == {k}:'] + indent(step, 2)
    elif form == 'forwhile':
        body = [f'i{i} = T.alloc_var(T.int32)', f'for j{i} in T.serial(2):', f'    i{i} = 0', f'    while i{i} < N:',
                f'        if i{i} == {k} and j{i} == bid % 2:'] + indent(step, 3) + [f'        i{i} += 1']
    elif form == 'constloop':
        body = (counter(f'm{i}') + counter(f'i{i}') + [f'while i{i} < 2:', f'    if N > {k}:', f'        m{i} = 1',
                                                         '        break', f'    m{i} = 2', '    break']
                + [f'if m{i} == 1:'] + indent(step) + ['else:'] + indent(otherwise))
    elif form == 'carryvar':
        body = counter(f'n{i}') + [f'for j{i} in T.serial(N + 1):', f'    if n{i} == {k}:'] + indent(step, 2) + [
            f'    n{i} += 1']
    elif form == 'pipecontinue':
        body = [f'for j{i} in T.Pipelined(N + 1, num_stages=2):', f'    if j{i} != {k}:', '        continue'] + indent(step)
    elif form == 'pipeif':
        body = [f'for j{i} in T.Pipelined(N + 1, num_stages=2):', f'    if j{i} == {k}:'] + indent(step, 2)
    elif form in PIPECOPY:   # every trip reloads Y into the shared ys, the step reads ys
        bs = loop.operand(opnd, c, y='ys')
        reload = f'    T.copy(Y[{loop.region}], ys)'
        load_step, load_other = loop.step(spell.format(a=xe, b=bs)), loop.step(other_spell.format(a=xe, b=bs))
        if form == 'pipecopyif':
            body = [f'for j{i} in T.Pipelined(N + 1, num_stages=2):', reload, f'    if j{i} == {k}:'] + indent(load_step, 2)
        elif form == 'pipecopystage':
            body = [f'for j{i} in T.Pipelined(N + 1, num_stages=2, order=[0, 1], stage=[0, 1]):', reload,
                    f'    if j{i} == {k}:'] + indent(load_step, 2)
        elif form == 'pipecopynest':
            body = [f'for j{i} in T.serial(N + 1):', f'    for l{i} in T.Pipelined(2, num_stages=2):', '    ' + reload,
                    f'        if j{i} == {k} and l{i} == bid % 2:'] + indent(load_step, 3)
        elif form == 'pipecopycont':
            body = [f'for j{i} in T.Pipelined(N + 1, num_stages=2):', reload, f'    if j{i} != {k}:',
                    '        continue'] + indent(load_step)
        else:
            body = [f'for j{i} in T.Pipelined((N + bid) % 2 + 1, num_stages=2):', reload, f'    if j{i} == bid % 2:'] + indent(
                load_step, 2) + ['    else:'] + indent(load_other, 2)
    # runtime forms decided per element inside the T.Parallel loop
    elif form == 'ternary':
        body = loop.step(f'({do}) if N + bid > {k} else ({other})')
    elif form == 'elemif':
        body = [loop.head(), f'    if N + bid > {k}:', f'        {xe} = {do}']
    elif form == 'condvar':   # a variable assigned in both branches must be an alloc_var
        alt = loop.operand(condvar_other(opnd), c)
        body = [loop.head(), f'    t{i} = T.alloc_var("{loop.dt}")', f'    if bid % 2 == {k % 2}:', f'        t{i} = {b}',
                '    else:', f'        t{i} = {alt}', f"    {xe} = {spell.format(a=xe, b=f't{i}')}"]
    elif form == 'undefvar':   # assigned and read inside one branch only
        body = [loop.head(), f'    if (N + bid) % 2 == {k % 2}:', f'        t{i} = {do}', f'        {xe} = t{i}']
    elif form in ('earlyret', 'loopret', 'retloop'):
        # a macro cannot return from control flow: it returns an alloc_var set on every path
        if form == 'loopret':
            paths = [f'    r = {second}', '    for j in T.serial(2):', '        if j == n % 3:', f'            r = {first}',
                     '            break']
        else:
            paths = [f'    if n > {k}:', f'        r = {first}', '    else:', f'        r = {second}']
        module = ['@T.macro', f'def h{i}(a, b, n):', f'    r = T.alloc_var("{loop.dt}")'] + paths + ['    return r', '']
        if form == 'retloop':
            body = [f'for j{i} in T.serial(2):'] + indent(loop.step(f'h{i}({xe}, {b}, N + bid + j{i})'))
        else:
            body = loop.step(f'h{i}({xe}, {b}, N + bid)')
    else:
        raise ValueError(f'pyfront form {form} has no TileLang spelling')
    return module, body


def jit(lines):
    """Module lines with every top-level def a @triton.jit function."""
    out = []
    for line in lines:
        if line.startswith('def '):
            out.append('@triton.jit')
        out.append(line)
    return out


def _apply(op, lo, hi, b_lo, b_hi):
    if op == 'add':
        return lo + b_lo, hi + b_hi
    if op == 'sub':
        return lo - b_hi, hi - b_lo
    if op == 'mul':
        corners = (lo * b_lo, lo * b_hi, hi * b_lo, hi * b_hi)
        return min(corners), max(corners)
    if op == 'max':
        return max(lo, b_lo), max(hi, b_hi)
    return min(lo, b_lo), min(hi, b_hi)


def outcomes(form, op, opnd):
    """The (op, operand) sequences one execution of a step may apply: a
    runtime form takes one of them per block."""
    if form in TWICE:
        return [((op, opnd), (op, opnd))]
    if form == 'retloop':   # each of the two calls takes either branch
        either = ((op, opnd), (OTHER[op], opnd))
        return [(s, t) for s in either for t in either]
    if form in ('pipecopyelse', 'pipeloadelse', 'loadelse'):   # one or two trips, each either branch
        either = ((op, opnd), (OTHER[op], opnd))
        return [(s,) for s in either] + [(s, t) for s in either for t in either]
    if form in EITHER:
        return [((op, opnd),), ((OTHER[op], opnd),)]
    if form in MAYBE:
        return [((op, opnd),), ()]
    if form == 'condvar':
        return [((op, opnd),), ((op, condvar_other(opnd)),)]
    return [((op, opnd),)]


def bounds(steps):
    """Interval of every intermediate value (inputs in [-2, 2]), over every
    path the runtime forms may take."""
    lo, hi = -2.0, 2.0
    widest = 2.0
    for form, op, opnd, c, *_ in steps:
        ranges = {'y': (-2.0, 2.0), 'c': (float(c), float(c)), 'yc': (-2.0 * abs(c), 2.0 * abs(c))}
        ends = []
        for sequence in outcomes(form, op, opnd):
            l, h = lo, hi
            for o, operand in sequence:
                l, h = _apply(o, l, h, *ranges[operand])
                widest = max(widest, -l, h)
            ends.append((l, h))
        lo, hi = min(e[0] for e in ends), max(e[1] for e in ends)
    return -widest, widest
