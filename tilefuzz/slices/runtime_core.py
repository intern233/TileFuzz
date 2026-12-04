"""Core embedded harness helpers shared across all backends and slices."""
import inspect


def _slice_values(shape, lo, hi, frac, seed, salt):
    """Exact inputs on the grid k * 2**-frac within [lo, hi], as float64."""
    import torch
    g = torch.Generator().manual_seed(seed * 1000003 + salt)
    scale = 2 ** frac
    k = torch.randint(int(round(lo * scale)), int(round(hi * scale)) + 1, tuple(shape), generator=g)
    return k.double() / scale


def _slice_sparse(shape, nnz, seed, salt):
    """Rows with min(nnz, columns) entries of +-1 at random columns and zeros
    elsewhere, as float64: the dot of two such rows is a small integer."""
    import torch
    g = torch.Generator().manual_seed(seed * 1000003 + salt)
    rows, cols = shape
    out = torch.zeros(rows, cols, dtype=torch.float64)
    for r in range(rows):
        index = torch.randperm(cols, generator=g)[:nnz]
        out[r, index] = torch.randint(0, 2, (len(index),), generator=g).double() * 2 - 1
    return out


def _slice_storage(values, name):
    """Convert exact float64 values to a torch storage dtype on the GPU."""
    import torch
    dtype = getattr(torch, name)
    if dtype.is_floating_point:
        return values.to(dtype).cuda()
    return values.to(torch.int64).to(dtype).cuda()


def _slice_cast(values, dtype):
    """Reference conversion of exact values: integer targets truncate."""
    import torch
    if dtype.startswith('f') or dtype == 'bf16':
        return values
    return torch.trunc(values)


def _slice_step(values, step, operand, semantics):
    """Apply one legalized step (op, dtype, target, source, constant)."""
    import torch
    op, dtype, target, source, c = step
    x = values
    if op != 'none':
        y = operand if source in ('input', 'implicit') else torch.full_like(x, float(c) if c is not None else 0.0)
        if op == 'add':
            x = x + y
        elif op == 'sub':
            x = x - y
        elif op == 'mul':
            x = x * y
        elif op == 'max':
            x = torch.maximum(x, y)
        elif op == 'min':
            x = torch.minimum(x, y)
        elif op == 'select':
            x = torch.where(x > y, x, y)
        elif op == 'abs':
            x = x.abs()
        elif op == 'neg':
            x = -x
        elif op == 'half':
            x = x * 0.5
        elif op == 'floor':
            x = torch.floor(x)
        elif op == 'ceil':
            x = torch.ceil(x)
        elif op in ('and', 'or', 'xor'):
            a, b = x.to(torch.int64), y.to(torch.int64)
            x = (a & b if op == 'and' else a | b if op == 'or' else a ^ b).double()
        elif op == 'shl':
            x = x * 2.0 ** c
        elif op == 'shr':
            x = torch.floor(x / 2.0 ** c)
        elif op == 'div':
            x = torch.div(x, y, rounding_mode=semantics)
        elif op == 'mod':
            x = torch.fmod(x, y) if semantics == 'trunc' else torch.remainder(x, y)
        elif op == 'clmul':
            # carry-less product (XOR instead of addition); legalization keeps both operands non-negative and the
            # product within the type
            a, b = x.to(torch.int64), y.to(torch.int64)
            r = torch.zeros_like(a)
            for k in range(int(b.max().item()).bit_length() if b.numel() else 0):
                r = r ^ ((a << k) * ((b >> k) & 1))
            x = r.double()
        elif op in ('wadd', 'wsub', 'wmul'):
            # wrapping integer arithmetic of the step's type (at most 32 bits): modulo 2**bits, then signed
            a, b = x.to(torch.int64), y.to(torch.int64)
            r = a + b if op == 'wadd' else a - b if op == 'wsub' else a * b
            bits = int(dtype[1:])
            r = r & ((1 << bits) - 1)
            if dtype.startswith('i'):
                r = torch.where(r >= (1 << (bits - 1)), r - (1 << bits), r)
            x = r.double()
        else:
            raise ValueError('unknown slice step ' + op)
    if target != dtype:
        x = _slice_cast(x, target)
    return x


def _slice_output(shape, name, guard):
    """A guarded output allocation filled with 7 and the view a kernel writes."""
    import math
    import torch
    size = math.prod(shape)
    storage = torch.full((size + 2 * guard,), 7.0, dtype=torch.float32, device='cuda').to(getattr(torch, name))
    return storage, storage[guard:guard + size].view(tuple(shape))


def _slice_bits(tensor):
    """An integer view of a tensor for bitwise run-to-run comparison."""
    import torch
    width = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[tensor.element_size()]
    return tensor.contiguous().view(width)


def _slice_compare(actual, expected, label):
    """Bit-exact value comparison; NaNs match NaNs."""
    import torch
    got = actual.detach().cpu()
    got = got.double() if got.dtype.is_floating_point else got.to(torch.int64).double()
    want = expected.detach().cpu().double()
    if tuple(got.shape) != tuple(want.shape):
        raise RuntimeError(f'WRONG RESULT: {label} shape {tuple(got.shape)} != {tuple(want.shape)}')
    same = (got == want) | (torch.isnan(got) & torch.isnan(want))
    if not bool(same.all()):
        bad = (~same).nonzero()
        first = tuple(int(v) for v in bad[0])
        raise RuntimeError(
            f'WRONG RESULT: {label} differs at {bad.shape[0]}/{same.numel()} elements; '
            f'first index {first}: got {got[first].item()!r}, expected {want[first].item()!r}')


def _slice_lowering(namespace):
    """Print the lowering features of every kernel compiled so far, for the
    scheduler's coverage feedback: PTX opcodes, TTGIR operations, layout
    encodings and layout conversions (Triton), or the intrinsics called,
    vector casts, inline PTX and pragmas of the generated CUDA (TileLang)."""
    import re
    features = set()

    def kind(text, aliases):
        found = re.search(r'#([\w.]+)', text)
        name = aliases.get(found.group(1), found.group(1)) if found else 'none'
        return name.split('.')[-1]
    try:
        for value in list(namespace.values()):
            caches = getattr(value, 'device_caches', None)
            if not isinstance(caches, dict):
                continue
            for cache in list(caches.values()):
                for compiled in list(cache[0].values()):
                    asm = getattr(compiled, 'asm', None) or {}
                    for line in str(asm.get('ptx', '')).splitlines():
                        line = line.strip()
                        if line.startswith('@'):
                            line = line.partition(' ')[2].strip()
                        if line[:1].isalpha() and not line.endswith(':'):
                            features.add('ptx:' + line.split()[0].rstrip(';'))
                    for line in str(asm.get('amdgcn', '')).splitlines():
                        line = line.strip()
                        if line[:1].isalpha() and not line.endswith(':'):
                            features.add('gcn:' + line.split()[0])
                    ttgir = str(asm.get('ttgir', ''))
                    aliases = dict(re.findall(r'^#(\w+) = #([\w.]+)', ttgir, re.M))
                    features.update('layout:' + kind('#' + a, aliases) for a in aliases)
                    for line in ttgir.splitlines():
                        op = re.match(r'\s*(?:%[\w#:, ]+ = )?"?([a-z_]+\.[\w.]+)', line)
                        if op:
                            features.add('ttgir:' + op.group(1))
                        if 'ttg.convert_layout' in line and ' -> ' in line:
                            source, target = line.split(' -> ', 1)
                            features.add(f"convert:{kind(source.split(' : ', 1)[-1], aliases)}>"
                                         f"{kind(target, aliases)}")
        for compiled in list(namespace.get('_KERNELS', {}).values()):
            source = compiled.get_kernel_source()
            for name, args, member in re.findall(r'((?:\b[A-Za-z_]\w*::)*\b[A-Za-z_]\w*)(<[^;(){}]*?>)?(::\w+)?\s*\(',
                                                 source):
                if name in ('if', 'for', 'while', 'switch', 'return', 'sizeof', 'asm', 'volatile',
                            '__launch_bounds__') or name.endswith('_kernel'):
                    continue
                # thread counts in template arguments are not lowering choices
                args = re.sub(r'\b(?:[3-9]\d|\d{3,})\b', 'N', re.sub(r'\s+', '', args)).replace(',', '/')
                features.add('call:' + name + args + member)
            features.update('cast:' + t for t in re.findall(r'\(\(?\s*([\w:]+)\s*\*\s*\)', source))
            features.update('asm:' + t for t in re.findall(r'asm\s+(?:volatile\s*)?\(\s*"\s*\{?\s*([a-z][\w.]*)', source))
            features.update('pragma:' + t for t in re.findall(r'#pragma\s+(\w+)', source))
    except Exception:
        return
    features.update(namespace.get('_SLICE_CUTILE_FEATURES') or ())
    if features:
        print('TILESMITH_LOWERING=' + ','.join(sorted(features)), flush=True)


_SLICE_REJECTIONS = ('not supported', 'does not support', 'unsupported dtype', 'cannot cast',
                     'expected dtype', 'only supports', 'only support', 'is not supported',
                     'got an unexpected keyword argument', 'not implemented for')
# A failed tileiras run (cuTile's CompilerExecutionError) is never a clean
# rejection, even when its diagnostic says "not supported": the front end
# accepted the program and the back end refused what it was given.
_SLICE_INTERNAL = ('passmanager', 'llvm error', "error: '", 'assert', 'check failed',
                   'internalerror', 'segmentation', 'core dumped', 'tvm_kernels.cu', 'ptxas',
                   'illegal', 'mlir', 'compilerexecutionerror')
# ptxas refusing a kernel under the register cap the program asked for
# (cfg_maxnreg: "Insufficient registers (32) to compile instruction") is
# an unsatisfiable configuration, not a defect. TileLang main refuses
# nan_propagate fp16/bf16 max/min/absmax reductions on HIP from the lowering
# ("... is only supported on CUDA targets (requires __hmax_nan/__hmin_nan
# intrinsics)"), raised as a TVM InternalError: a deliberate target check.
_SLICE_TARGET_REJECTIONS = ('not supported in this architecture', 'needs at least one full wavefront',
                            'insufficient registers (', 'is only supported on cuda targets',
                            'requires a cuda target with fp8 mma.sync atoms')
# Compilation targets besides the GPU in use: (vendor, architecture, warp
# size). Hopper and Blackwell reach wgmma, TMA and tcgen05 lowering, Turing
# the pre-cp.async paths, and the AMD targets an entire second backend
# (CDNA wave64 MFMA, RDNA wave32 WMMA).
_SLICE_TARGETS = {'sm75': ('cuda', 75, 32), 'sm80': ('cuda', 80, 32), 'sm90': ('cuda', 90, 32),
                  'sm100': ('cuda', 100, 32), 'sm120': ('cuda', 120, 32), 'gfx90a': ('hip', 'gfx90a', 64),
                  'gfx942': ('hip', 'gfx942', 64), 'gfx950': ('hip', 'gfx950', 64),
                  'gfx1100': ('hip', 'gfx1100', 32)}
# Triton's AMD lowering choices, applied only with an AMD target: buffer
# loads/stores/atomics and their range analysis, block ping-pong, in-thread
# transpose, async copies, the two alternative schedulers, scalarized packed
# float ops, and the occupancy and MFMA shape options. (knobs, options)
_SLICE_AMD = {'none': ({}, {}), 'nobuffer': ({'use_buffer_ops': False}, {}),
              'noatomics': ({'use_buffer_atomics': False}, {}),
              'smallrange': ({'buffer_ops_analyze_small_tensor_range': True}, {}),
              'pingpong': ({'use_block_pingpong': True}, {}), 'transpose': ({'use_in_thread_transpose': True}, {}),
              'async': ({'use_async_copy': True}, {}), 'coexec': ({'use_coexec_scheduler': True}, {}),
              'expert': ({'use_expert_scheduling': True}, {}), 'scalarize': ({'scalarize_packed_fops': True}, {}),
              'waves2': ({}, {'waves_per_eu': 2}), 'nonk16': ({}, {'matrix_instr_nonkdim': 16}),
              'nonk32': ({}, {'matrix_instr_nonkdim': 32}), 'kpack2': ({}, {'kpack': 2}),
              'wgp_cu': ({}, {'wgp_cu_mode': 'cu'}), 'coop_hip': ({}, {'launch_cooperative_grid': True})}


def _slice_reject(exc):
    """Mark a clean front-end rejection of an unsupported feature."""
    import sys
    texts, seen = [], exc
    while seen is not None and len(texts) < 4:
        texts.append(f'{type(seen).__name__}: {seen}')
        seen = seen.__cause__ or seen.__context__
    text = '\n'.join(texts).lower()
    # Triton's front end rejects a dtype the target lacks with an assert
    # whose message names the architecture: a clean rejection all the same.
    reason = next((p for p in _SLICE_TARGET_REJECTIONS if p in text), None)
    if reason is None and any(p in text for p in _SLICE_REJECTIONS) and not any(p in text for p in _SLICE_INTERNAL):
        reason = next(p for p in _SLICE_REJECTIONS if p in text)
    if reason is not None:
        print(f'TILESMITH_REJECTED={reason}', file=sys.stderr, flush=True)


def _slice_target(name, backend, amd='none'):
    """Compile every kernel of the harness for target `name` instead of the
    GPU in use. A CUDA target of the GPU's major architecture and no newer
    minor one still executes (an sm_80 binary runs on sm_89); any other
    target is compiled only, through every compiler stage that needs no
    device: Triton to cubin or hsaco, TileLang to CUDA source and an nvcc
    cubin, or to HIP source. `amd` names Triton's AMD lowering choices
    (_SLICE_AMD) for an AMD target. Returns True when kernels are compiled
    only. A cuTile kernel is launched only for the GPU in use and with a
    CUDA 13 driver (r580 and newer); otherwise it is compiled by tileiras to
    a cubin of the target architecture (_slice_cutile_launch)."""
    import sys
    if backend == 'cutile':
        import ctypes
        import torch
        _slice_cutile_toolkit()
        _slice_cutile_features()
        major, minor = torch.cuda.get_device_capability()
        arch = f'sm_{major}{minor}' if name == 'native' else f'sm_{_SLICE_TARGETS[name][1]}'
        version = ctypes.c_int(0)
        try:
            ctypes.CDLL('libcuda.so.1').cuDriverGetVersion(ctypes.byref(version))
        except (OSError, AttributeError):
            pass
        # the GPU in use launches with a CUDA 13 driver, or with an older one
        # through the loader the harness installed before importing cuda.tile
        runs = name == 'native' and (version.value >= 13000 or bool(globals().get('_SLICE_CUTILE_COMPAT')))
        globals()['_SLICE_CUTILE'] = {'arch': arch, 'compile_only': not runs}
        if not runs:
            reason = '' if name != 'native' else f' (driver {version.value // 1000}.{version.value % 1000 // 10})'
            print(f'TILESMITH_TARGET={name}:compile-only{reason}', file=sys.stderr, flush=True)
        return not runs
    if name == 'native':
        return False
    import torch
    kind, arch, warp = _SLICE_TARGETS[name]
    major, minor = torch.cuda.get_device_capability()
    runs = kind == 'cuda' and arch // 10 == major and arch % 10 <= minor
    print(f'TILESMITH_TARGET={name}' + ('' if runs else ':compile-only'), file=sys.stderr, flush=True)
    if kind == 'hip' and arch != 'gfx950':
        # Only gfx950 has OCP fp8; elsewhere the AMD backend lacks most fp8
        # conversions and says so while legalizing tt.fp_to_fp.
        globals()['_SLICE_TARGET_REJECTIONS'] = _SLICE_TARGET_REJECTIONS + ('unsupported conversion from',)
    if backend == 'triton':
        import triton
        from triton.backends.compiler import GPUTarget
        from triton.compiler import make_backend
        from triton.runtime.jit import JITFunction
        target = GPUTarget(kind, arch, warp)
        triton.runtime.driver.active.get_current_target = lambda: target
        # Options another vendor's backend lacks (maxnreg on HIP) are dropped.
        known = set(make_backend(target).parse_options({}).__dict__)
        knobs, options = {}, {}
        if kind == 'hip' and amd and amd != 'none':
            for part in str(amd).split('+'):
                part = part.strip()
                if part and part != 'none' and part in _SLICE_AMD:
                    k_part, o_part = _SLICE_AMD[part]
                    knobs.update(k_part)
                    options.update(o_part)
        for knob, value in knobs.items():
            setattr(triton.knobs.amd, knob, value)
        run = JITFunction.run

        def redirected(self, *args, grid, warmup, **kwargs):
            kwargs = {k: v for k, v in dict(kwargs, **options).items() if k in known or k in self.arg_names}
            return run(self, *args, grid=grid, warmup=warmup or not runs, **kwargs)
        JITFunction.run = redirected
        return not runs
    import tilelang
    from tilelang import tvm
    if kind == 'cuda':
        target = {'kind': 'cuda', 'arch': f'sm_{arch}' + ('a' if arch in (90, 100) else '')}
        # nvcc builds sm_90a from CUDA 12.0 and Blackwell from 12.8; with an
        # older toolkit the kernel is lowered only.
        from tilelang.contrib.nvcc import get_cuda_version
        build = tuple(get_cuda_version()[:2]) >= {90: (12, 0), 100: (12, 8), 120: (12, 8)}.get(arch, (11, 0))
    else:
        target = {'kind': 'hip', 'mcpu': arch}
        build = False
    jit = tilelang.jit

    class Lowered:
        """A kernel lowered (and for CUDA, built by nvcc) but never run."""
        def __init__(self, func, configs):
            with tvm.transform.PassContext(opt_level=3, config=configs), tvm.target.Target(target):
                self.artifact = tilelang.lower(func, target=target)
            if build:
                from tilelang.cuda.backend import tilelang_callback_cuda_compile
                tilelang_callback_cuda_compile(self.artifact.kernel_source, self.artifact.target, configs)

        def __call__(self, *args):
            return None

        def get_kernel_source(self):
            return self.artifact.kernel_source

    # a localization probe's jit wrapper merges its pass configurations into
    # every build; lowering for a compile-only target bypasses jit, so it
    # merges through the wrapper's tilesmith_merge instead
    merge = getattr(jit, 'tilesmith_merge', lambda configs: dict(configs or {}))

    def redirected(*args, pass_configs=None, **kwargs):
        if runs:
            return jit(*args, pass_configs=pass_configs, target=target, **kwargs)

        def decorate(fn):
            return lambda *a, **k: Lowered(fn(*a, **k), merge(pass_configs))
        return decorate
    tilelang.jit = redirected
    return not runs


CORE_HELPERS = (
    _slice_values, _slice_sparse, _slice_storage, _slice_cast, _slice_step,
    _slice_output, _slice_bits, _slice_compare, _slice_reject, _slice_lowering,
    _slice_target,
)

SOURCES_CORE = '\n\n'.join(
    [
        f'_SLICE_REJECTIONS = {_SLICE_REJECTIONS!r}',
        f'_SLICE_INTERNAL = {_SLICE_INTERNAL!r}',
        f'_SLICE_TARGET_REJECTIONS = {_SLICE_TARGET_REJECTIONS!r}',
        f'_SLICE_TARGETS = {_SLICE_TARGETS!r}',
        f'_SLICE_AMD = {_SLICE_AMD!r}',
    ]
    + [inspect.getsource(fn) for fn in CORE_HELPERS]
)
