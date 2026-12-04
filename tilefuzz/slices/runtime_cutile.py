"""cuTile-specific embedded harness helpers: CUDA 12 loader, Tile IR remarks, and export/launch."""
import inspect


def _slice_cutile_image(cubin):
    """(CUDA 12 image, {kernel: required block}, {kernel: shared bytes moved
    to dynamic shared memory}) of a CUDA 13 cubin for _slice_cutile_compat:
    the ELF header gets the CUDA 12 OSABI (0x33), ABI version (7) and e_flags
    ((sm << 16) | 0x500 | sm for e_flags 0x0600..04 with sm in bits 8-15),
    and every static shared section above 48 KiB is emptied."""
    import struct
    data = bytearray(cubin)
    if data[:4] != b'\x7fELF' or data[7] != 0x41 or data[8] != 8:
        return bytes(data), {}, {}  # not a CUDA 13 cubin: nothing to rewrite
    shoff, = struct.unpack_from('<Q', data, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from('<HHH', data, 0x3a)
    names = struct.unpack_from('<IIQQQQIIQQ', data, shoff + shstrndx * shentsize)
    blocks, shared = {}, {}
    for index in range(shnum):
        at = shoff + index * shentsize
        header = struct.unpack_from('<IIQQQQIIQQ', data, at)
        start = names[4] + header[0]
        name = bytes(data[start:data.index(b'\0', start)]).decode(errors='replace')
        if name.startswith('.nv.info.'):
            body, i = bytes(data[header[4]:header[4] + header[5]]), 0
            while i + 4 <= len(body):
                fmt, attr = body[i], body[i + 1]
                if fmt != 4:  # EIFMT_NVAL / BVAL / HVAL: four bytes
                    i += 4
                    continue
                length, = struct.unpack_from('<H', body, i + 2)
                if attr == 0x10 and length == 12:  # EIATTR_REQNTID
                    blocks[name[len('.nv.info.'):]] = struct.unpack_from('<III', body, i + 4)
                i += 4 + length
        elif name.startswith('.nv.shared.') and header[5] > 48 * 1024:
            shared[name[len('.nv.shared.'):]] = header[5]
            struct.pack_into('<Q', data, at + 32, 0)
    sm = (struct.unpack_from('<I', data, 0x30)[0] >> 8) & 0xFF
    data[7], data[8] = 0x33, 7
    struct.pack_into('<I', data, 0x30, (sm << 16) | 0x500 | sm)
    return bytes(data), blocks, shared


def _slice_cutile_compat():
    """Launch cuTile kernels on a CUDA 12 driver (r525-r575), before cuda.tile
    is imported. Returns True when the loader is installed.

    cuTile needs a CUDA 13 driver (r580): its version check refuses older
    ones, and they reject the cubins tileiras writes (CUDA_ERROR_INVALID_IMAGE).
    The CUDA 13 cubin of a supported GPU differs from a CUDA 12 one only where
    this loader rewrites it, inside this process; the driver is unchanged:
      - the ELF header: OSABI 0x41 / ABI version 8 / e_flags 0x0600xx04
        become 0x33 / 7 / 0xxx05xx, xx the SM version;
      - static shared memory: CUDA 13 allocates more than 48 KiB statically;
        such a section is emptied and the same bytes are requested as dynamic
        shared memory at launch, which starts at the same address;
      - the block: cuTile launches with block (1, 1, 1), which a CUDA 13
        driver replaces with the kernel's required block (EIATTR_REQNTID);
        the loader does the replacement.
    cuTile's C extension resolves every driver function through the
    cuGetProcAddress_v2 pointer of cuda.tile._load_libcuda; this function
    installs that module with a resolver that reports a CUDA 13 driver and
    wraps cuLibraryLoadData, cuLibraryGetKernel, cuKernelGetFunction, cuLaunchKernelEx
    and cuLaunchKernel, keeping what it rewrote per library and kernel handle. Set
    TILESMITH_CUTILE_COMPAT=0 to keep cuTile compile-only."""
    import ctypes
    import os
    import struct
    import sys
    import types
    if os.environ.get('TILESMITH_CUTILE_COMPAT', '1') == '0' or 'cuda.tile' in sys.modules:
        return False
    try:
        lib = ctypes.CDLL('libcuda.so.1')
        version = ctypes.c_int(0)
        lib.cuDriverGetVersion(ctypes.byref(version))
        # cuLibraryLoadData needs 12.0, cuFuncGetName 12.3; 13.0 needs nothing
        if not 12030 <= version.value < 13000:
            return False
        real_resolve = lib['cuGetProcAddress_v2']
    except (OSError, AttributeError):
        return False
    real_resolve.restype = ctypes.c_int
    real_resolve.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, ctypes.c_uint64,
                             ctypes.c_void_p]
    lib.cuFuncGetName.argtypes = [ctypes.POINTER(ctypes.c_char_p), ctypes.c_void_p]
    lib.cuFuncSetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.cuKernelSetAttribute.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
    # What a CUDA 13 driver would launch each kernel with: per loaded library
    # and per kernel handle (one program can load the same kernel name twice,
    # e.g. at two optimization levels, with different shared memory), and by
    # name for handles not seen created (the latest image of the name wins)
    state = {'driver': version.value, 'images': 0, 'block': {}, 'smem': {}, 'libraries': {}, 'handles': {},
             'keep': [], 'real': {}}

    def rewrite(address):
        head = ctypes.string_at(address, 64)
        if head[:4] != b'\x7fELF' or head[7] != 0x41 or head[8] != 8:
            return None
        phoff, shoff = struct.unpack_from('<QQ', head, 0x20)
        phentsize, phnum, shentsize, shnum = struct.unpack_from('<HHHH', head, 0x36)
        size = max(64, phoff + phentsize * phnum, shoff + shentsize * shnum)
        data, blocks, shared = _slice_cutile_image(ctypes.string_at(address, size))
        for name, block in blocks.items():
            state['block'][name] = block
            state['smem'][name] = shared.get(name, 0)
        image = ctypes.create_string_buffer(data, len(data))
        state['keep'].append(image)
        state['images'] += 1
        return ctypes.addressof(image), blocks, shared

    def prepare(function, block, smem):
        """(block, dynamic shared bytes) a CUDA 13 driver would launch with."""
        required, moved = state['handles'].get(function, (None, None))
        if moved is None:
            name = ctypes.c_char_p()
            if lib.cuFuncGetName(ctypes.byref(name), ctypes.c_void_p(function)) != 0 or not name.value:
                return block, smem, 0
            kernel = name.value.decode(errors='replace')
            required, moved = state['block'].get(kernel), state['smem'].get(kernel, 0)
        if tuple(block) == (1, 1, 1) and required is not None:
            block = required
        if moved:
            smem += moved
            rc = lib.cuFuncSetAttribute(ctypes.c_void_p(function), 8, smem)  # MAX_DYNAMIC_SHARED_SIZE_BYTES
            if rc == 400:  # a CUkernel of cuLibraryGetKernel rather than a CUfunction
                device = ctypes.c_int()
                lib.cuCtxGetDevice(ctypes.byref(device))
                rc = lib.cuKernelSetAttribute(8, smem, ctypes.c_void_p(function), device)
            if rc:
                return block, smem, rc
        return block, smem, 0

    class Config(ctypes.Structure):
        _fields_ = [('gx', ctypes.c_uint), ('gy', ctypes.c_uint), ('gz', ctypes.c_uint), ('bx', ctypes.c_uint),
                    ('by', ctypes.c_uint), ('bz', ctypes.c_uint), ('smem', ctypes.c_uint),
                    ('stream', ctypes.c_void_p), ('attrs', ctypes.c_void_p), ('nattrs', ctypes.c_uint)]
    resolve_t = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_int,
                                 ctypes.c_uint64, ctypes.c_void_p)
    version_t = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_int))
    load_t = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_void_p,
                              ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint)
    launch_ex_t = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(Config), ctypes.c_void_p,
                                   ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p))
    launch_t = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                                ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p,
                                ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p))
    get_kernel_t = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p)
    get_function_t = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p)

    @version_t
    def hooked_driver_version(out):
        out[0] = 13040  # the CUDA release of the cuda-tile[tileiras] toolkit
        return 0

    @load_t
    def hooked_library_load(library, code, jit_options, jit_values, njit, options, values, count):
        rewritten = rewrite(code)
        if rewritten is not None:
            code = rewritten[0]
        rc = state['real'][b'cuLibraryLoadData'](library, code, jit_options, jit_values, njit, options, values,
                                                 count)
        if rc == 0 and rewritten is not None and library and library[0]:
            state['libraries'][library[0]] = rewritten[1:]
        return rc

    @get_kernel_t
    def hooked_get_kernel(kernel, library, name):
        rc = state['real'][b'cuLibraryGetKernel'](kernel, library, name)
        if rc == 0 and library in state['libraries'] and kernel and kernel[0]:
            blocks, shared = state['libraries'][library]
            key = (name or b'').decode(errors='replace')
            state['handles'][kernel[0]] = (blocks.get(key), shared.get(key, 0))
        return rc

    @get_function_t
    def hooked_get_function(function, kernel):
        rc = state['real'][b'cuKernelGetFunction'](function, kernel)
        if rc == 0 and kernel in state['handles'] and function and function[0]:
            state['handles'][function[0]] = state['handles'][kernel]
        return rc

    @launch_ex_t
    def hooked_launch_ex(config, function, params, extra):
        c = config[0]
        block, smem, rc = prepare(function, (c.bx, c.by, c.bz), c.smem)
        if rc:
            return rc
        (c.bx, c.by, c.bz), c.smem = block, smem
        return state['real'][b'cuLaunchKernelEx'](config, function, params, extra)

    @launch_t
    def hooked_launch(function, gx, gy, gz, bx, by, bz, smem, stream, params, extra):
        (bx, by, bz), smem, rc = prepare(function, (bx, by, bz), smem)
        if rc:
            return rc
        return state['real'][b'cuLaunchKernel'](function, gx, gy, gz, bx, by, bz, smem, stream, params, extra)
    hooks = {b'cuDriverGetVersion': (hooked_driver_version, None), b'cuLibraryLoadData': (hooked_library_load, load_t),
             b'cuLibraryGetKernel': (hooked_get_kernel, get_kernel_t),
             b'cuKernelGetFunction': (hooked_get_function, get_function_t),
             b'cuLaunchKernelEx': (hooked_launch_ex, launch_ex_t), b'cuLaunchKernel': (hooked_launch, launch_t)}

    @resolve_t
    def hooked_resolve(symbol, pointer, cuda_version, flags, status):
        rc = real_resolve(symbol, pointer, min(cuda_version, version.value), flags, status)
        if rc == 0 and symbol in hooks:
            hook, prototype = hooks[symbol]
            if prototype is not None:
                state['real'][symbol] = prototype(pointer[0])
            pointer[0] = ctypes.cast(hook, ctypes.c_void_p)
        return rc
    state['hooks'] = (hooked_resolve, hooks, Config)
    module = types.ModuleType('cuda.tile._load_libcuda')
    module.cuGetProcAddress_v2_ptrptr = ctypes.addressof(hooked_resolve)
    module._tilesmith_state = state
    sys.modules['cuda.tile._load_libcuda'] = module
    globals()['_SLICE_CUTILE_COMPAT'] = state
    print(f'TILESMITH_CUTILE_COMPAT=driver {version.value}', file=sys.stderr, flush=True)
    return True


def _slice_cutile_toolkit():
    """Let cuTile find the tileiras of cuda-tile[tileiras] (the nvidia.cu13
    pip packages). In a venv that inherits a site whose `nvidia` is a regular
    package (it has an __init__.py), `import nvidia.cu13` searches only that
    site, so cuTile reports tileiras missing; extending nvidia.__path__ with
    every sys.path entry that holds nvidia/cu13 fixes the lookup. A namespace
    `nvidia` already spans every entry and is left alone."""
    import os
    import sys
    try:
        import nvidia
    except ImportError:
        return
    path = getattr(nvidia, '__path__', None)
    if not isinstance(path, list):
        return
    for entry in sys.path:
        candidate = os.path.join(entry or '.', 'nvidia')
        if os.path.isdir(os.path.join(candidate, 'cu13')) and candidate not in path:
            path.append(candidate)


def _slice_cutile_features():
    """Record what cuTile's compilation of every kernel did, as lowering
    features for the scheduler's coverage feedback (cuTile has no PTX or
    TTGIR to read): the Tile IR operations, their element types and the
    memory, padding, rounding and hint attributes the front end emitted
    (disassembled from the bytecode tileiras compiles), and tileiras's
    optimization remarks (TMA selected or why not, the load and store
    instructions chosen, tensor cores or FMA, default hints). Wraps
    cuda.tile._compile.compile_cubin; a failure to read either source never
    affects the compilation. cuTile itself asks for the remarks whenever its
    disk cache is on, so the tileiras command line stays the same."""
    import re
    import sys
    from pathlib import Path
    try:
        from cuda.tile import _compile
    except Exception:
        return
    features = globals().setdefault('_SLICE_CUTILE_FEATURES', set())
    if getattr(_compile.compile_cubin, '_tilesmith', False):
        return
    original = _compile.compile_cubin
    op_line = re.compile(r'^\s*(?:%[%\w#:, ]*=\s*)?([a-z_][a-z0-9_]*)\b')
    attributes = re.compile(r'\b(padding_value = \w+|rounding<\w+>|rounding_mode = \w+|flush_to_zero|'
                            r'latency = \d+|allow_tma = \w+|div_by<\d+>|bounded<[^>]*>|'
                            r'(?<=load_view_tko )\w+|(?<=store_view_tko )\w+|'
                            r'(?:weak|relaxed|acquire|release|acq_rel)(?= )|(?:device|sys|block)(?=\b scope))')
    element = re.compile(r'tile<(?:[\dx?]+x)?((?:ptr<)?[a-z]+\d*[a-z0-9]*)')

    def record_ir(text):
        for line in text.splitlines():
            found = op_line.match(line)
            if not found or found.group(1) in ('entry', 'return'):
                continue
            op = found.group(1)
            features.add('tileir:' + op)
            signature = line.split(' : ', 1)[1] if ' : ' in line else ''
            results = element.findall(signature.rsplit('->', 1)[-1]) if '->' in signature else []
            types = results or element.findall(signature.rsplit('->', 1)[0])
            if types and op not in ('constant', 'assume', 'make_tensor_view', 'make_partition_view', 'reshape',
                                    'broadcast', 'make_token'):
                features.add(f'tileir:{op}:{results[-1] if results else types[0]}')
            for attribute in attributes.findall(line):
                features.add(f'tileir:{op}:' + re.sub(r'\d+', '#', attribute.replace(' ', '').replace(',', '/')))

    def record_remarks(text):
        for block in text.split('--- !')[1:]:
            kind = block.split('\n', 1)[0].strip()
            name = re.search(r'^Name:\s*(\S+)', block, re.M)
            if not name:
                continue
            detail = re.search(r"^\s*- (?:Instruction|Shape):\s*'?([^'\n]+)", block, re.M)
            reason = re.search(r"^\s*- Reason:\s*'?(?:loc\([^)]*\):\s*)?([^'\n]+)", block, re.M)
            text_ = (detail or reason)
            features.add(f'remark:{kind}:{name.group(1)}' + (':' + re.sub(r'\d+', '#', text_.group(1).strip())
                                                             .replace(',', '/') if text_ else ''))

    disassembled = set()

    def disassemble(data, preview_features):
        data = bytes(data)
        if hash(data) in disassembled:
            return
        disassembled.add(hash(data))
        try:
            record_ir(_compile._bytecode_to_mlir_text(data, preview_features=preview_features))
        except Exception as exc:
            features.add('tileir:unavailable')
            print(f'TILESMITH_TILEIR_UNAVAILABLE={type(exc).__name__}', file=sys.stderr, flush=True)

    key_original = getattr(_compile, 'cache_key', None)
    if callable(key_original):
        def cache_key(*args, **kwargs):
            # cuTile looks its disk cache up before running tileiras, and a
            # hit skips compile_cubin: read the Tile IR from the key's bytecode
            data = next((a for a in args if isinstance(a, (bytes, bytearray, memoryview))), None)
            if data is not None:
                disassemble(data, kwargs.get('preview_features') or ())
            return key_original(*args, **kwargs)
        _compile.cache_key = cache_key

    def compile_cubin(fname_bytecode, compiler_options, sm_arch, timeout_sec=None, remarks_output_file=None,
                      preview_features=(), linker_inputs=()):
        try:
            disassemble(Path(fname_bytecode).read_bytes(), preview_features)
        except Exception as exc:
            features.add('tileir:unavailable')
            print(f'TILESMITH_TILEIR_UNAVAILABLE={type(exc).__name__}', file=sys.stderr, flush=True)
        result = original(fname_bytecode, compiler_options, sm_arch, timeout_sec,
                          remarks_output_file, preview_features, linker_inputs)
        try:
            if remarks_output_file is not None:
                record_remarks(Path(remarks_output_file).read_text(errors='replace'))
        except Exception:
            pass
        return result
    compile_cubin._tilesmith = True
    _compile.compile_cubin = compile_cubin


def _slice_edge(kernel, grid, args, options, case):
    """Compile a boundary-case kernel of the edge slice. A clean front-end
    rejection (a cuda.tile TileError that is not an internal error) or a
    compilation passes and is recorded as a feature; an internal error, a
    tileiras failure or any other exception propagates as a failure."""
    import sys
    import cuda.tile as ct
    features = globals().setdefault('_SLICE_CUTILE_FEATURES', set())
    try:
        _slice_cutile_launch(kernel, grid, args, dict(options, compile_only=1))
    except ct.TileError as exc:
        if isinstance(exc, ct.TileInternalError):
            raise
        first = (str(exc).strip().splitlines() or [''])[0][:200]
        features.add(f'edge:{case}:rejected:{type(exc).__name__}')
        print(f'TILESMITH_EDGE={case}:rejected:{type(exc).__name__}: {first}', file=sys.stderr, flush=True)
        return
    features.add(f'edge:{case}:compiled')
    print(f'TILESMITH_EDGE={case}:compiled', file=sys.stderr, flush=True)


def _slice_cutile_launch(kernel, grid, args, options):
    """Launch a cuTile kernel, or compile it only (an older driver or a
    foreign target, see _slice_target): tileiras builds a cubin for the
    target architecture from a signature of the actual arguments. The
    `static` option makes their shapes and strides compile-time constants;
    otherwise they are runtime values, as for a launch. A localization
    probe may force the optimization level (TILESMITH_CUTILE_OPT_LEVEL)."""
    import os
    import sys
    import cuda.tile as ct
    state = globals().get('_SLICE_CUTILE') or {}
    hints = {k: options[k] for k in ('opt_level', 'occupancy', 'num_ctas', 'num_worker_warps') if k in options}
    if os.environ.get('TILESMITH_CUTILE_OPT_LEVEL'):
        hints['opt_level'] = int(os.environ['TILESMITH_CUTILE_OPT_LEVEL'])
    try:
        _slice_cutile_build(kernel, grid, args, options, hints, state)
    except Exception as exc:
        # A Python exception escaping cuTile's own code (not one of its
        # TileErrors) is a front-end crash, whatever its type.
        import traceback
        frames = traceback.extract_tb(exc.__traceback__)
        if (not isinstance(exc, getattr(ct, 'TileError', ())) and frames
                and '/cuda/tile/' in frames[-1].filename.replace('\\', '/')):
            print(f'TILESMITH_CUTILE_CRASH={type(exc).__name__}', file=sys.stderr, flush=True)
        raise


def _slice_cutile_build(kernel, grid, args, options, hints, state):
    """Launch the kernel with ct.launch, or compile it for the target only
    (see _slice_cutile_launch)."""
    import io
    import torch
    import cuda.tile as ct
    kern = kernel.replace_hints(**hints) if hints else kernel
    if not state.get('compile_only') and not options.get('compile_only'):
        ct.launch(torch.cuda.current_stream(), grid, kern, tuple(args))
        return
    from cuda.tile.compilation import ArrayConstraint, CallingConvention, KernelSignature, export_kernel
    try:
        from cuda.tile.compilation import ScalarConstraint
    except ImportError:   # a scalar is then exported as its constant value
        ScalarConstraint = None
    import inspect
    names = {'bool': 'bool_'}
    static = bool(options.get('static'))
    parameters = []
    # an array annotated ct.IndexedWithInt64 is exported with 64-bit indices
    function = getattr(kernel, '_pyfunc', None)
    annotations = getattr(function, '__annotations__', None) or {}
    try:
        argument_names = list(inspect.signature(function).parameters) if function is not None else []
    except (TypeError, ValueError):
        argument_names = []
    for position, arg in enumerate(args):
        wide = (position < len(argument_names)
                and annotations.get(argument_names[position]) is getattr(ct, 'IndexedWithInt64', object()))
        if isinstance(arg, torch.Tensor):
            align = 16
            while align > 1 and arg.data_ptr() % align:
                align //= 2
            dtype = str(arg.dtype).replace('torch.', '')
            parameters.append(ArrayConstraint(
                getattr(ct, names.get(dtype, dtype)), arg.dim(), index_dtype=ct.int64 if wide else ct.int32,
                stride_lower_bound_incl=0,
                alias_groups=(), may_alias_internally=False,
                stride_constant=list(arg.stride()) if static else None,
                shape_constant=list(arg.shape) if static else None, base_addr_divisible_by=align))
        elif (ScalarConstraint is not None and isinstance(arg, (bool, int, float))
              and position < len(argument_names) and argument_names[position] not in annotations):
            # An unannotated scalar is a runtime parameter of ct.launch (pyfront's N): export it
            # as one, not as the constant its value would fold into (ct.Constant ones stay constants).
            parameters.append(ScalarConstraint(ct.bool_ if isinstance(arg, bool)
                                               else ct.int32 if isinstance(arg, int) else ct.float32))
        else:
            parameters.append(arg)
    signature = KernelSignature(parameters, CallingConvention.cutile_python_v2())
    export_kernel(kern, [signature], io.BytesIO(), gpu_code=state.get('arch', 'sm_89'), output_format='cubin')


CUTILE_HELPERS = (
    _slice_cutile_toolkit, _slice_cutile_features, _slice_edge,
    _slice_cutile_launch, _slice_cutile_build,
)

# The first lines of a cuTile harness: the compatibility loader must be in
# place before cuda.tile is imported (see _slice_cutile_compat).
CUTILE_IMPORT = '\n'.join([
    inspect.getsource(_slice_cutile_image),
    '',
    inspect.getsource(_slice_cutile_compat),
    '',
    '_slice_cutile_compat()',
    'import cuda.tile as ct',
])

SOURCES_CUTILE = '\n\n'.join(inspect.getsource(fn) for fn in CUTILE_HELPERS)
