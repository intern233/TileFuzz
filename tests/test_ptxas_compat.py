"""Unit tests for the CUDA 13 -> CUDA 12 cubin ELF header rewriter."""
import struct
import unittest

from tilefuzz.backends.ptxas_compat import cubin_header_cuda12


class TestPtxasCompat(unittest.TestCase):
    def test_rewrites_cuda13_header_to_cuda12(self):
        # Minimal 64-byte ELF header with OSABI 0x41, ABI 8, sm_89 encoded in e_flags byte 1.
        header = bytearray(64)
        header[0:4] = b"\x7fELF"
        header[7] = 0x41
        header[8] = 8
        sm = 89
        struct.pack_into("<I", header, 0x30, sm << 8)
        patched = cubin_header_cuda12(bytes(header))
        self.assertEqual(patched[7], 0x33)
        self.assertEqual(patched[8], 7)
        flags = struct.unpack_from("<I", patched, 0x30)[0]
        self.assertEqual(flags, (sm << 16) | 0x500 | sm)

    def test_leaves_cuda12_header_untouched(self):
        header = bytearray(64)
        header[0:4] = b"\x7fELF"
        header[7] = 0x33
        header[8] = 7
        orig_flags = (89 << 16) | 0x500 | 89
        struct.pack_into("<I", header, 0x30, orig_flags)
        self.assertEqual(cubin_header_cuda12(bytes(header)), bytes(header))


if __name__ == "__main__":
    unittest.main()
