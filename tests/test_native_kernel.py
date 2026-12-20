import unittest
from unittest.mock import patch

import yale.native_kernel as nk


class NativeKernelPlatformTests(unittest.TestCase):
    def test_shared_library_extension_for_linux_and_macos(self):
        self.assertEqual(nk.shared_library_ext('linux'), '.so')
        self.assertEqual(nk.shared_library_ext('darwin'), '.dylib')

    def test_shared_library_extension_rejects_unsupported_platform(self):
        with self.assertRaisesRegex(RuntimeError, 'Linux and macOS'):
            nk.shared_library_ext('win32')

    def test_load_kernel_looks_for_dylib_on_macos(self):
        with patch.object(nk.sys, 'platform', 'darwin'):
            with self.assertRaisesRegex(RuntimeError, r'nonexistent_kernel\.dylib not found'):
                nk.load_kernel('nonexistent_kernel', 'sym', [])
