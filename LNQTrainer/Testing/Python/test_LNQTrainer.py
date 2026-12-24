"""Smoke tests for LNQTrainer. Runs in Slicer's CTest environment, with no server."""

import unittest

import numpy as np
import slicer


class LNQTrainerSmokeTest(unittest.TestCase):

    def test_module_registered(self):
        self.assertIn("LNQTrainer", slicer.app.moduleManager().modulesNames())

    def test_module_loadable(self):
        slicer.util.selectModule("LNQTrainer")
        self.assertIsNotNone(slicer.modules.lnqtrainer.widgetRepresentation())

    def test_shares_the_wire_format_with_the_server(self):
        from LNQTrainerLib import link  # noqa: F401  (puts the server package on sys.path)
        from lnq_trainer_server import candidates, codec

        codes = np.zeros((4, 5, 6), dtype=np.uint16)
        codes[1, 2, 3] = codec.code(0.5)
        self.assertTrue(np.array_equal(codec.unpack_codes(codec.pack_codes(codes)), codes))
        self.assertEqual(candidates.grow(codes, (1, 2, 3), 1).size, 1)


if __name__ == "__main__":
    unittest.main()
