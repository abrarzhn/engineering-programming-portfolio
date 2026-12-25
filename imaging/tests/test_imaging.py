import unittest
import numpy as np
from restoration_demo import run,transfer,wiener


class RestorationTests(unittest.TestCase):
    def test_constant_signal(self):
        p=np.ones((3,3))/9
        h=transfer(p,(16,16))
        self.assertAlmostEqual(h[0,0].real,1.0)
        np.testing.assert_allclose(wiener(np.ones((16,16)),p,.01),1/1.01)
    def test_measured_psf_improves_example(self):
        *_,blur,restored=run()
        self.assertGreater(restored,blur)
    def test_invalid_regularization(self):
        with self.assertRaises(ValueError):
            wiener(np.ones((8,8)),np.ones((3,3))/9,0)
