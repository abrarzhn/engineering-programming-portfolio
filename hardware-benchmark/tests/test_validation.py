import importlib.util, sys, unittest, tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
spec=importlib.util.find_spec('lab4_validation')
if spec:
 import lab4_validation as v
class ValidationTests(unittest.TestCase):
 def setUp(self):
  self.assertIsNotNone(spec, 'Lab 4 validation module is not implemented')
 def test_reject_missing_or_extra_results(self):
  with tempfile.TemporaryDirectory() as t:
   p=Path(t);(p/'Result_0').mkdir();np.arange(10,dtype='<f4').tofile(p/'Result_0'/'output.raw')
   with self.assertRaises(ValueError):v.outputs(p,np.zeros(100,dtype=int))
 def test_reject_wrong_dtype_and_nonfinite(self):
  with tempfile.TemporaryDirectory() as t:
   p=Path(t)
   for i in range(100):
    (p/f'Result_{i}').mkdir();np.arange(10,dtype='<f4').tofile(p/f'Result_{i}'/'output.raw')
   self.assertEqual(v.outputs(p,np.full(100,9))['correct'],100)
   np.arange(10,dtype='u1').tofile(p/'Result_8'/'output.raw')
   with self.assertRaises(ValueError):v.outputs(p,np.full(100,9))
   np.full(10,np.nan,dtype='<f4').tofile(p/'Result_8'/'output.raw')
   with self.assertRaises(ValueError):v.outputs(p,np.full(100,9))
 def test_reject_wrong_architecture(self):
  with tempfile.TemporaryDirectory() as t:
   p=Path(t)/'elf';b=bytearray(64);b[:6]=b'\x7fELF\x02\x01';b[18:20]=(62).to_bytes(2,'little');p.write_bytes(b)
   with self.assertRaises(ValueError):v.elf_machine(p,183)
 def test_sample_exactly_matches_slide(self):
  import random
  self.assertEqual(v.indices(),random.Random(42).sample(range(10000),100))
if __name__=='__main__':unittest.main()
