import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from summarize_results import parse_profile
class ProfileTests(unittest.TestCase):
 def test_sdk_stats_sections_and_units(self):
  # Parser fixture only: these are not measured lab results.
  text='''Init Stats:
---------
    NetRun: 23000 us
De-Init Stats:
---------
    NetRun: 700 us
Execute Stats (Overall):
    NetRun IPS (includes IO and misc. time): 123.4 inf/sec
Execute Stats (Average):
Total Inference Time:
Graph 0 (resnet18_fashionmnist):
    NetRun: 2500 us
    Backend (Accelerator (execute) time): 800 us
Execute Stats (Min):
    NetRun: 2400 us
Execute Stats (Max):
    NetRun: 2700 us
'''
  r=parse_profile(text)
  self.assertEqual(r['avg_us'],2500);self.assertEqual(r['min_us'],2400);self.assertEqual(r['max_us'],2700)
  self.assertEqual(r['init_us'],23000);self.assertEqual(r['deinit_us'],700);self.assertEqual(r['throughput_ips'],123.4);self.assertEqual(r['spread_us'],300)
 def test_missing_metrics_are_unknown(self):
  self.assertTrue(all(v is None for v in parse_profile('unrecognized profile format').values()))

class CSVTests(unittest.TestCase):
 def test_exact_execute_count_and_variability(self):
  import tempfile
  import summarize_results as s
  self.assertTrue(hasattr(s,'parse_csv_profile'),'CSV profile measurements are not implemented')
  with tempfile.TemporaryDirectory() as t:
   f=Path(t)/'profile.csv';head='Msg Timestamp, Message, Time, Unit of Measurement, Timing Source, Event Level, Event Identifier\n'
   lines=[f'{i},EXECUTE,{100+i},US,NETRUN,ROOT,Graph 0: model\n' for i in range(100)]
   f.write_text(head+''.join(lines)+'100,EXECUTE IPS,99.5,INF/SEC,NETRUN,ROOT,null\n')
   r=s.parse_csv_profile(f);self.assertEqual(r['profiled_inferences'],100);self.assertEqual(r['avg_us'],149.5);self.assertEqual(r['min_us'],100);self.assertEqual(r['max_us'],199);self.assertEqual(r['throughput_ips'],99.5)
   self.assertAlmostEqual(r['stddev_us'],28.8660700477)
   f.write_text(head+''.join(lines[:99]))
   with self.assertRaises(ValueError):s.parse_csv_profile(f)

if __name__=='__main__':unittest.main()
