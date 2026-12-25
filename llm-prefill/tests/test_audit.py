import copy
import hashlib
import json
from pathlib import Path
import unittest
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import audit


class TTFTTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.file = audit.ROOT/"results/profiles.jsonl"
        cls.sample = json.loads(cls.file.read_text().splitlines()[0])

    def test_archive_matches_report(self):
        rows = audit.summarize(audit.read_trials(self.file))
        audit.verify(rows, audit.ROOT/"results/expected_summary.csv")
        self.assertEqual(len(rows), 22)

    def test_unit_guard(self):
        record = copy.deepcopy(self.sample)
        profile = json.loads(record["profile_text"])
        query = next(e for e in profile["components"][0]["events"] if e["type"] == "GenieDialog_query")
        query["time-to-first-token"]["unit"] = "ms"
        record["profile_text"] = json.dumps(profile)
        record["sha256"] = hashlib.sha256(record["profile_text"].encode()).hexdigest()
        with self.assertRaisesRegex(ValueError, "units"):
            audit.parse_profile(record)

    def test_digest_guard(self):
        record = dict(self.sample, profile_text=self.sample["profile_text"]+" ")
        with self.assertRaisesRegex(ValueError, "digest"):
            audit.parse_profile(record)

    def test_duplicate_repetitions(self):
        trial = audit.parse_profile(self.sample)
        with self.assertRaisesRegex(ValueError, "repeats"):
            audit.summarize([trial, trial, trial])

    def test_block_candidates(self):
        self.assertEqual(audit.possible_block_sizes([(63,68),(126,132),(191,196)]), [64,65])
        self.assertEqual(audit.possible_block_sizes([(126,132),(255,261),(380,387)]), [128])


if __name__ == "__main__":
    unittest.main()
