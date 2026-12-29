"""Regression and synthetic-token tests. Fixtures contain no source passages."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import syntactic_genome_tokenizer as tok
import verify_replication


class Replication(unittest.TestCase):
    def test_ql(self):
        import verify_ql_v1_1
        verify_ql_v1_1.main()

    def test_full_replay(self):
        verify_replication.main()

    def test_bilingual_symbols(self):
        self.assertEqual(tok.VOCAB_SIZE, 48)
        for zh, text in [(False, "This is a test."), (True, "今天的天气很好。")]:
            ids = tok.tokenize(text, zh)
            self.assertTrue(all(0 <= k < 48 for k in ids))
            self.assertTrue(any(k > 8 for k in ids))
            self.assertEqual(ids[-2:], [7, 0])
            views = tok.features(("", text, zh, False))[1]
            self.assertEqual(views["II"].size, 47**2)
            self.assertEqual(views["I"].size, 39**2)
            self.assertEqual(views["F"].size, 39**2)

    def test_inserted_stops(self):
        for zh, units, width in [
            (
                False,
                "We write the small numbers in a book and then we add them together".split() * 80,
                64,
            ),
            (True, list("我在桌上放了三个蓝色的杯子然后慢慢倒水" * 60), 96),
        ]:
            joiner, stop = ("", "。") if zh else (" ", ". ")
            raw = joiner.join(units)
            marked = stop.join(joiner.join(units[i : i + 13]) for i in range(0, len(units), 13))
            a, b = [tok.fixed_window_profile(x, zh) for x in (raw, marked)]
            self.assertAlmostEqual(a.sum(), 1)
            self.assertEqual(tok.jsd(a, b), 0.0)
            # Compare with explicit independent windows to check the window width.
            rows = [
                tok.sentence(joiner.join(units[i : i + width]), zh)[0]
                for i in range(0, len(units), width)
            ]
            self.assertEqual(tok.jsd(a, tok.matrix(rows, 39)), 0.0)
            self.assertGreater(
                tok.jsd(
                    tok.matrix(tok.sentence(raw, zh), 47), tok.matrix(tok.sentence(marked, zh), 47)
                ),
                0,
            )


if __name__ == "__main__":
    unittest.main()
