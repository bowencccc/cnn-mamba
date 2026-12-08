import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from cnn_mamba.average_predictions import TASKS, average_frames, average_scores


def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


class LogitAveragingTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.rng = np.random.default_rng(0)

    def tearDown(self):
        self.tmp.cleanup()

    def test_site_logit_average_matches_softmax_of_mean_logits(self):
        n, models = 50, 3
        logits = self.rng.normal(scale=4, size=(models, n, 3))
        positions = np.arange(n, dtype=np.uint32) * 7
        meta = {"chromosome": "chrX", "candidate_counts": {t: n for t in TASKS}}
        dirs = []
        for m in range(models):
            d = self.root / f"m{m}"
            d.mkdir()
            # per-model, per-position constant shift: log-softmax removes it anyway
            shifted = logits[m] + self.rng.normal(size=(n, 1))
            log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
            for task in TASKS:
                np.save(d / f"{task}_positions0.npy", positions)
                np.save(d / f"{task}_log_probs.npy", log_probs.astype(np.float32))
                np.save(d / f"{task}_scores.npy", np.exp(log_probs[:, 1]).astype(np.float32))
            (d / "metadata.json").write_text(json.dumps(meta | {"checkpoint": f"m{m}"}))
            (d / ".complete.json").write_text("{}")
            dirs.append(d)
        out = self.root / "out"
        average_scores(dirs, out, "logit")
        expected = softmax(logits.mean(axis=0))
        for task, cls in (("donor", 1), ("acceptor", 2), ("start", 1), ("stop", 2)):
            np.testing.assert_allclose(np.load(out / f"{task}_scores.npy"), expected[:, cls], rtol=1e-5, atol=1e-7)
        average_scores(dirs, self.root / "prob", "prob")
        np.testing.assert_allclose(np.load(self.root / "prob/donor_scores.npy"),
                                   softmax(logits).mean(axis=0)[:, 1], rtol=1e-5, atol=1e-7)

    def test_frame_logit_average_matches_softmax_of_mean_calibrated_logits(self):
        n, models = 40, 2
        logits = self.rng.normal(scale=5, size=(models, n, 4))
        meta = {"class_order": ["noncoding", "frame0", "frame1", "frame2"], "chromosome_length": n,
                "calibration_json": None, "vector_scale": None, "vector_bias": None}
        dirs = []
        for m in range(models):
            d = self.root / f"f{m}"
            d.mkdir()
            np.save(d / "joint_frame_probabilities.npy", softmax(logits[m]).astype(np.float32))
            (d / "metadata.json").write_text(json.dumps(meta | {"checkpoint": f"f{m}"}))
            (d / ".complete.json").write_text("{}")
            dirs.append(d)
        out = self.root / "fout"
        average_frames(dirs, out, "logit")
        expected = softmax(logits.mean(axis=0))
        np.testing.assert_allclose(np.load(out / "joint_frame_probabilities.npy"), expected, rtol=1e-5, atol=1e-7)
        np.testing.assert_array_equal(np.load(out / "joint_frame_argmax.npy"), expected.argmax(axis=1))
        self.assertIn("logit", json.loads((out / "metadata.json").read_text())["prediction_average_method"])


if __name__ == "__main__":
    unittest.main()
