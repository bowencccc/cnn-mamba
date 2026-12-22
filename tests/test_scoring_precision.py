import argparse
import json

import pytest
import torch

from cnn_mamba.score_chromosome import (
    add_precision_argument, check_complete_precision, site_probabilities,
)


def test_precision_default_and_override():
    parser = argparse.ArgumentParser()
    add_precision_argument(parser)
    assert parser.parse_args([]).precision == "bf16"
    assert parser.parse_args(["--precision", "fp32"]).precision == "fp32"


def test_site_probabilities_use_fp32():
    logits = torch.tensor([[1., 2., 3.]], dtype=torch.bfloat16)
    actual = torch.from_numpy(site_probabilities(logits))
    torch.testing.assert_close(actual, logits.float().softmax(-1))


def test_completed_outputs(tmp_path):
    assert not check_complete_precision(tmp_path, "bf16")
    (tmp_path / ".complete.json").write_text("{}")
    (tmp_path / "metadata.json").write_text("{}")
    assert check_complete_precision(tmp_path, "fp32")
    with pytest.raises(SystemExit, match="complete at precision fp32"):
        check_complete_precision(tmp_path, "bf16")
    (tmp_path / "metadata.json").write_text(json.dumps({"precision": "bf16"}))
    assert check_complete_precision(tmp_path, "bf16")
    with pytest.raises(SystemExit, match="complete at precision bf16"):
        check_complete_precision(tmp_path, "fp32")


def test_site_joint_and_fused_scoring(tmp_path, monkeypatch):
    import sys
    import numpy as np
    import pysam
    from cnn_mamba import score_chromosome as site, score_joint_frame_chromosome as joint

    fasta = tmp_path / "test.fa"
    fasta.write_text(">chr\nATGGTAGTAACCGTATT\n")
    pysam.faidx(str(fasta))
    calls = []

    def model(sequence, *, return_joint_frame=False):
        calls.append(return_joint_frame)
        logits = torch.nn.functional.one_hot(sequence, 5).float()
        heads = (logits[..., :3], logits[..., 1:4])
        return heads + (logits[..., :4],) if return_joint_frame else heads

    def load(path, *, require_joint=False):
        return {"config": {}, "epoch": 1, "optimizer_step": 2}, model, torch.device("cpu"), 8, 4

    def run(module, name, *options):
        calls.clear()
        monkeypatch.setattr(module, "load_scorer", load)
        monkeypatch.setattr(sys, "argv", [
            "score", "--fasta", str(fasta), "--chrom", "chr", "--checkpoint", "test.pt",
            "--batch-size", "2", "--precision", "fp32", "--output-dir", str(tmp_path / name),
            *options,
        ])
        module.main()
        # Five overlapping windows, including a padded tail, in three forwards.
        assert calls == [module is joint] * 3

    run(site, "sites", "--save-log-probs")
    options = ("--temperature", "2", "--save-logits")
    run(joint, "joint", *options)
    run(joint, "both", *options, "--sites-output-dir", str(tmp_path / "both-sites"))
    for separate, fused in [("sites", "both-sites"), ("joint", "both")]:
        expected = {p.name for p in (tmp_path / separate).glob("*.npy")
                    if not p.name.endswith("_log_probs.npy")}
        assert {p.name for p in (tmp_path / fused).glob("*.npy")} == expected
        for path in (tmp_path / fused).glob("*.npy"):
            np.testing.assert_array_equal(np.load(path), np.load(tmp_path / separate / path.name))
    logs = np.load(tmp_path / "sites/start_log_probs.npy")
    np.testing.assert_allclose(np.exp(logs[:, 1]), np.load(tmp_path / "sites/start_scores.npy"))
    raw = torch.from_numpy(np.load(tmp_path / "both/joint_frame_logits.npy"))
    np.testing.assert_allclose(np.load(tmp_path / "both/joint_frame_probabilities.npy"),
                               (raw / 2).softmax(-1).numpy())
