import argparse
import json

import pytest
import torch

from cnn_mamba.score_chromosome import site_probabilities
from cnn_mamba.scoring_precision import add_precision_argument, check_complete_precision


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
