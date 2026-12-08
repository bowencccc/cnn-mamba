import argparse
import json

import pytest

from cnn_mamba.score_chromosome import add_precision_argument, check_complete_precision


def test_precision_default_and_completed_outputs(tmp_path):
    parser = argparse.ArgumentParser()
    add_precision_argument(parser)
    assert parser.parse_args([]).precision == "fp32"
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
