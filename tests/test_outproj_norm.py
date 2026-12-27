"""Checkpoint and constructor compatibility for optional Mamba3 normalization."""
import unittest
from unittest.mock import patch

import torch
from torch import nn

from cnn_mamba.model import (SpliceMamba, model_from_checkpoint,
                             outproj_norm_for_resume, state_dict_has_outproj_norm)


class FakeMamba(nn.Module):
    def __init__(self, d_model, d_state, headdim, is_outproj_norm=False):
        super().__init__()
        self.proj = nn.Linear(d_model, d_model)
        if is_outproj_norm:
            self.norm = nn.LayerNorm(d_model, bias=False)


class OldMamba(nn.Module):
    def __init__(self, d_model, d_state, headdim):
        super().__init__()


class OutprojNormTests(unittest.TestCase):
    def test_default_accepts_old_mamba_signature(self):
        with patch("cnn_mamba.model.Mamba3", OldMamba):
            SpliceMamba(d_model=16, d_state=8, n_layers=1)

    def test_resume_uses_checkpoint_architecture(self):
        for requested in (False, True):
            self.assertEqual(outproj_norm_for_resume(requested, None), requested)
            self.assertFalse(outproj_norm_for_resume(requested, {"model_state_dict": {}}))
            self.assertTrue(outproj_norm_for_resume(
                requested, {"model_state_dict": {"layers.0.fw.norm.weight": 1}}))

    def test_checkpoint_roundtrip_both_architectures(self):
        with patch("cnn_mamba.model.Mamba3", FakeMamba):
            for architecture in ("mamba", "cnn_mamba"):
                for enabled in (False, True):
                    with self.subTest(architecture=architecture, enabled=enabled):
                        config = {"d_model": 16, "d_state": 8, "n_layers": 2,
                                  "architecture": architecture}
                        model = SpliceMamba(**config, outproj_norm=enabled)
                        state = model.state_dict()
                        self.assertEqual(state_dict_has_outproj_norm(state), enabled)
                        # Older checkpoints can omit the option in config.
                        restored = model_from_checkpoint({"config": config, "model_state_dict": state})
                        for key, value in state.items():
                            self.assertTrue(torch.equal(value, restored.state_dict()[key]))
                        norm_keys = [k for k in state if k.endswith(("fw.norm.weight", "bw.norm.weight"))]
                        self.assertEqual(len(norm_keys), 4 if enabled else 0)


if __name__ == "__main__":
    unittest.main()
