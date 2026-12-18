import torch

from cnn_mamba.train import QualityOrderSampler, load_window_quality


def write_split(root, split, rows):
    directory = root / split
    directory.mkdir()
    for name, _ in rows:
        (directory / name).write_bytes(b"")
    with open(root / f"{split}_window_quality.tsv", "w") as handle:
        handle.write("file\tquality\tlabel_transcripts\tlow_quality_transcripts\tfocal_transcript\n")
        for name, quality in rows:
            handle.write(f"{name}\t{quality}\t1\t{int(quality == 'lq')}\tT\n")
    return [str(directory / name) for name, _ in rows]


def test_load_window_quality_reads_each_split_sidecar(tmp_path):
    files = write_split(tmp_path, "train", [("a_plus_0_0.npz", "hq"), ("a_plus_5_0.npz", "lq")])
    files += write_split(tmp_path, "test", [("X_plus_0_0.npz", "lq")])
    assert load_window_quality(files) == ["hq", "lq", "lq"]


def test_quality_order_sampler_visits_each_window_once_in_group_order():
    quality = ["lq", "hq", "hq", "lq", "hq", "lq", "lq"]
    hq = {i for i, value in enumerate(quality) if value == "hq"}
    for first in ("hq", "lq"):
        sampler = QualityOrderSampler(quality, first, torch.Generator().manual_seed(0))
        order = list(sampler)
        assert len(order) == len(sampler) == len(quality)
        assert sorted(order) == list(range(len(quality)))
        head = set(order[:len(hq)]) if first == "hq" else set(order[-len(hq):])
        assert head == hq


def test_quality_order_sampler_reshuffles_within_groups_each_epoch():
    quality = ["hq"] * 20 + ["lq"] * 20
    sampler = QualityOrderSampler(quality, "hq", torch.Generator().manual_seed(1))
    assert list(sampler) != list(sampler)
