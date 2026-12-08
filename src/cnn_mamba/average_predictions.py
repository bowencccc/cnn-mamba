"""Average model outputs (prediction ensembling) instead of model weights.

Site scores: arithmetic mean of each task's candidate probabilities
(``<task>_scores.npy``); candidate positions must be identical across inputs.
Joint frame: arithmetic mean of the calibrated 4-state probabilities
(``joint_frame_probabilities.npy``, each input already vector-scaled with its
own calibration); argmax recomputed. Outputs keep the input schemas so that
evaluate_candidates / export_uniann_scores / export_joint_frame_tsv run
unchanged.

``--method logit`` (pre-softmax logit averaging, i.e. a normalised geometric
mean of the class distributions): site scores average each model's 3-class
log-softmax (``<task>_log_probs.npy`` from score_chromosome --save-log-probs)
and re-apply the softmax; joint frame averages log of each model's
vector-scaled probabilities, which equals averaging the calibrated logits
because each model's log-normaliser is constant across classes and cancels in
the softmax.
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

TASKS = ("donor", "acceptor", "start", "stop")
CLASS_INDEX = {"donor": 1, "acceptor": 2, "start": 1, "stop": 2}
CHUNK = 2_000_000
TINY = np.finfo(np.float32).tiny
METHOD_TEXT = {
    "prob": ("arithmetic mean of candidate probabilities",
             "arithmetic mean of per-model vector-scaled probabilities"),
    "logit": ("softmax of the mean per-model 3-class log-softmax (logit averaging)",
              "softmax of the mean per-model vector-scaled log-probabilities (logit averaging)"),
}


def softmax_rows(values):
    values = values - values.max(axis=1, keepdims=True)
    np.exp(values, out=values)
    values /= values.sum(axis=1, keepdims=True)
    return values


def average_scores(dirs, out, method="prob"):
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((dirs[0] / "metadata.json").read_text())
    for task in TASKS:
        pos = np.load(dirs[0] / f"{task}_positions0.npy")
        shape = pos.shape if method == "prob" else pos.shape + (3,)
        acc = np.zeros(shape, dtype=np.float64)
        for d in dirs:
            if not np.array_equal(np.load(d / f"{task}_positions0.npy", mmap_mode="r"), pos):
                raise ValueError(f"{task} candidate positions differ: {d}")
            acc += np.load(d / (f"{task}_scores.npy" if method == "prob" else f"{task}_log_probs.npy"))
        acc /= len(dirs)
        if method == "logit":
            acc = softmax_rows(acc)[:, CLASS_INDEX[task]]
        np.save(out / f"{task}_scores.npy", acc.astype(np.float32))
        shutil.copyfile(dirs[0] / f"{task}_positions0.npy", out / f"{task}_positions0.npy")
    if (dirs[0] / "stop_motif_codes.npy").exists():
        codes = np.load(dirs[0] / "stop_motif_codes.npy")
        for d in dirs[1:]:
            if not np.array_equal(np.load(d / "stop_motif_codes.npy"), codes):
                raise ValueError(f"stop motif codes differ: {d}")
        shutil.copyfile(dirs[0] / "stop_motif_codes.npy", out / "stop_motif_codes.npy")
    for d in dirs[1:]:
        m = json.loads((d / "metadata.json").read_text())
        for key in ("chromosome", "fasta_sequence_name", "strand", "window_size", "stride", "candidate_counts"):
            if m.get(key) != meta.get(key):
                raise ValueError(f"metadata {key} differs: {d}")
    meta |= {"checkpoint": "prediction_average", "checkpoint_epoch": None, "checkpoint_step": None,
             "prediction_average_sources": [json.loads((d / "metadata.json").read_text())["checkpoint"] for d in dirs],
             "prediction_average_method": METHOD_TEXT[method][0]}
    (out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    shutil.copyfile(dirs[0] / ".complete.json", out / ".complete.json")


def average_frames(dirs, out, method="prob"):
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((dirs[0] / "metadata.json").read_text())
    srcs = [np.load(d / "joint_frame_probabilities.npy", mmap_mode="r") for d in dirs]
    if any(s.shape != srcs[0].shape for s in srcs):
        raise ValueError("joint-frame probability shapes differ")
    prob = np.lib.format.open_memmap(out / "joint_frame_probabilities.npy", mode="w+",
                                     dtype=np.float32, shape=srcs[0].shape)
    argmax = np.lib.format.open_memmap(out / "joint_frame_argmax.npy", mode="w+",
                                       dtype=np.uint8, shape=srcs[0].shape[:1])
    for i in range(0, srcs[0].shape[0], CHUNK):
        if method == "prob":
            acc = sum(np.asarray(s[i:i + CHUNK], dtype=np.float64) for s in srcs) / len(srcs)
        else:
            acc = softmax_rows(sum(np.log(np.maximum(np.asarray(s[i:i + CHUNK], dtype=np.float64), TINY))
                                   for s in srcs) / len(srcs))
        prob[i:i + CHUNK] = acc
        argmax[i:i + CHUNK] = acc.argmax(axis=1)
    prob.flush(), argmax.flush()
    sources = []
    for d in dirs:
        m = json.loads((d / "metadata.json").read_text())
        if m["class_order"] != meta["class_order"] or m["chromosome_length"] != meta["chromosome_length"]:
            raise ValueError(f"joint-frame metadata differs: {d}")
        sources.append({k: m[k] for k in ("checkpoint", "calibration_json", "vector_scale", "vector_bias")})
    meta |= {"checkpoint": "prediction_average", "checkpoint_epoch": None,
             "calibration_method": ("prediction_average_of_vector_scaled" if method == "prob"
                                    else "logit_average_of_vector_scaled"),
             "calibration_json": None, "vector_scale": None, "vector_bias": None,
             "prediction_average_sources": sources,
             "prediction_average_method": METHOD_TEXT[method][1]}
    (out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    shutil.copyfile(dirs[0] / ".complete.json", out / ".complete.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--score-dirs", type=Path, nargs="+", required=True)
    p.add_argument("--frame-dirs", type=Path, nargs="+", required=True)
    p.add_argument("--output-score-dir", type=Path, required=True)
    p.add_argument("--output-frame-dir", type=Path, required=True)
    p.add_argument("--method", choices=("prob", "logit"), default="prob")
    a = p.parse_args()
    if len(a.score_dirs) != len(a.frame_dirs) or len(a.score_dirs) < 2:
        p.error("need the same number (>= 2) of score and frame directories")
    average_scores(a.score_dirs, a.output_score_dir, a.method)
    average_frames(a.frame_dirs, a.output_frame_dir, a.method)
    print(f"{a.method}-averaged {len(a.score_dirs)} predictions -> {a.output_score_dir}, {a.output_frame_dir}", flush=True)


if __name__ == "__main__":
    main()
