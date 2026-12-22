# Cross-evaluation: RefSeq-label model vs Rodentia-EviAnn-label model (2026-11-30)

This compares two models on the same validation data, using the same
validation chromosomes (chr2, 5, 9, 10, 22):

- **A**: `runs/human/human_union_refseq_labels_v1/chr1held/best_model_epoch010_snapshot.pt`.
  Trained on RefSeq labels with union windows; chr1 held out; epoch 10.
- **homelab**: `runs/human/human_rodentia_joint_frame_beta010_es5_bf16_homelab/chr1train/best_model.pt`.
  Trained on Rodentia EviAnn labels with EviAnn windows; chr1 included in
  training; epoch 5.

Each checkpoint is scored on the other model's validation windows with
`scripts/evaluate_checkpoint_val.py`, which calls `train.evaluate()` and
reports RefSeq site AP. The diagonal entries are taken from each run's
training log.

| Validation windows | Model (training labels) | Donor | Acceptor | Start | Stop | Mean |
|---|---|---:|---:|---:|---:|---:|
| Union (73,021) | A (RefSeq) | 0.9102 | 0.8736 | 0.4571 | 0.3906 | 0.6579 |
| Union (73,021) | homelab (EviAnn) | **0.9155** | **0.8818** | **0.4639** | **0.4211** | **0.6706** |
| EviAnn (63,263) | A (RefSeq) | 0.9172 | 0.8814 | 0.4741 | 0.4162 | 0.6722 |
| EviAnn (63,263) | homelab (EviAnn) | **0.9225** | **0.8900** | **0.4823** | **0.4454** | **0.6851** |

On both validation sets, the EviAnn-trained model scores at least as well as
the RefSeq-trained model on every task. Stop has the largest gap, about 0.03.
Training on RefSeq labels therefore does not lift start/stop AP, so label
noise is not what limits Human site AP.

Remaining confounders:

- homelab trained with chr1, which adds about 8% more data. A did not.
- The two runs trained on different window sets (177k vs 205k windows).

Arm B uses Rodentia labels with A's windows and also holds out chr1. It
removes both confounders.
