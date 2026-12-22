set -u
cd /home/bchen103/cnn-mamba
PY=$HOME/miniforge3/envs/cnn_mamba_k7/bin/python
D=data/processed/coleoptera_eviann_w10_perisoform_v1/w10
ev() { PYTHONPATH=src $PY scripts/evaluate_checkpoint_val.py --checkpoint "$1" --data-root $D --split val --batch-size 8 --workers 2 --output "$2"; }
ev /home/bchen103/hmc_old_recipe_dmel_v1/runs/hmc_seed43_ep007/dmelseed42/chrxtrain/w10/epoch_checkpoints/epoch_001.pt results/hmc_old_recipe_dmel_v1/epoch0/sanity_seed43_epoch1.json
ev /home/bchen103/hmc_old_recipe_dmel_v1/models/human_mouse_chicken_refseq_splicehuman_seed43_chr1held_epoch007_inference.pt results/hmc_old_recipe_dmel_v1/epoch0/seed43_epoch0.json
ev /home/bchen103/hmc_old_recipe_dmel_v1/models/human_mouse_chicken_refseq_splicehuman_seed45_chr1held_epoch004_inference.pt results/hmc_old_recipe_dmel_v1/epoch0/seed45_epoch0.json
ev /home/bchen103/hmc_old_recipe_dmel_v1/models/human_mouse_chicken_refseq_splicehuman_seed42_chr1held_epoch003_inference.pt results/hmc_old_recipe_dmel_v1/epoch0/seed42_epoch0.json
