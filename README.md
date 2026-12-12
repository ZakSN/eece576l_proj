## This repository contains code for Zakary Nafziger's 2026W1 EECE576L final project.

Critical dependencies are PyTorch and PyG (Pytorch Geometric).
The dataset is submitted seperately.
For the below commands assume all datafiles are located in `${GRAPHS}`.
To recreate the experiments/data tables, run these commands from repo root.

All experiments can be run on hydra2.ubc.ece.ca.

The largest component of pre-existing code is the fpga2024 routing contest submodule.
This submodule contains a wirelength analyzer that I wrote while working at AMD, and is our stand in for a proper timing analyzer.

### Table 1 -- dataset statistics:
```
python3 scripts/collect_dataset_stats.py ${GRAPHS}/*
```

### Table 3 -- timing failure prediction
```
python3 scripts/back_to_back_eval.py --classical ${GRAPHS}/* # Very slow
```

### Table 4 -- Stage 2 ablations:
```
python3 scripts/ablation.py --model=router ${GRAPHS}/* # Very slow
```

### Table 5 -- Comparison of graph layers:
```
python3 scripts/layer_experiment.py --model=router ${GRAPHS}/* # very slow
```

### Table 6 -- test accuracy by distribution:

row 1 -- fast:
```
python3 scripts/routergnn_training.py --seed=597008899 ${GRAPHS}/[!v]* # assumes, vortex graphs have not been renamed
```
row 2 -- slow:
```
python3 scripts/routergnn_training.py --seed=597008899 ${GRAPHS}/vortex* # assumes, vortex graphs have not been renamed
```
row 3 -- moderate:
```
python3 scripts/routergnn_training.py --seed=597008899 `python3 scripts/subsample_vortex.py ${GRAPHS}/*`
```

row 4 -- slow:
```
time python3 routergnn_training.py --seed=597008899 --hidden-dim=64 --epochs=250 `python3 scripts/subsample_vortex.py ${GRAPHS}/*`
```
