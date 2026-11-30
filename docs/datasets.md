# Dataset preparation

Place arrays in `data/<DATASET>/<DATASET>.npz`, where DATASET is one of PEMS03, PEMS04, PEMS07, PEMS08, METR-LA, PEMS-BAY. The archive must contain `data` with shape `[time, sensors, channels]`. Channel 0 is the prediction target. Preserve the original sensor order and missing values. Use the flow datasets from their original providers and the speed datasets distributed for DCRNN. Raw data is not included here.

`adj.npy`, when present, is an `[N,N]` adjacency matrix in the same node order. The archived PeMS03 main run did not load `adj.npy`. All other main runs used it. Preserve this distinction when reproducing these configurations. The loader does not construct adjacency from CSV files.

Copy the supplied `data_splits/PEMS03/index.npz`, `data_splits/PEMS04/index.npz` and `data_splits/PEMS08/index.npz` into their respective data directories. These files contain window indices only, not observations. They are the split files used by the archived main runs.

PeMS07 uses chronological 60/20/20 raw-timestep splits. METR-LA and PeMS-BAY use 70/10/20. For these three datasets do not add an unrelated `index.npz`: the loader prioritizes it over the ratio protocol. Each split constructs 12-input, 12-target windows internally.

All datasets use 5-minute steps. The original implementation derives time-of-day and day-of-week indices from row positions, with row 0 as the reference origin. Preserve that origin. Speed NPZ conversion must preserve the source values and node order. This loader does not convert mph to km/h.

Example:

```text
data/PEMS08/PEMS08.npz
data/PEMS08/adj.npy
data/PEMS08/index.npz
```

The source-file inventory is included in `data_inventory.json` to help identify the data variant. File sizes alone are not proof of identical content.
