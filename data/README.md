# data/

Not committed to git (too large). On Google Drive this folder is `OUT = f'{BASE}/data'`.

Raw Kaggle data (put here by hand):

- `songs.csv` and the artists file from the Kaggle dataset. Notebooks 01 and 06 read `songs.csv` from here if it exists, otherwise they download it with `kagglehub`.

Created by the notebooks:

- `songs_clean.parquet`, `config.json` (notebook 01)
- `preds/*.parquet`, `results_02_hit.csv` (02)
- `results_03_hit.csv`, `bootstrap_hit.csv`, `minilm_*.npy` (03)
- `tables/` report tables (`table_*.csv`, `examples_*.csv`) (04, 05). Figures (`fig*.png`) go to the top-level `report/` folder instead.
- `demo_model.joblib`, `artist_names.parquet` (06)
