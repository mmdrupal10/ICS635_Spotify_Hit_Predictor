# Spotify Hit Predictor (ICS 635 Final Project)

Predicts whether a song becomes a "hit" (popularity in the top 10% of the training split) from audio features, genre/year context, and lyrics, using the Kaggle *550k Spotify Songs: Audio, Lyrics & Genres* dataset (`serkantysz/550k-spotify-songs-audio-lyrics-and-genres`).

**Main result:** the best model (audio + genre + year + lyrics, XGBoost) reaches a test PR-AUC of 0.254, compared with 0.107 for the prevalence baseline. It ranks hits better than chance but is often wrong, since Spotify popularity also depends on marketing, playlists and artist fame, which the model does not see.

## Folder layout

```
notebooks/   Colab notebooks, run in order 01 -> 06
demo/        Final demo notebook (Gradio app)
data/        Data and outputs, incl. data/tables/ CSVs (not committed; see data/README.md)
report/      Final report (.docx) and figures (fig*.png, SHAP images)
proposal/    Revised project proposal (.docx)
```

## Notebooks

| # | Notebook | What it does |
|---|----------|--------------|
| 01 | `01_clean_and_split.ipynb` | Downloads `songs.csv`, cleans it, defines the hit label, makes the 70/15/15 artist-grouped split |
| 02 | `02_baselines_audio.ipynb` | Prevalence, genre+year LR, audio XGBoost, audio+context XGBoost |
| 03 | `03_lyrics_and_comparison.ipynb` | TF-IDF and MiniLM lyric models, combined model, paired bootstrap (needs a T4 GPU) |
| 04 | `04_results_and_figures.ipynb` | Final tables, PR-AUC chart, PR curves, genre/decade breakdown |
| 05 | `05_report_checks.ipynb` | Sensitivity (top 5%/20%), threshold/calibration, train vs val, error analysis, ablations |
| 06 | `06_demo_app.ipynb` | Trains the demo model and launches a Gradio app. **This is the final demo notebook.** |

## How to run

1. Open the notebooks in Google Colab.
2. Each notebook mounts Google Drive and uses two paths at the top:
   ```python
   BASE = '/content/drive/MyDrive/Fall2026/ICS635/Final-project/spotify'
   OUT  = f'{BASE}/data'
   ```
   Change `BASE` if your Drive folder is somewhere else. Notebooks 04 and 05 save CSV tables to `data/tables/` and figures to `report/`.
3. Notebook 01 reads `songs.csv` from the Drive `data` folder, or downloads it with `kagglehub` if it isn't there, so no data has to be in the repo.
4. Run 01 -> 06 in order. Only notebook 03 needs a GPU (T4). Once the saved files are in `data` (`songs_clean.parquet`, `config.json`, `demo_model.joblib`, `minilm_all.npy`, `preds/`), the demo runs on a normal CPU runtime.
5. In the demo, search or pick a test song (or press Random test song), then press **Predict**. Use **Start over** to clear everything.

## Package versions

Google Colab, December 2026: Python 3.13.18, pandas 2.2.3, numpy 2.4.6, scikit-learn 1.6.1, xgboost 3.4.1, shap 0.54.1, sentence-transformers 5.7.0, gradio 6.33.0, matplotlib 3.10.0, pyarrow 23.0.1. All random seeds are 42.

## License and data

The dataset is licensed CC BY-NC-SA 4.0 (accessed December 2026). This project is for non-commercial coursework, and the models and demo may not be used commercially. Changes made to the data are described in the report.
