# orm-argument-mining
Argument Mining for Organizational Research

## Notebook workflow

Run the workflow from the repository root:

1. `python scripts/00_download_support_data.py` downloads optional support data and writes support schemas to `data/support`.
2. `notebooks/01_data_collection_preprocessing.ipynb`
3. `notebooks/02a_stance_candidate_sampling.ipynb` fine-tunes XLM-RoBERTa on X-Stance and samples 10 tweets per predicted stance.
4. `notebooks/02b_aspect_candidate_sampling.ipynb` fine-tunes XLM-RoBERTa on the AAC nuclear-energy CoNLL data and samples 10 tweets per predicted aspect.
5. `notebooks/03_manual_annotation.ipynb`
6. `notebooks/04_stance_and_aspect_modeling.ipynb`
7. `notebooks/05_final_prediction_analysis.ipynb`

The notebooks use the 1,300-tweet sample in `data/akw-sample-1300.csv` and write intermediate CSV outputs back to `data`.
