# Fake News Detection

An AI/ML portfolio project for Ruknuddin07, BE CSE (AI & ML), class of 2027.

Train a TF-IDF and logistic regression pipeline. Evaluation fits the vectorizer on a seeded stratified training split, then reports the held-out confusion matrix, balanced accuracy, and macro F1.

## Setup

Use Python 3.13. From this project directory, create a virtual environment and install the dependencies.

```bash
python -m venv .venv
```

Activate it with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS or Linux.

```bash
python -m pip install -r requirements.txt
python app.py --text "Secret miracle cure suppressed by unnamed insiders"
python app.py --evaluate
python -m unittest discover -v
```

## Data

`data/news.csv` contains 24 original fictional headlines and demo labels. Pass `--data path/to/news.csv` to use your own labeled CSV with `text` and `label` columns. For a real evaluation, split by source and time and remove near-duplicates across splits.

## Limitations

The bundled headlines are synthetic and deliberately stylized. Metrics only describe this small fixture. The model detects writing patterns and cannot verify facts or sources. Use the labels 'reliable' and 'unreliable' for demo inputs only.

## Attribution

Project code and fictional fixtures were created with AI assistance for this portfolio. No third-party dataset or pretrained model is bundled. Libraries used include [scikit-learn](https://scikit-learn.org/). Each library retains its own license.
