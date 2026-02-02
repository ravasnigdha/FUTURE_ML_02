# FUTURE_ML_02

## Support Ticket Classification and Prioritization using Machine Learning and NLP

### 📌 Project Overview
This project classifies customer support tickets into categories and assigns priority levels using NLP and Machine Learning techniques.

### 🎯 Objectives
- Automatic ticket classification
- Priority prediction (High / Medium / Low)
- Faster customer support handling

### 🧠 Technologies Used
- Python
- pandas
- scikit-learn
- NLTK / spaCy (optional)
- TF-IDF
- Naive Bayes (baseline)

### 📂 Project Structure
```
FUTURE_ML_02/
├─ data/
│  ├─ raw/                  # original datasets (CSV, JSON)
│  ├─ processed/            # cleaned and feature-engineered data
│  └─ README.md
├─ notebooks/
│  ├─ 01-exploration.ipynb
│  ├─ 02-preprocessing.ipynb
│  └─ 03-modeling.ipynb
├─ src/
│  ├─ data/
│  │  ├─ load_data.py
│  │  └─ preprocess.py
│  ├─ features/
│  │  └─ tfidf_vectorizer.py
│  ├─ models/
│  │  ├─ train.py
│  │  ├─ evaluate.py
│  │  └─ predict.py
│  └─ utils/
│     └─ helpers.py
├─ models/                  # saved model artifacts (.pkl)
├─ tests/                   # unit/integration tests
├─ requirements.txt
├─ README.md
└─ LICENSE
```

### Quick setup
1. Create virtual environment:
    - python -m venv .venv
    - source .venv/bin/activate (macOS/Linux) or .venv\Scripts\activate (Windows)
2. Install dependencies:
    - pip install -r requirements.txt

### Data
- Place raw ticket data in `data/raw/`. Expected format: CSV with columns like `id`, `title`, `description`, `category`, `priority`.
- Use `src/data/preprocess.py` to clean and create `data/processed/`.

### Training
- Run: python src/models/train.py --data data/processed/train.csv --out models/
- Scripts produce model artifact and evaluation report.

### Inference
- Run: python src/models/predict.py --model models/model.pkl --input examples/sample_ticket.json

### Evaluation
- Baseline metrics: accuracy, precision, recall, F1 per class.
- Use `src/models/evaluate.py` to generate confusion matrix and classification report.

### Best practices / Next steps
- Try transformer-based embeddings (e.g., BERT) for improved accuracy.
- Add cross-validation, hyperparameter tuning, and class imbalance handling.
- Containerize with Docker for reproducible environments.

### Contributing
- Fork the repo, create a feature branch, add tests, open a PR with a clear description.

### License
- Add a license file (e.g., MIT) at project root.

(Adjust filenames and CLI flags to match your implementation.)