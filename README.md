# Student Exam Performance Predictor

An end-to-end machine learning project: it trains several regression models to predict a student's math score, saves the best one, and serves predictions through a small Flask web form.

Built following Krish Naik's end-to-end ML project tutorial (github.com/krishnaik06/mlproject).

## The problem

How are a student's test scores related to their background and preparation? Concretely, this project predicts **`math_score`** (0–100) from five facts about a student and their reading and writing scores. Because the target is a number, this is a regression problem, and models are compared by **R²** (1.0 is a perfect fit; 0 is no better than always guessing the average).

## The dataset

[Students Performance in Exams](https://www.kaggle.com/datasets/spscientist/students-performance-in-exams) from Kaggle, included at `notebook/data/stud.csv`.

1,000 rows and 8 columns, with no missing values and no duplicate rows.

| Column | Role | Values |
|---|---|---|
| `gender` | input | female, male |
| `race_ethnicity` | input | group A to group E |
| `parental_level_of_education` | input | some high school, high school, some college, associate's, bachelor's, master's degree |
| `lunch` | input | standard, free/reduced |
| `test_preparation_course` | input | none, completed |
| `reading_score` | input | 0–100 scale |
| `writing_score` | input | 0–100 scale |
| `math_score` | **target** | 0–100 scale |

Exploratory analysis is in the notebooks under `notebook/`.

## Pipeline steps

1. **Data ingestion** (`src/components/data_ingestion.py`): reads the CSV and splits it 80/20 into 800 training and 200 test rows (`random_state=42`).
2. **Data transformation** (`src/components/data_transformation.py`):
   - Numeric columns: median imputation, then standard scaling.
   - Categorical columns: most-frequent imputation, one-hot encoding, then scaling.
   - The preprocessor is fitted on the training data only, producing 19 features, and saved to `artifacts/preprocessor.pkl`.
3. **Model training** (`src/components/model_trainer.py`): tunes seven regressors with 3-fold grid search on the training data, scores each on the test data, and saves the one with the highest test R² to `artifacts/model.pkl`. Training fails if no model reaches 0.6.
4. **Prediction** (`src/pipeline/predict_pipeline.py` and `app.py`): loads the saved preprocessor and model, and predicts from the web form's input. The app rejects incomplete or out-of-range input and limits the displayed score to 0–100.

## Results

From a full training run on 1 December 2026 (Python 3.14.10, scikit-learn 1.9.1):

| Rank | Model | Test R² | Train R² | Selected hyperparameters |
|---:|---|---:|---:|---|
| 1 | **Linear Regression** | **0.8804** | 0.8743 | none tuned |
| 2 | Gradient Boosting | 0.8737 | 0.8951 | `learning_rate=0.05`, `n_estimators=128`, `subsample=0.8` |
| 3 | CatBoost | 0.8614 | 0.9071 | `depth=6`, `iterations=100`, `learning_rate=0.1` |
| 4 | Random Forest | 0.8536 | 0.9770 | `n_estimators=256` |
| 5 | AdaBoost | 0.8497 | 0.8547 | `learning_rate=0.5`, `n_estimators=256` |
| 6 | XGBoost | 0.8492 | 0.9287 | `learning_rate=0.05`, `n_estimators=64` |
| 7 | Decision Tree | 0.7358 | 0.9997 | `criterion='squared_error'` |

**Winner: Linear Regression**, with a test R² of 0.8804.

What to take from this:

- Linear Regression scores about the same on training and test data, so it shows no sign of overfitting. The Decision Tree fits the training data almost perfectly (0.9997) but drops to 0.7358 on test data, a clear case of overfitting.
- Some models are not seeded, so their scores change between runs. Across five runs, Linear Regression won every time; Gradient Boosting ranged from 0.874 to 0.878 and the Decision Tree from 0.729 to 0.767.
- The winner is chosen using the test set, so 0.8804 is likely a slightly optimistic estimate for new data. The lead over Gradient Boosting is also very small.
- The model needs a student's reading and writing scores, so it cannot predict a math score from background information alone.

## How to run

Tested on an Intel Mac with Python 3.14.10. Run all commands from the project root, because the code uses relative paths.

```bash
# macOS only: XGBoost needs the OpenMP runtime
brew install libomp

python3 --version              # check this is the Python you want (tested: 3.14)
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Train: ingestion, transformation and model selection
python -m src.components.data_ingestion

# Start the web app on port 5001
python app.py
```

Then open <http://127.0.0.1:5001/predictdata>, fill in the form and submit it.

- Training took about a minute on the test machine. It prints only the winning model's R².
- A `FitFailedWarning` about `friedman_mse` is expected: current scikit-learn no longer accepts that Decision Tree option, so the grid search skips it.
- Port 5001 is used because macOS AirPlay Receiver usually occupies Flask's default port, 5000.

## Changes from the original code

Fixes needed to run the project on macOS with current libraries, and to correct bugs:

| File | Change | Reason |
|---|---|---|
| `requirements.txt` | Added `dill` | It is imported by `src/utils.py` but was not listed |
| `src/components/data_ingestion.py` | Built the CSV path with `os.path.join` | The Windows-style backslash path does not work on macOS |
| `src/components/data_transformation.py` | Removed `axis=1` from two `drop(columns=...)` calls | pandas 3 raises an error when both are given |
| `src/components/data_transformation.py` | Renamed `proprocessor.pkl` to `preprocessor.pkl` | The prediction code loads `preprocessor.pkl` |
| `src/pipeline/predict_pipeline.py` | Added `import os` | `os` was used without being imported |
| `app.py`, `templates/home.html` | Validated form input and made score fields required | Blank, non-numeric or missing input caused a server error; out-of-range input was accepted |
| `app.py`, `templates/home.html` | Matched score field names to their labels | Reading and writing names were swapped in the HTML and swapped back in the app |
| `app.py` | Limited predictions to 0–100 | The linear model can predict impossible scores at the extremes |
| `app.py` | Set port 5001 for `python app.py` | Startup failed on macOS, where AirPlay uses port 5000 |
| `src/exception.py`, `src/components/model_trainer.py` | Fixed the "no best model" error | It raised a second, unrelated error that hid the real message |
| `.ebextensions/python.config` | Pointed to `app:application` | It referred to a file that no longer exists (not tested on AWS) |
| `.github/` | Removed the Azure deployment workflow | It deployed to the original author's Azure app |
| `.gitignore` | Ignored macOS metadata files and `catboost_info/` | Generated files that do not belong in the repository |
