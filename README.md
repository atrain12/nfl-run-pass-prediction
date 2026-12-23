# NFL Run/Pass Predictor

[![Live Demo](https://img.shields.io/badge/Streamlit-Live%20Demo-FF4B4B?logo=streamlit&logoColor=white)](https://nfl-run-pass-predictor.streamlit.app)

**Live Demo:** https://nfl-run-pass-predictor.streamlit.app

An end-to-end machine learning project for predicting whether an NFL offense will call a **run or a pass** from the game situation and historical team tendencies.

The final model combines Random Forest and XGBoost and is evaluated on a chronologically independent 2026 NFL test dataset. A Streamlit application provides interactive predictions, historical game replay, model performance analysis, and SHAP-based explanations.

## Key Results

| Metric | Independent test result |
|---|---:|
| Accuracy | **72.81%** |
| ROC-AUC | **0.8083** |
| Log Loss | **0.5136** |
| Brier Score | **0.1737** |
| Expected Calibration Error (ECE) | 0.0147 |
| Majority-class baseline accuracy | 59.91% |
| Improvement over baseline | **12.90 percentage points** |
| Test plays | 27,263 |
| Test games | 223 |

The reported metrics refer to the frozen Random Forest + XGBoost ensemble, not training-set performance.

## Motivation

NFL play-calling depends on the game situation, field position, team tendencies, and previous plays. This project investigates how much of that decision can be predicted using information available before the snap.

Combining my background in physics and machine learning with my experience as an American football quarterback, I wanted to build a project that connects statistical modeling, explainability, and a practical football application.

## Dashboard

### 1. Play Predictor

Configure a hypothetical game situation and obtain estimated run and pass probabilities.

- Select offensive and defensive teams, down, distance, field position, time, score differential, and timeouts.
- Change the field position by clicking or dragging the football.
- Include in-game statistics and historical team tendencies.
- Inspect individual model predictions and local SHAP feature contributions.

![Interactive Play Predictor](figures/play_predictor.png)

*AI-assisted composite illustration assembled from views of the application; layout and proportions may differ from the live interface.*

### 2. Historical Game Replay

Replay eligible run and pass plays from the frozen 2026 test dataset, one play at a time.

- Select a week, matchup, and play.
- View the pre-play scoreboard, possession, game clock, and field position.
- Inspect the model prediction before revealing the actual play.
- Compare predicted and actual play types and track cumulative prediction accuracy.

![Historical Game Replay](figures/historical_replay.png)

*AI-assisted composite illustration assembled from views of the application; layout and proportions may differ from the live interface.*

### 3. Model Performance

Explore the independent test results, including model comparisons, classification performance, situational accuracy, and probability calibration.

![Model Performance](figures/model_performance.png)

## Dataset

NFL play-by-play data was retrieved with nflreadpy from the nflverse data project. The training and validation data cover the 2023–2025 seasons; the test set uses eligible completed 2026 games before December 21, 2026.

| Split | Period | Plays |
|---|---|---:|
| Training | 2023–2024 and 2025 through week 13 | 93,827 |
| Validation | 2025 after week 13 | 11,051 |
| Independent test | 2026 before the fixed cutoff | 27,263 |
| Total | | **132,141** |

The test features contain no missing values. The test target distribution is 16,334 passes (59.91%) and 10,929 runs (40.09%).

The data split is chronological rather than random. Historical team features for each game use information from earlier games only. The test dataset is frozen at the specified cutoff to make the reported evaluation reproducible.

See [data/README.md](data/README.md) for the dataset descriptions, licensing information, and attribution.

## Target Definition

The problem is binary classification:

- **Run:** designed rushing plays, including designed quarterback runs.
- **Pass:** passing plays, sacks, and quarterback scrambles.

Quarterback scrambles are classified as passes because they typically originate from called passing plays. Kneel-downs, spikes, non-run/non-pass play types, and plays without a valid down are excluded.

The resulting probabilities are **conditional on the next play being a run or a pass**. The model does not predict punts, field goals, penalties, or other excluded events.

## Feature Engineering

The final input consists of 23 raw features: 20 numerical features and three categorical features. One-hot encoding produces 86 features before model-specific feature selection.

### Game Situation (10)

| Feature | Description |
|---|---|
| `down` | Current down |
| `ydstogo` | Yards required for a first down |
| `yardline_100` | Yards to the opponent's end zone |
| `qtr` | Quarter |
| `game_seconds_remaining` | Remaining game time |
| `half_seconds_remaining` | Remaining half time |
| `score_differential` | Offensive team's score minus defensive team's score |
| `posteam_timeouts_remaining` | Offensive timeouts remaining |
| `defteam_timeouts_remaining` | Defensive timeouts remaining |
| `goal_to_go` | Goal-to-go situation |

### In-Game Features (6)

- Previous offensive play type
- Number of previous offensive plays in the game
- In-game pass rate
- Number of previous plays in the current drive
- Current drive pass rate
- Yards gained on the previous play in the drive

These features are calculated from plays preceding the current play. Shifts and cumulative statistics exclude the target play.

### Historical Team Tendencies (4)

- Offensive pass rate over the previous five games
- Defensive pass rate faced over the previous five games
- Offensive situational pass rate
- Defensive situational pass rate faced

The situational rates depend on down and distance and use earlier games only. They are smoothed toward the corresponding recent overall pass rate, with smoothing parameter alpha = 20, to reduce instability in situations with limited historical observations.

### Categorical Features (3)

- Offensive team
- Defensive team
- Home or away status of the offense

## Machine Learning Models

Three model families were trained and compared:

- **Random Forest:** a bagged ensemble of decision trees for nonlinear tabular relationships.
- **XGBoost:** gradient-boosted decision trees, tuned using validation log loss.
- **Neural Network:** a PyTorch feedforward classifier with ReLU activations, dropout, and validation-based early stopping.

The experiments included hyperparameter tuning, feature-set comparisons, probability calibration analysis, and ensemble comparisons. Model development and selection used the training and validation sets; the 2026 test set was reserved for evaluation of the frozen models.

## Final Model Architecture

The final dashboard predictor is an equal-weight average of the Random Forest and XGBoost pass probabilities.

```text
Game situation + historical statistics
                 |
          Preprocessing
           /          \
   Random Forest    XGBoost
           \          /
       Average probabilities
                 |
      Pass / Run prediction
```

The ensemble pass probability is:

P(pass) = 0.5 × P_RF(pass) + 0.5 × P_XGB(pass)

P(run) = 1 − P(pass)

A classification threshold of 0.5 converts the probability into a predicted class. Each component uses its saved preprocessing pipeline and feature selection, where applicable.

The RF + XGBoost ensemble was selected for its validation performance and achieves the lowest test log loss and Brier score among the evaluated configurations. Including the neural network did not improve these test metrics.

## Independent Model Evaluation

| Model | Accuracy | Log Loss | ROC-AUC | Brier Score | ECE |
|---|---:|---:|---:|---:|---:|
| **RF + XGBoost** | **0.7281** | **0.5136** | 0.8083 | **0.1737** | 0.0147 |
| RF + XGB + NN | 0.7267 | 0.5140 | **0.8085** | 0.1738 | 0.0144 |
| XGBoost | 0.7254 | 0.5147 | 0.8071 | 0.1742 | 0.0090 |
| Random Forest | 0.7229 | 0.5175 | 0.8048 | 0.1752 | 0.0152 |
| Neural Network | 0.7174 | 0.5286 | 0.7946 | 0.1794 | **0.0048** |

Bold values indicate the best result per metric among the models shown. Lower log loss, Brier score, and ECE are better; higher accuracy and ROC-AUC are better.

The majority-class baseline is a classifier that always predicts pass. The final ensemble improves on that baseline by approximately 12.90 percentage points.

### Classification Performance

The final ensemble achieves approximately 0.66 precision and recall for runs and 0.77 precision and recall for passes.

| | Predicted Run | Predicted Pass |
|---|---:|---:|
| Actual Run | 7,264 | 3,665 |
| Actual Pass | 3,747 | 12,587 |

### Probability Calibration

The calibration curve compares predicted pass probabilities with observed pass frequencies. The final ensemble follows the diagonal reasonably closely, with a test ECE of approximately 1.47 percentage points.

![Probability Calibration](figures/calibration.png)

A low ECE is evidence of good aggregate calibration, not a guarantee of reliability for every individual prediction or subgroup.

## Situational Performance

| Down | Accuracy | Test plays |
|---|---:|---:|
| 1st | 64.82% | 11,876 |
| 2nd | 73.00% | 9,063 |
| 3rd | 87.56% | 5,683 |
| 4th | 87.52% | 641 |

Third-and-long situations are particularly predictable, whereas first-down play-calling is more balanced and harder to classify.

![Situational Prediction Accuracy](figures/situational_accuracy.png)

Distance categories are short (0–3 yards), medium (>3–6), long (>6–10), very long (>10–16), and an extreme-distance category (>16 yards, labeled "Parkplatz" in the figure).

Results in small subgroups, especially some fourth-down distance categories, should be interpreted cautiously.

## Explainable AI

SHAP values are used to analyze how individual features influence the **XGBoost component** of the ensemble. The application displays local feature contributions for the selected game situation.

![SHAP Feature Contributions](figures/shap_explanation.png)

Positive SHAP values favor a pass prediction; negative values favor a run prediction. The values in this plot are expressed on the model's log-odds scale, not directly as probability changes.

Global SHAP analysis highlights offensive situational pass rate, down, yards to go, score differential, and field position as influential features. These contributions describe model behavior and associations, not causal effects. The displayed SHAP explanation is not an explanation of the complete RF + XGBoost ensemble.

## Data Leakage Prevention

The project uses the following safeguards:

- Chronological training, validation, and test splits.
- Preprocessing fitted on training data.
- Previous-play and cumulative features that exclude the current play.
- Historical team tendencies calculated from previous games only.
- Validation-based model selection and frozen-model test evaluation.
- Automated checks for feature engineering and model behavior.

The data leakage audit verified dataset integrity, chronological ordering, previous-play features, in-game statistics, and historical and situational team features, including reconstruction checks on 100 test samples.

The feature engineering refactor was verified against the earlier implementation over all 132,141 rows. Feature definitions, values, order, and target labels matched.

These checks reduce the risk of leakage; they do not prove the absence of every possible source of bias or leakage.

## Model Serialization

The trained models and preprocessing artifacts are included in the repository so the dashboard can run without retraining.

The Random Forest artifact was compressed with joblib:

| Metric | Result |
|---|---:|
| Original size | 214.39 MiB |
| Compressed size | 42.84 MiB |
| Size reduction | 80.02% |
| Maximum absolute probability difference in verification | 4.44 × 10⁻¹⁶ |

The compression verification passed.

Only load serialized model files from trusted sources, as joblib and similar serialization formats may execute code during loading.

## Project Structure

```text
nfl-run-pass-predictor/
├── app.py                         # Streamlit entry point
├── config.py                      # Paths and shared configuration
├── feature_engineering.py         # Shared feature calculations
├── preprocessing.py               # Training data preparation
├── test_preprocessing.py          # Independent test data preparation
├── data_exploration.py            # Exploratory analysis
├── model_training.py              # Random Forest experiments
├── xgboost_training.py            # XGBoost experiments
├── neural_network_training.py     # PyTorch experiments
├── test_evaluation.py             # Test evaluation and replay data
├── prediction.py                  # Ensemble inference
├── explainability.py              # SHAP explanations
├── interactive_field.py           # Interactive field component
├── visualization.py               # Football field visualization
├── replay.py                      # Historical replay dashboard
├── performance.py                 # Performance dashboard
├── compress_models.py             # Model compression verification
├── data/                          # Frozen datasets and attribution
├── models/                        # Trained model artifacts
├── figures/                       # Documentation images
├── tests/                         # Automated tests
├── requirements.txt               # Runtime dependencies
├── requirements-dev.txt           # Development dependencies
├── pytest.ini
└── README.md
```

## Installation

The application was tested with Python 3.12.16 on macOS.

1. Clone or download this repository. If cloning, copy the HTTPS URL from the GitHub **Code** menu and substitute it for `https://github.com/atrain12/nfl-run-pass-prediction.git`.

   ```bash
   git clone https://github.com/atrain12/nfl-run-pass-prediction.git
   cd nfl-run-pass-prediction
   ```

2. Create and activate a virtual environment.

   macOS / Linux:

   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate
   ```

   Windows PowerShell (adapt to your Python installation):

   ```powershell
   py -3.12 -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

3. Install runtime dependencies.

   ```bash
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

The frozen datasets and saved model artifacts are included, so no additional data download or model training is needed to start the application.

For training, preprocessing experiments, and development, install the additional dependencies:

```bash
python -m pip install -r requirements-dev.txt
```

## Running the Dashboard

From the repository root, with the virtual environment activated:

```bash
python -m streamlit run app.py
```

Streamlit normally opens the application in the browser at http://localhost:8501.

Select one of the three pages using the sidebar:

1. Play Predictor
2. Historical Game Replay
3. Model Performance

## Automated Testing

Install pytest if you have only installed the runtime dependencies:

```bash
python -m pip install pytest==9.2.0
```

Run the test suite:

```bash
python -m pytest -v
```

Verified result in a fresh virtual environment created from a GitHub clone:

```text
11 passed
```

Tests cover feature counts, scramble classification, in-game and historical features, future-leakage safeguards, model files, replay data, scoreboard integrity, predictions, batch predictions, and model performance.

All three application pages were also manually tested from the cloned repository. This verifies the runtime installation and application behavior on the tested macOS environment; full retraining from scratch and deployment on other platforms have not yet been independently verified.

## Technology Stack

- Python
- pandas, NumPy, PyArrow
- scikit-learn
- XGBoost
- PyTorch (model experiments)
- SHAP
- Streamlit
- Matplotlib, seaborn
- joblib
- nflreadpy
- pytest
- Git and GitHub

## Limitations

- The model predicts only eligible run/pass plays, not every possible play category.
- No tracking data, formation details, personnel groupings, motion, injuries, or live defensive alignment are included.
- Historical tendencies may change with coaching, roster, or scheme changes.
- In the interactive predictor, some game statistics must be entered manually; inaccurate inputs can affect predictions.
- Performance is measured on a frozen 2026 test sample, not the entire season or future seasons.
- Small situational samples can produce unstable accuracy estimates.
- Good calibration and accuracy do not eliminate the inherent uncertainty of play-calling.
- SHAP explanations apply to the XGBoost component and do not establish causal relationships.

## Data Sources and Attribution

- [nflverse-data](https://github.com/nflverse/nflverse-data) — upstream play-by-play data and related datasets.
- [nflreadpy](https://github.com/nflverse/nflreadpy) — Python data access package.
- [nflverse data documentation](https://nflreadr.nflverse.com/reference/) — data definitions and source information.
- [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) — upstream nflverse-data license, subject to the applicable rights and dataset-specific terms.

The project includes modified datasets created through column selection, cleaning, target definition, feature engineering, and aggregation. See [data/README.md](data/README.md) for further details.

NFL team names, logos, and trademarks belong to their respective owners. Third-party logos and other assets are not licensed by this project. This is an independent educational and research project and is not affiliated with or endorsed by the NFL or its teams.

## License

The project's original source code is licensed under the
MIT License. See [LICENSE](LICENSE) for details.

Datasets obtained from nflverse are subject to their
respective upstream licenses. For data sources, licensing
and modifications, see [data/README.md](data/README.md).

Team names and abbreviations are used for identification
purposes only. Team badges are custom text-based graphics.

This is an independent educational and research project.
It is not affiliated with, sponsored by, or endorsed by
the NFL or any of its teams.

## Author

**Alexander Reischl**

MSc student in Technical Physics at TU Wien, with a background in physics, machine learning, and competitive American football.

This project was developed as an independent machine learning and sports analytics portfolio project.
