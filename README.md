# Passau MedCo · Employee Attrition and XAI

This project predicts whether an employee will leave and explains the predictions with LIME. It uses the [fictional IBM HR Analytics dataset](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset) for the fictional company Passau MedCo.

## Final model: random forest

Two notebooks contain the final model:

- [02_short_final_random_forest.ipynb](02_short_final_random_forest.ipynb) trains it with fixed settings and a fixed decision threshold and shows the test result with a confusion matrix. It runs in seconds.
- [02_final_random_forest.ipynb](02_final_random_forest.ipynb) shows how the model was built: the randomized search, the checks behind the settings and the left-out columns, a table of decision thresholds and the conclusion. It takes about a quarter of an hour to run.

On the test set, the model catches 31 of 47 leavers and raises 44 false alarms (PR-AUC 0.46, chance 0.16).

[LIME explanations of individual predictions](03_xai_lime.ipynb) load the fitted pipeline and threshold saved by the short Random Forest notebook.

### Why a random forest?

The exercise is about applying and explaining XAI methods, not about the best possible prediction. We therefore chose the model whose logic we can explain most clearly: a thousand decision trees, each trained on a random part of the data, vote on each employee. LIME treats the model as a black box, so it works the same for any model.

The other two models rank employees better (cross-validated PR-AUC: logistic regression 0.72, XGBoost 0.64, random forest 0.58). The logistic regression can be read directly from its coefficients, so LIME would add little. XGBoost builds its trees one after another, each correcting the errors of the ones before, and has more hyperparameters to justify.

## Background notebooks

- [Exploratory analysis](01_eda.ipynb) describes the workforce and examines attrition by factors such as overtime and tenure, with an extended breakdown in [01_eda_detailed.ipynb](01_eda_detailed.ipynb).
- [XGBoost](unused_models/02_modeling_xgboost.ipynb) and [logistic regression](unused_models/02_modeling_logistic_regression.ipynb) were trained with the same stratified 80/20 split for comparison.

## Run locally

With [uv](https://docs.astral.sh/uv/) installed, run `uv sync --locked` in the project root. Run `02_short_final_random_forest.ipynb` before `03_xai_lime.ipynb`; Stage 2 creates `artifacts/random_forest.joblib`, which is ignored by Git, so each machine must run Stage 2 locally. Open the notebooks in VS Code and select the Python interpreter from `.venv` as the kernel. The dataset is included under [`data/`](data/).

On macOS, XGBoost also needs the OpenMP runtime: `brew install libomp`.