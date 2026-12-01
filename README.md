# Passau MedCo · Employee Attrition and XAI

This project predicts whether an employee will leave and explains the predictions with LIME. It uses the [fictional IBM HR Analytics dataset](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset) for the fictional company Passau MedCo.

## Notebooks

1. [Exploratory analysis](01_eda.ipynb) describes the workforce and examines attrition by factors such as overtime and tenure.
2. One notebook per model, all with the same stratified 80/20 train-test split:
   - [Random forest](02_modeling_random_forest.ipynb) tunes and evaluates the **final model**.
   - [XGBoost](02_modeling_xgboost.ipynb) runs the same steps with gradient boosting. It ranks employees better but is harder to explain.
   - [Logistic regression](02_modeling_logistic_regression.ipynb) runs the same steps with a logistic regression and two hand-built features. It ranks employees best, and its coefficients can be read directly.
3. [LIME explanations and global diagnostics](03_xai_lime.ipynb) load the fitted Random Forest and threshold saved by Stage 2.

### Why a random forest?

The exercise is about applying and explaining XAI methods, not about the best possible prediction. We therefore chose the model whose logic we can explain most clearly: several hundred decision trees, each trained on a random part of the data, vote on each employee. LIME treats the model as a black box, so it works the same for any model.

The other two models rank employees better (cross-validated PR-AUC: logistic regression 0.72, XGBoost 0.64, random forest 0.55). The logistic regression can be read directly from its coefficients, so LIME would add little. XGBoost builds its trees one after another, each correcting the errors of the ones before, and has more hyperparameters to justify.

## Run locally

With [uv](https://docs.astral.sh/uv/) installed, run `uv sync --locked` in the project root, then run `02_modeling_random_forest.ipynb` before `03_xai_lime.ipynb`. Open the notebooks in VS Code and select the Python interpreter from `.venv` as the kernel. The dataset is included under [`data/`](data/).

On macOS, XGBoost also needs the OpenMP runtime: `brew install libomp`.
