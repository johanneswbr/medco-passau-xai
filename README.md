# Passau MedCo · Employee Attrition and XAI

This project uses the [fictional IBM HR Analytics Employee Attrition & Performance dataset](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset) to explore attrition, compare classifiers and explain the final random forest with LIME. The dataset contains 1,470 employees, of whom 237 left (16.1%). Observed attrition was 30.5% among employees working overtime and 10.4% among those without overtime.

## Run locally

Install [uv](https://docs.astral.sh/uv/) and run the following from the project root. The project selects Python 3.14. The default development group includes the notebook and model dependencies.

```bash
uv sync --locked
```

Open the notebooks in VS Code or Jupyter and select the project's `.venv` as the Python kernel. Run [the short random forest notebook](02_short_final_random_forest.ipynb) before XAI or the dashboard. It creates `artifacts/random_forest.joblib` locally. The artifact is ignored by Git.

Start [the V3 dashboard](app_management_V3.py), then open [localhost:8051](http://127.0.0.1:8051/). Set the `PORT` environment variable to use another port.

```bash
uv run app_management_V3.py
```

For the optional XGBoost comparison on macOS, install the OpenMP runtime (`brew install libomp`).

## Notebooks and dashboard

| File | Purpose |
| --- | --- |
| [01_eda.ipynb](01_eda.ipynb) | Data checks, workforce profile and attrition patterns by group. |
| [01_eda_detailed.ipynb](01_eda_detailed.ipynb) | Expanded EDA, including feature overlap, combined patterns and career segmentation. |
| [02_final_random_forest.ipynb](02_final_random_forest.ipynb) | Randomized search, sensitivity checks, decision threshold and evaluation. This is the longest notebook to run. |
| [02_short_final_random_forest.ipynb](02_short_final_random_forest.ipynb) | Fits and evaluates the final settings, then saves the pipeline and cutoff for XAI and the dashboard. |
| [03_xai_lime.ipynb](03_xai_lime.ipynb) | Explains three test cases, compares global importance measures and checks subgroup performance. Loads the saved model. |
| [Logistic regression](unused_models/02_modeling_logistic_regression.ipynb) and [XGBoost](unused_models/02_modeling_xgboost.ipynb) | Comparison models on the same stratified split. These notebooks can run from the project root or their own directory. |
| [app_management_V3.py](app_management_V3.py) | Dash app with Workforce, Model performance and Employee review tabs. Uses the saved model and offers feature-based suggestions for voluntary check-ins. |

## Model choice and results

The final random forest uses 1,000 trees, 26 raw predictors and a 0.41 alert threshold, rounded from the cutoff that maximized F1 on out-of-fold training predictions. The model was chosen for the explainability exercise. It learns nonlinear patterns and gives LIME a substantive model to explain. In training cross-validation, logistic regression had the highest average precision (0.720), followed by XGBoost (0.638) and the final random forest (0.576). These cross-validation scores come from the model development runs.

On the test split of 294 employees, the random forest found 31 of 47 leavers and generated 44 false alerts at the 0.41 threshold. Recall was 66.0%, precision 41.3%, average precision 0.460 (baseline 0.160) and ROC-AUC 0.801. The test split was also consulted in a sensitivity comparison for the number of features per split, which limits its use as an independent estimate of generalization performance.

Overtime ranked first in test-set permutation importance and in aggregated LIME. Employee review uses the same forest scores and cutoff, shows up to five local factors per direction and lists all 26 feature values. The notebook generates explanations in sequence while the dashboard resets the random seed per employee, so individual LIME weights can differ. The dashboard identifies whether a profile was part of training or testing. Its feature-based recommendations are prompts for voluntary conversations, such as a workload review when LIME assigns overtime a positive weight. Validate proposed changes with employee feedback.
