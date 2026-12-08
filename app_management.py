"""Management view of the Passau MedCo attrition model. Run with uv run app_management.py."""

import re
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
from dash import Dash, Input, Output, dcc, html
from lime.lime_tabular import LimeTabularExplainer
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split

# Load the fitted forest and reconstruct the evaluation split.
ROOT = Path(__file__).resolve().parent
employees = pd.read_csv(ROOT / "data/employee-attrition.csv")
employees.columns = employees.columns.str.strip()
for column in employees.select_dtypes(include=["object", "string"]):
    employees[column] = employees[column].str.strip()

artifact_path = ROOT / "artifacts/random_forest.joblib"
if not artifact_path.is_file():
    raise FileNotFoundError(
        "Run 02_short_final_random_forest.ipynb to create the model artifact."
    )
artifact = joblib.load(artifact_path)
model = artifact["pipeline"]
cutoff = float(artifact["threshold"])
seed = artifact["random_state"]
employees = employees.set_index("EmployeeNumber")
if not employees.index.is_unique:
    raise ValueError("Employee numbers must be unique for individual explanations.")
X = employees[artifact["feature_columns"]]
target = employees["Attrition"].eq("Yes").astype(int)
train_ids, test_ids = train_test_split(
    X.index, test_size=0.2, stratify=target, random_state=seed
)
scores = pd.Series(
    model.predict_proba(X)[:, list(model.classes_).index(1)], index=X.index
)
test_y, test_scores = target.loc[test_ids], scores.loc[test_ids]
tn, fp, fn, tp = confusion_matrix(test_y, test_scores >= cutoff, labels=[0, 1]).ravel()
initial_id = int(test_scores.idxmax())

# Give LIME the same inputs and training reference as the XAI notebook.
categories = artifact["categorical"]
features = categories + artifact["numeric"]
encoder = model.named_steps["preprocess"].named_transformers_["categorical"]
levels = {i: list(values) for i, values in enumerate(encoder.categories_)}
encoded = X[features].copy()
for i, col in enumerate(categories):
    encoded[col] = pd.Categorical(X[col], categories=levels[i]).codes

reference = LimeTabularExplainer(
    encoded.loc[train_ids].to_numpy(dtype=float),
    feature_names=features,
    class_names=["Stayed", "Left"],
    categorical_features=list(levels),
    categorical_names=levels,
    mode="classification",
    random_state=seed,
)


def predict_profiles(samples):
    frame = pd.DataFrame(samples, columns=features)
    for i, column in enumerate(categories):
        frame[column] = np.asarray(levels[i])[frame[column].to_numpy(dtype=int)]
    return model.predict_proba(frame[X.columns])


@lru_cache(maxsize=256)
def explain(employee_id):
    # Each employee has a repeatable explanation, independent of selection order.
    result = deepcopy(reference).explain_instance(
        encoded.loc[employee_id].to_numpy(dtype=float),
        predict_profiles,
        labels=(1,),
        num_features=10,
        num_samples=5000,
    )
    return result.as_map()[1], float(result.score), float(result.local_pred[0])


LABELS = {
    "OverTime": "Overtime",
    "JobLevel": "Job level",
    "StockOptionLevel": "Stock option level",
    "MonthlyIncome": "Monthly income",
    "YearsWithCurrManager": "Years with current manager",
    "NumCompaniesWorked": "Companies worked for",
    "PercentSalaryHike": "Salary increase",
    "YearsSinceLastPromotion": "Years since last promotion",
    "EnvironmentSatisfaction": "Work environment satisfaction",
}


def feature_label(col):
    return LABELS.get(col, re.sub(r"(?<=[a-z])(?=[A-Z])", " ", col).capitalize())


def feature_value(column, value):
    if column in categories:
        return str(value).replace("Travel_", "").replace("_", " ")
    if column in {
        "EnvironmentSatisfaction",
        "JobSatisfaction",
        "RelationshipSatisfaction",
        "JobInvolvement",
        "WorkLifeBalance",
    }:
        return f"{value} of 4"
    if column == "PercentSalaryHike":
        return f"{value}%"
    return f"{value:,}"


# Workforce charts show observed attrition; model metrics use held-out cases.
TEAL, RUST = "#176653", "#a44730"


def grouped_chart(column, title):
    groups = (
        target.groupby(employees[column], observed=True)
        .agg(["mean", "sum", "count"])
        .reset_index()
    )
    fig = px.bar(
        groups,
        x=column,
        y="mean",
        text=groups["mean"].map("{:.1%}".format),
        custom_data=["sum", "count"],
        title=title,
        template="plotly_white",
    )
    fig.update_traces(
        marker_color=TEAL,
        textposition="outside",
        cliponaxis=False,
        hovertemplate="%{x}<br>%{customdata[0]} left out of %{customdata[1]}<extra></extra>",
    )
    fig.update_layout(
        height=310,
        margin={"l": 50, "r": 20, "t": 60, "b": 45},
        xaxis_title=None,
        yaxis_title=None,
        yaxis_tickformat=".0%",
        yaxis_range=[0, groups["mean"].max() * 1.23],
        font_family="Arial",
    )
    return dcc.Graph(figure=fig, config={"displayModeBar": False}, responsive=True)


# Keep the original exploratory views available below the management summary.
income_chart = px.box(
    employees,
    x="Attrition",
    y="MonthlyIncome",
    template="plotly_white",
    labels={"Attrition": "Attrition", "MonthlyIncome": "Monthly income"},
    title="Monthly income by attrition status",
    color_discrete_sequence=[TEAL],
)
encoded_names = model.named_steps["preprocess"].get_feature_names_out()
importances = model.named_steps["model"].feature_importances_
importance_by_column = pd.Series(0.0, index=X.columns)
for encoded_name, importance in zip(encoded_names, importances, strict=True):
    name = encoded_name.split("__", 1)[1]
    raw_feature = (
        name
        if name in X.columns
        else next(col for col in categories if name.startswith(col + "_"))
    )
    importance_by_column[raw_feature] += importance

top_features = importance_by_column.nlargest(10).sort_values()
importance_chart = px.bar(
    x=top_features.values,
    y=[feature_label(c) for c in top_features.index],
    orientation="h",
    labels={"x": "Share of forest split importance", "y": ""},
    template="plotly_white",
    color_discrete_sequence=[TEAL],
)
importance_chart.update_layout(
    xaxis_tickformat=".0%", margin={"l": 150, "r": 25, "t": 15, "b": 50}
)

employee_options = [
    {
        "label": f"#{employee_id}  ·  {row.JobRole}  ·  {scores.at[employee_id]:.1%}",
        "value": int(employee_id),
    }
    for employee_id, row in employees.sort_index().iterrows()
]


def metric(label, number, detail):
    return html.Div(
        [html.H3(label), html.Div(number, className="number"), html.P(detail)],
        className="panel",
    )


def percent(numerator, denominator):
    return f"{numerator / denominator:.0%}" if denominator else "—"


overview = html.Div(
    [
        html.H2("Workforce overview"),
        html.Div(
            [
                metric("Employees", f"{len(X):,}", "Employees in the HR dataset"),
                metric("Attrition cases", f"{target.sum():,}", "Employees who left"),
                metric(
                    "Attrition rate",
                    f"{target.mean():.1%}",
                    "Share of the workforce that left",
                ),
            ],
            className="grid",
        ),
        html.Div(
            [
                html.Div(grouped_chart(c, t), className="panel chart")
                for c, t in [
                    ("Department", "Attrition rate by department"),
                    ("OverTime", "Attrition rate by overtime"),
                ]
            ],
            className="grid",
        ),
        html.Details(
            [
                html.Summary("Explore monthly income and attrition"),
                dcc.Graph(figure=income_chart, config={"displayModeBar": False}),
            ],
            className="panel",
        ),
    ],
    className="tabbody",
)

performance = html.Div(
    [
        html.H2("How reliable are the alerts?"),
        html.P(
            f"Tested on {len(test_y)} employees the model had not seen during training. "
            f"An estimated score of {cutoff:.0%} or higher triggers an alert.",
            className="sub",
        ),
        html.Div(
            [
                metric(
                    "Attrition cases detected",
                    percent(tp, tp + fn),
                    f"The model flagged {tp} of the {tp + fn} employees who left.",
                ),
                metric(
                    "Alerts confirmed by actual attrition",
                    percent(tp, tp + fp),
                    f"Of {tp + fp} employees flagged, {tp} left and {fp} stayed.",
                ),
                metric(
                    "Missed attrition cases",
                    str(fn),
                    f"These employees left despite a score below {cutoff:.0%}.",
                ),
            ],
            className="grid",
        ),
        html.Div(
            [
                html.H3("What an alert tells you"),
                html.P(
                    f"Among employees flagged by the model, {percent(tp, tp + fp)} left, compared with {test_y.mean():.0%} across the test group. "
                    "An alert can help prioritize a voluntary conversation. Individual plans remain uncertain."
                ),
            ],
            className="panel",
        ),
        html.Details(
            [
                html.Summary("More evaluation details"),
                html.P(
                    f"Correctly predicted stays: {tn}. Accuracy: {(tp + tn) / len(test_y):.1%}."
                ),
                html.P(
                    f"Average precision: {average_precision_score(test_y, test_scores):.3f} "
                    f"(baseline {test_y.mean():.3f}). ROC-AUC: {roc_auc_score(test_y, test_scores):.3f}. "
                    "Both measures evaluate how well the scores rank leavers across cutoffs."
                ),
            ],
            className="panel",
        ),
        html.Details(
            [
                html.Summary("Which features do the trees use?"),
                html.P(
                    "Larger bars mean a feature contributed more to the forest’s training splits."
                ),
                dcc.Graph(figure=importance_chart, config={"displayModeBar": False}),
            ],
            className="panel",
        ),
    ],
    className="tabbody",
)

employee_view = html.Div(
    [
        html.H2("Employee risk review"),
        html.Label("Find an employee by ID or job role", htmlFor="employee"),
        dcc.Dropdown(
            id="employee",
            options=employee_options,
            value=initial_id,
            clearable=False,
            placeholder="Search employees",
            optionHeight=48,
        ),
        html.Div(id="score-summary", **{"aria-live": "polite"}),
        dcc.Loading(
            html.Div(id="employee-drivers"), type="dot", color=TEAL, delay_show=150
        ),
    ],
    className="tabbody",
)

app = Dash(__name__)
app.title = "Passau MedCo | Retention overview"
css = """
*{box-sizing:border-box}body{margin:0;background:#f4f6f3;color:#19352e;font:16px/1.5 Arial,sans-serif}
main{max-width:1180px;margin:auto;padding:30px clamp(14px,4vw,48px) 60px}header{margin-bottom:22px}
header small{font-weight:bold;letter-spacing:.08em;color:#176653}h1{font-size:clamp(28px,4vw,42px);letter-spacing:-.04em;margin:4px 0}
h2{font-size:26px;margin:15px 0 8px}h3{font-size:17px;margin:0 0 6px}p{margin:6px 0;color:#435b52}
.tabbody{padding-top:7px}.grid,.pair{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,235px),1fr));gap:14px;margin:14px 0}
.panel{padding:20px;background:white;border:1px solid #d5dfd9;border-radius:10px;margin-bottom:12px;min-width:0}.grid>.panel,.pair>.panel{margin:0}
.number{font-size:38px;font-weight:bold;line-height:1.2}.score{font-size:50px;letter-spacing:-.05em;line-height:1.1;font-weight:bold}
.hero{margin:16px 0;display:flex;align-items:center;gap:26px;flex-wrap:wrap;border-left:5px solid #176653}.hero.flag{border-left-color:#a44730}
.flag .score{color:#923d29}.tag{font-weight:bold;font-size:15px}.muted,.sub{color:#52685f}.small{font-size:14px}
label,summary{font-weight:bold}label{display:block;margin:12px 0 5px}summary{cursor:pointer}.chart{padding:8px}
ul.factors{padding:0;list-style:none;margin:8px 0}.factors li{padding:9px 0;border-top:1px solid #e4e9e5}
.feature-table{width:100%;border-collapse:collapse;table-layout:fixed;margin-top:8px}
.feature-table th,.feature-table td{text-align:left;padding:8px 10px;overflow-wrap:anywhere}
.feature-table thead{background:#e8efeb}.feature-table tbody tr{border-bottom:1px solid #e4e9e5}
.feature-table tbody th{font-weight:normal}.feature-table tbody tr:nth-child(even){background:#f7f9f7}
.track{height:5px;background:#eef0ed;margin:7px 0 1px;border-radius:6px}.ink{height:100%;border-radius:6px}
@media(max-width:600px){main{padding-top:16px}.panel{padding:14px}.hero{gap:12px}.tabbody h2{font-size:23px}}
"""
app.index_string = app.index_string.replace("</head>", f"<style>{css}</style></head>")
tabs = [
    (overview, "Workforce", "overview"),
    (performance, "Model performance", "performance"),
    (employee_view, "Employee review", "employees"),
]
app.layout = html.Main(
    [
        html.Header([html.Small("PASSAU MEDCO"), html.H1("Employee retention")]),
        dcc.Tabs(
            id="view",
            value="employees",
            children=[
                dcc.Tab(
                    label=label,
                    value=value,
                    children=content,
                    selected_style={
                        "borderTop": f"3px solid {TEAL}",
                        "fontWeight": "bold",
                        "color": TEAL,
                    },
                )
                for content, label, value in tabs
            ],
        ),
    ]
)


@app.callback(Output("score-summary", "children"), Input("employee", "value"))
def employee_summary(employee_id):
    if employee_id not in scores.index:
        return "Choose an employee."
    score = scores.at[employee_id]
    flagged = score >= cutoff
    origin = (
        "Held-out test profile"
        if employee_id in test_ids
        else "Training profile (seen by the model)"
    )
    return html.Div(
        [
            html.Div(
                [
                    html.H3("Estimated attrition risk"),
                    html.Div(f"{score:.1%}", className="score"),
                    html.Div(
                        "Flagged for review" if flagged else "Below alert threshold",
                        className="tag",
                    ),
                ]
            ),
            html.Div(
                [
                    html.H3(f"Employee #{employee_id}"),
                    html.P(
                        f"Model estimate · Alert threshold {cutoff:.0%} · {origin}",
                        className="small",
                    ),
                ]
            ),
        ],
        className="panel hero flag" if flagged else "panel hero",
    )


def factor_panel(title, weights, scale, color):
    rows = []
    for feature_id, weight in weights[:5]:
        rows.append(
            html.Li(
                [
                    html.Strong(feature_label(features[feature_id])),
                    html.Div(
                        html.Div(
                            className="ink",
                            style={
                                "width": f"{100 * abs(weight) / scale:.2f}%",
                                "background": color,
                            },
                        ),
                        className="track",
                    ),
                ]
            )
        )
    return html.Div(
        [
            html.H3(title),
            html.Ul(rows, className="factors")
            if rows
            else html.P("None among the strongest factors for this profile."),
        ],
        className="panel",
    )


def employee_feature_table(employee_id, ordered_weights):
    explained = [features[feature_id] for feature_id, _ in ordered_weights]
    columns = explained + [col for col in X.columns if col not in explained]
    row = X.loc[employee_id]
    return html.Div(
        [
            html.H3(f"Feature values for employee #{employee_id}"),
            html.P(
                "Features used in the LIME explanation appear first.", className="small"
            ),
            html.Table(
                [
                    html.Thead(
                        html.Tr(
                            [
                                html.Th("Feature", scope="col"),
                                html.Th("Employee value", scope="col"),
                            ]
                        )
                    ),
                    html.Tbody(
                        [
                            html.Tr(
                                [
                                    html.Th(feature_label(col), scope="row"),
                                    html.Td(feature_value(col, row[col])),
                                ]
                            )
                            for col in columns
                        ]
                    ),
                ],
                className="feature-table",
            ),
        ],
        className="panel",
    )


@app.callback(Output("employee-drivers", "children"), Input("employee", "value"))
def employee_drivers(employee_id):
    if employee_id not in scores.index:
        return []
    weights, fidelity, local_score = explain(int(employee_id))
    ordered = sorted(weights, key=lambda item: abs(item[1]), reverse=True)
    scale = max((abs(w) for _, w in ordered), default=1) or 1
    return html.Div(
        [
            html.H2("What influenced this score?"),
            html.P(
                f"Employee #{employee_id} · Longer bars show stronger influences in the local explanation.",
                className="sub",
            ),
            html.Div(
                [
                    factor_panel(
                        "Top factors pushing the score up",
                        [(i, w) for i, w in ordered if w > 0],
                        scale,
                        RUST,
                    ),
                    factor_panel(
                        "Top factors pushing the score down",
                        [(i, w) for i, w in ordered if w < 0],
                        scale,
                        TEAL,
                    ),
                ],
                className="pair",
            ),
            html.P(
                "These factors describe how the model responds to similar profiles. Use them as questions for a conversation.",
                className="small",
            ),
            employee_feature_table(employee_id, ordered),
            html.Details(
                [
                    html.Summary("How closely does the explanation match?"),
                    html.P(
                        f"The forest estimated {scores.at[employee_id]:.1%}. The local LIME approximation estimated {local_score:.1%}."
                    ),
                    html.P(
                        f"Local fit (R²): {fidelity:.2f}. Values closer to 1 indicate a closer fit across the simulated profiles."
                    ),
                ],
                className="panel",
            ),
        ]
    )


if __name__ == "__main__":
    app.run(port=8051)
