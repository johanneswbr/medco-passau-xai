"""Management view of the Passau MedCo attrition model. Run with uv run app_management.py."""

import glob
import os
import re
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
from dash import Dash, Input, Output, State, ctx, dcc, html
from lime.lime_tabular import LimeTabularExplainer
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent


def find_artifact_file(patterns):
    for pattern in patterns:
        direct = ROOT / pattern
        if direct.is_file():
            return direct
        matches = glob.glob(str(ROOT / pattern), recursive=True)
        if matches:
            return Path(matches[0])
    return None


def percent(numerator, denominator):
    return f"{numerator / denominator:.0%}" if denominator else "-"


data_path = find_artifact_file(["data/employee-attrition.csv", "data/*.csv", "**/*.csv"])
if data_path is None:
    raise FileNotFoundError("Dataset CSV file not found.")

employees = pd.read_csv(data_path)
employees.columns = employees.columns.str.strip()
for column in employees.select_dtypes(include=["object", "string"]):
    employees[column] = employees[column].str.strip()

artifact_path = find_artifact_file(["artifacts/random_forest.joblib", "**/random_forest.joblib"])
if artifact_path is None:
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


TEAL, RUST = "#176653", "#a44730"
GRADIENT_SCALE = ["#8ec2b3", "#5da38f", "#2f826c", "#176653", "#0f4739"]


def grouped_chart(column, title):
    groups = (
        target.groupby(employees[column], observed=True)
        .agg(["mean", "sum", "count"])
        .reset_index()
        .sort_values("mean", ascending=False)
    )
    groups[column] = groups[column].astype(str)
    fig = px.bar(
        groups,
        x=column,
        y="mean",
        color="mean",
        color_continuous_scale=GRADIENT_SCALE,
        text=groups["mean"].map("{:.1%}".format),
        custom_data=["sum", "count"],
        title=title,
        template="plotly_white",
    )
    fig.update_traces(
        textposition="outside",
        cliponaxis=False,
        hovertemplate="%{x}<br>%{customdata[0]} left out of %{customdata[1]}<extra></extra>",
    )
    fig.update_layout(
        height=225,
        margin={"l": 44, "r": 16, "t": 40, "b": 32},
        coloraxis_showscale=False,
        xaxis={
            "title": None,
            "categoryorder": "array",
            "categoryarray": groups[column].tolist(),
        },
        yaxis_title=None,
        yaxis_tickformat=".0%",
        yaxis_range=[0, max(groups["mean"].max() * 1.24, 0.05)],
        font_family="Arial",
    )
    return dcc.Graph(figure=fig, config={"displayModeBar": False}, responsive=True)


# Horizontal bar chart: Attrition rate by monthly income quartile (highest to lowest from top to bottom).
income_quartiles = pd.qcut(
    employees["MonthlyIncome"],
    q=4,
    labels=["Q1 (Lowest)", "Q2 (Lower-Mid)", "Q3 (Upper-Mid)", "Q4 (Highest)"],
)
income_groups = (
    target.groupby(income_quartiles, observed=False)
    .agg(["mean", "sum", "count"])
    .reset_index()
    .sort_values("mean", ascending=False)
)
income_groups["MonthlyIncome"] = income_groups["MonthlyIncome"].astype(str)

income_rate_chart = px.bar(
    income_groups,
    x="mean",
    y="MonthlyIncome",
    color="mean",
    color_continuous_scale=GRADIENT_SCALE,
    orientation="h",
    text=income_groups["mean"].map("{:.1%}".format),
    custom_data=["sum", "count"],
    title="Attrition rate by monthly income quartile (highest to lowest)",
    template="plotly_white",
)
income_rate_chart.update_traces(
    textposition="outside",
    cliponaxis=False,
    hovertemplate="%{y}<br>Attrition rate: %{x:.1%}<br>%{customdata[0]} left out of %{customdata[1]}<extra></extra>",
)
income_rate_chart.update_layout(
    height=235,
    margin={"l": 110, "r": 40, "t": 40, "b": 30},
    coloraxis_showscale=False,
    xaxis={
        "title": None,
        "tickformat": ".0%",
        "range": [0, max(income_groups["mean"].max() * 1.18, 0.05)],
    },
    yaxis={
        "title": None,
        "categoryorder": "array",
        "categoryarray": income_groups["MonthlyIncome"].tolist()[::-1],
    },
    font_family="Arial",
)

# Monthly income distribution by attrition status (box plot).
income_chart = px.box(
    employees,
    x="Attrition",
    y="MonthlyIncome",
    template="plotly_white",
    labels={"Attrition": "Attrition", "MonthlyIncome": "Monthly income"},
    title="Monthly income by attrition status",
    color_discrete_sequence=[TEAL],
)
income_chart.update_layout(
    height=235,
    margin={"l": 48, "r": 16, "t": 40, "b": 32},
    font_family="Arial",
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

top_features = importance_by_column.nlargest(10).sort_values(ascending=False)
importance_chart = px.bar(
    x=top_features.values,
    y=[feature_label(c) for c in top_features.index],
    color=top_features.values,
    color_continuous_scale=GRADIENT_SCALE,
    orientation="h",
    text=[f"{v:.1%}" for v in top_features.values],
    labels={"x": "Share of forest split importance", "y": ""},
    template="plotly_white",
)
importance_chart.update_traces(textposition="outside", cliponaxis=False)
importance_chart.update_layout(
    height=275,
    coloraxis_showscale=False,
    xaxis_tickformat=".0%",
    xaxis_range=[0, max(top_features.values.max() * 1.18, 0.05)],
    yaxis={"autorange": "reversed"},
    margin={"l": 160, "r": 30, "t": 12, "b": 32},
)

employee_options = [
    {
        "label": (
            f"#{employee_id}  -  {row.JobRole}  -  {scores.at[employee_id]:.1%}"
            + ("  -  Flagged" if scores.at[employee_id] >= cutoff else "")
        ),
        "value": int(employee_id),
    }
    for employee_id, row in employees.sort_index().iterrows()
]

# Insights and recommendations data per dashboard section.
top_dept_row = target.groupby(employees["Department"], observed=True).mean().sort_values(ascending=False)
top_dept_name = str(top_dept_row.index[0])
top_dept_rate = float(top_dept_row.iloc[0])

overtime_rates = target.groupby(employees["OverTime"], observed=True).mean()
ot_yes_rate = float(overtime_rates.get("Yes", 0.0))
ot_no_rate = float(overtime_rates.get("No", 0.0))

top_income_q = str(income_groups.iloc[0]["MonthlyIncome"])
top_income_rate = float(income_groups.iloc[0]["mean"])

WORKFORCE_ITEMS = [
    {
        "title": "Insight 1 - Department Attrition",
        "detail": f"{top_dept_name} shows the highest observed attrition rate ({top_dept_rate:.1%}), ahead of other departments.",
        "recommendation": f"Prioritize retention check-ins with {top_dept_name} managers to review team workload, role alignment, and support needs.",
    },
    {
        "title": "Insight 2 - Overtime Pressure",
        "detail": f"Employees working overtime leave at {ot_yes_rate:.1%} compared with {ot_no_rate:.1%} for employees without overtime.",
        "recommendation": "Review recurring overtime hours and rebalance task distribution early to prevent burnout.",
    },
    {
        "title": "Insight 3 - Pay & Income Quartiles",
        "detail": f"Attrition is highest in {top_income_q} ({top_income_rate:.1%}), indicating sensitivity to pay and career progression.",
        "recommendation": f"Review compensation bands, equity/bonus visibility, and growth steps for roles in {top_income_q}.",
    },
]

top_feat_1_name = feature_label(top_features.index[0])
top_feat_1_share = float(top_features.iloc[0])
top_feat_2_name = feature_label(top_features.index[1])
top_feat_2_share = float(top_features.iloc[1])

PERFORMANCE_ITEMS = [
    {
        "title": "Insight 1 - Alert Coverage",
        "detail": f"The model flags {percent(tp, tp + fn)} ({tp} of {tp + fn}) of actual attrition cases in the test group at a {cutoff:.0%} threshold.",
        "recommendation": "Use the alert threshold to focus proactive HR outreach on higher-risk employees rather than reviewing everyone manually.",
    },
    {
        "title": "Insight 2 - Alert Precision",
        "detail": f"Among flagged employees, {percent(tp, tp + fp)} left ({tp} left vs. {fp} stayed), above the {test_y.mean():.1%} test baseline.",
        "recommendation": "Treat alerts as conversation starters with managers, not standalone automated decisions.",
    },
    {
        "title": "Insight 3 - Primary Model Drivers",
        "detail": f"{top_feat_1_name} ({top_feat_1_share:.1%}) and {top_feat_2_name} ({top_feat_2_share:.1%}) lead split importance across the forest.",
        "recommendation": "Align HR retention playbooks around the top drivers first when planning team-level interventions.",
    },
]


@lru_cache(maxsize=256)
def build_employee_items_cached(employee_id, flagged):
    weights, _, _ = explain(int(employee_id))
    ordered_weights = sorted(weights, key=lambda item: abs(item[1]), reverse=True)
    up_factors = [(i, w) for i, w in ordered_weights if w > 0][:3]
    down_factors = [(i, w) for i, w in ordered_weights if w < 0][:2]

    items = []
    for idx_num, (feat_idx, _) in enumerate(up_factors, start=1):
        col = features[feat_idx]
        lbl = feature_label(col)
        val = feature_value(col, X.loc[employee_id, col])
        if col == "OverTime":
            rec = "Check overtime load with the employee and team lead; redistribute tasks or ease peak hours where possible."
        elif col in {"MonthlyIncome", "StockOptionLevel", "PercentSalaryHike"}:
            rec = "Review compensation competitiveness, pay band positioning, and upcoming review or reward options."
        elif col in {"YearsSinceLastPromotion", "JobLevel"}:
            rec = "Discuss career milestones, skill growth, and clear progression options during a 1-on-1 check-in."
        elif col in {"YearsWithCurrManager", "EnvironmentSatisfaction", "JobSatisfaction"}:
            rec = "Hold a supportive check-in focused on manager-employee communication, team support, and day-to-day blockers."
        elif col in {"WorkLifeBalance", "DistanceFromHome"}:
            rec = "Explore practical flexibility or schedule adjustments that fit team and role requirements."
        else:
            rec = f"Bring {lbl} into a supportive conversation to understand how it affects the employee's day-to-day experience."

        items.append(
            {
                "title": f"Insight {idx_num} - {lbl} (Risk Up)",
                "detail": f"Current value for Employee #{employee_id}: {val}. This factor pushes estimated attrition risk upward.",
                "recommendation": rec,
            }
        )

    if down_factors:
        feat_idx, _ = down_factors[0]
        col = features[feat_idx]
        lbl = feature_label(col)
        val = feature_value(col, X.loc[employee_id, col])
        items.append(
            {
                "title": f"Insight {len(items) + 1} - {lbl} (Stabilizing)",
                "detail": f"Current value: {val}. This currently helps keep attrition risk lower than it would otherwise be.",
                "recommendation": "Preserve this stabilizing factor and reinforce what is working well during regular check-ins.",
            }
        )

    if not items:
        items.append(
            {
                "title": "Insight 1 - Overall Risk Profile",
                "detail": "Flagged for review." if flagged else "Currently below the alert threshold.",
                "recommendation": "Schedule a regular, supportive check-in to review workload and career goals.",
            }
        )

    return items


BTN_ACTIVE = "action-btn action-btn-primary"
BTN_INACTIVE = "action-btn"


def hub_component(prefix):
    """Reusable interactive hub: Insights button + Recommendations button + per-insight Recommendation buttons."""
    insight_cards = []
    for i in range(1, 4):
        insight_cards.append(
            html.Div(
                [
                    html.Div(
                        [
                            html.Button(
                                f"Insight {i}",
                                id=f"{prefix}-ins-btn-{i}",
                                n_clicks=0,
                                className="insight-title-btn",
                            ),
                            html.Button(
                                "Recommendation",
                                id=f"{prefix}-rec-btn-{i}",
                                n_clicks=0,
                                className="action-btn-sm",
                            ),
                        ],
                        className="insight-top",
                    ),
                    html.Div(id=f"{prefix}-ins-body-{i}"),
                    html.Div(id=f"{prefix}-rec-body-{i}"),
                ],
                className="insight-card",
            )
        )

    return html.Div(
        [
            html.Div(
                [
                    html.Div(
                        [
                            html.H3("Insights & Recommendations"),
                            html.P(
                                "Click Insights, then click any Insight and its Recommendation button.",
                                className="small muted",
                            ),
                        ]
                    ),
                    html.Div(
                        [
                            html.Button(
                                "Insights",
                                id=f"{prefix}-btn-insights",
                                n_clicks=0,
                                className=BTN_INACTIVE,
                            ),
                            html.Button(
                                "Recommendations",
                                id=f"{prefix}-btn-all-recs",
                                n_clicks=0,
                                className=BTN_INACTIVE,
                            ),
                            html.Button(
                                "Close All",
                                id=f"{prefix}-btn-reset",
                                n_clicks=0,
                                className="action-btn-sm",
                            ),
                        ],
                        className="btn-group",
                    ),
                ],
                className="hub-header",
            ),
            html.Div(
                insight_cards,
                id=f"{prefix}-insights-list",
                style={"display": "none"},
            ),
            html.Div(
                id=f"{prefix}-all-recs-box",
                style={"display": "none"},
            ),
        ],
        className="panel",
    )


def metric(label, number, detail):
    return html.Div(
        [html.H3(label), html.Div(number, className="number"), html.P(detail)],
        className="panel",
    )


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
                html.Div(
                    grouped_chart(c, t),
                    className="panel chart",
                )
                for c, t in [
                    ("Department", "Attrition rate by department (highest to lowest)"),
                    ("OverTime", "Attrition rate by overtime (highest to lowest)"),
                ]
            ],
            className="grid",
        ),
        html.Div(
            [
                html.Div(
                    dcc.Graph(figure=income_rate_chart, config={"displayModeBar": False}),
                    className="panel chart",
                ),
                html.Div(
                    dcc.Graph(figure=income_chart, config={"displayModeBar": False}),
                    className="panel chart",
                ),
            ],
            className="grid",
        ),
        hub_component("wf"),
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
        hub_component("pf"),
        html.Div(
            [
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
                        html.Summary("Which features do the trees use? (highest to lowest)"),
                        html.P(
                            "Ordered from highest to lowest share of split importance across the forest."
                        ),
                        dcc.Graph(figure=importance_chart, config={"displayModeBar": False}),
                    ],
                    className="panel",
                ),
            ],
            className="grid",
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
            optionHeight=42,
        ),
        html.Div(id="score-summary", **{"aria-live": "polite"}),
        hub_component("emp"),
        dcc.Loading(
            html.Div(id="employee-drivers"), type="dot", color=TEAL, delay_show=150
        ),
    ],
    className="tabbody",
)

app = Dash(__name__)
app.title = "Passau MedCo | Retention overview"
css = """
*{box-sizing:border-box}body{margin:0;background:#f4f6f3;color:#19352e;font:15px/1.4 Arial,sans-serif}
main{max-width:1320px;margin:auto;padding:16px clamp(14px,3vw,36px) 32px}header{margin-bottom:12px}
header small{font-weight:bold;letter-spacing:.08em;color:#176653}h1{font-size:clamp(24px,3.2vw,34px);letter-spacing:-.03em;margin:2px 0}
h2{font-size:21px;margin:8px 0 4px}h3{font-size:15.5px;margin:0 0 4px}p{margin:3px 0;color:#435b52}
.tabbody{padding-top:4px}.grid,.pair{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,260px),1fr));gap:10px;margin:8px 0}
.panel{padding:13px 16px;background:white;border:1px solid #d5dfd9;border-radius:10px;margin-bottom:8px;min-width:0}.grid>.panel,.pair>.panel{margin:0}
.number{font-size:30px;font-weight:bold;line-height:1.1}.score{font-size:40px;letter-spacing:-.04em;line-height:1.05;font-weight:bold}
.hero{margin:10px 0;border-left:5px solid #176653}.hero.flag{border-left-color:#a44730}
.flag .status-text{color:#923d29}.status-text{color:#176653}.tag{font-weight:bold;font-size:14px}.muted,.sub{color:#52685f}.small{font-size:13px}
label,summary{font-weight:bold}label{display:block;margin:6px 0 3px}summary{cursor:pointer}.chart{padding:5px}
ul.factors{padding:0;list-style:none;margin:5px 0}.factors li{padding:6px 0;border-top:1px solid #e4e9e5}
ul.factors li:first-child{border-top:none}
.hub-header{display:flex;justify-content:space-between;align-items:flex-start;gap:8px;flex-wrap:wrap;margin-bottom:4px}
.btn-group{display:flex;gap:7px;flex-wrap:wrap;align-items:center}
.action-btn{border:1px solid #176653;border-radius:7px;padding:5px 11px;font-size:12.5px;font-weight:bold;cursor:pointer;background:white;color:#176653}
.action-btn:hover{background:#eef5f2}
.action-btn-primary{background:#176653;color:white}
.action-btn-primary:hover{background:#125242}
.action-btn-sm{padding:4px 9px;font-size:12px;border-radius:6px;background:#f2f7f4;color:#176653;border:1px solid #bcd1c7;font-weight:bold;cursor:pointer}
.action-btn-sm:hover{background:#e2efe8}
.insight-card{border:1px solid #e2e8e4;border-radius:8px;padding:8px 10px;margin-top:7px;background:#fcfdfb}
.insight-top{display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap}
.insight-title-btn{background:none;border:none;padding:0;text-align:left;font-weight:bold;font-size:13.5px;color:#19352e;cursor:pointer}
.insight-title-btn:hover{color:#176653;text-decoration:underline}
.rec-box{margin-top:6px;padding:7px 10px;border-left:3px solid #176653;background:#f2f7f4;border-radius:4px;font-size:12.5px;color:#1f3b33}
.feature-table{width:100%;border-collapse:collapse;table-layout:fixed;margin-top:5px}
.feature-table th,.feature-table td{text-align:left;padding:5px 8px;overflow-wrap:anywhere}
.feature-table thead{background:#e8efeb}.feature-table tbody tr{border-bottom:1px solid #e4e9e5}
.feature-table tbody th{font-weight:normal}.feature-table tbody tr:nth-child(even){background:#f7f9f7}
.track{height:5px;background:#eef0ed;margin:5px 0 1px;border-radius:6px}.ink{height:100%;border-radius:6px}
@media(max-width:600px){main{padding-top:14px}.panel{padding:12px}.hero{gap:12px}.tabbody h2{font-size:20px}}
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
            value="overview",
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


def register_hub_callbacks(prefix, items_getter):
    @app.callback(
        [
            Output(f"{prefix}-insights-list", "style"),
            Output(f"{prefix}-all-recs-box", "style"),
            Output(f"{prefix}-all-recs-box", "children"),
            Output(f"{prefix}-btn-insights", "className"),
            Output(f"{prefix}-btn-all-recs", "className"),
            Output(f"{prefix}-ins-btn-1", "children"),
            Output(f"{prefix}-ins-btn-2", "children"),
            Output(f"{prefix}-ins-btn-3", "children"),
            Output(f"{prefix}-ins-body-1", "children"),
            Output(f"{prefix}-ins-body-2", "children"),
            Output(f"{prefix}-ins-body-3", "children"),
            Output(f"{prefix}-rec-body-1", "children"),
            Output(f"{prefix}-rec-body-2", "children"),
            Output(f"{prefix}-rec-body-3", "children"),
        ],
        [
            Input(f"{prefix}-btn-insights", "n_clicks"),
            Input(f"{prefix}-btn-all-recs", "n_clicks"),
            Input(f"{prefix}-btn-reset", "n_clicks"),
            Input(f"{prefix}-ins-btn-1", "n_clicks"),
            Input(f"{prefix}-ins-btn-2", "n_clicks"),
            Input(f"{prefix}-ins-btn-3", "n_clicks"),
            Input(f"{prefix}-rec-btn-1", "n_clicks"),
            Input(f"{prefix}-rec-btn-2", "n_clicks"),
            Input(f"{prefix}-rec-btn-3", "n_clicks"),
            Input("employee", "value"),
        ],
        [
            State(f"{prefix}-insights-list", "style"),
            State(f"{prefix}-all-recs-box", "style"),
            State(f"{prefix}-ins-body-1", "children"),
            State(f"{prefix}-ins-body-2", "children"),
            State(f"{prefix}-ins-body-3", "children"),
            State(f"{prefix}-rec-body-1", "children"),
            State(f"{prefix}-rec-body-2", "children"),
            State(f"{prefix}-rec-body-3", "children"),
        ],
    )
    def handle_hub(
        n_ins,
        n_all,
        n_reset,
        n_i1,
        n_i2,
        n_i3,
        n_r1,
        n_r2,
        n_r3,
        selected_emp,
        list_style,
        all_style,
        b1,
        b2,
        b3,
        r1,
        r2,
        r3,
    ):
        items = items_getter(selected_emp)
        titles = [item["title"] if idx < len(items) else f"Insight {idx + 1}" for idx, item in enumerate(items)]
        while len(titles) < 3:
            titles.append(f"Insight {len(titles) + 1}")

        ins_bodies = [b1, b2, b3]
        rec_bodies = [r1, r2, r3]
        show_list = bool(list_style and list_style.get("display") != "none")
        show_all = bool(all_style and all_style.get("display") != "none")
        all_children = []

        triggered = ctx.triggered_id

        if triggered == "employee":
            ins_bodies = [[], [], []]
            rec_bodies = [[], [], []]
        elif triggered == f"{prefix}-btn-reset":
            show_list = False
            show_all = False
            ins_bodies = [[], [], []]
            rec_bodies = [[], [], []]
        elif triggered == f"{prefix}-btn-insights":
            show_list = not show_list
            if show_list:
                show_all = False
        elif triggered == f"{prefix}-btn-all-recs":
            show_all = not show_all
            if show_all:
                show_list = False
        else:
            for idx in range(3):
                if triggered == f"{prefix}-ins-btn-{idx + 1}":
                    show_list = True
                    show_all = False
                    if ins_bodies[idx]:
                        ins_bodies[idx] = []
                    elif idx < len(items):
                        ins_bodies[idx] = [
                            html.P(items[idx]["detail"], className="small", style={"marginTop": "8px"})
                        ]
                elif triggered == f"{prefix}-rec-btn-{idx + 1}":
                    show_list = True
                    show_all = False
                    if rec_bodies[idx]:
                        rec_bodies[idx] = []
                    elif idx < len(items):
                        rec_bodies[idx] = [
                            html.Div(
                                [html.Strong("Recommendation: "), items[idx]["recommendation"]],
                                className="rec-box",
                            )
                        ]

        if show_all:
            all_children = [
                html.Div(
                    "All Recommendations",
                    style={"fontWeight": "bold", "fontSize": "14px", "marginTop": "10px"},
                ),
                html.Ul(
                    [
                        html.Li([html.Strong(f"{it['title']}: "), it["recommendation"]])
                        for it in items
                    ],
                    className="factors",
                ),
            ]

        ins_btn_cls = BTN_ACTIVE if show_list else BTN_INACTIVE
        all_btn_cls = BTN_ACTIVE if show_all else BTN_INACTIVE

        return (
            {"display": "block"} if show_list else {"display": "none"},
            {"display": "block"} if show_all else {"display": "none"},
            all_children,
            ins_btn_cls,
            all_btn_cls,
            titles[0],
            titles[1],
            titles[2],
            ins_bodies[0],
            ins_bodies[1],
            ins_bodies[2],
            rec_bodies[0],
            rec_bodies[1],
            rec_bodies[2],
        )


register_hub_callbacks("wf", lambda _emp: WORKFORCE_ITEMS)
register_hub_callbacks("pf", lambda _emp: PERFORMANCE_ITEMS)


def _emp_items(emp_id):
    if emp_id not in scores.index:
        emp_id = initial_id
    flagged = bool(scores.at[emp_id] >= cutoff)
    return build_employee_items_cached(int(emp_id), flagged)


register_hub_callbacks("emp", _emp_items)


@app.callback(Output("score-summary", "children"), Input("employee", "value"))
def employee_summary(employee_id):
    if employee_id not in scores.index:
        return "Choose an employee."
    score = scores.at[employee_id]
    flagged = score >= cutoff
    emp_row = employees.loc[employee_id]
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
                    html.Div(f"{score:.1%}", className="number status-text"),
                    html.P("Predicted probability of leaving", className="small muted"),
                ],
                className="panel hero flag" if flagged else "panel hero",
            ),
            html.Div(
                [
                    html.H3("Alert status"),
                    html.Div(
                        "Flagged for review" if flagged else "Below alert threshold",
                        className="tag status-text",
                    ),
                    html.P(f"Alert cutoff is {cutoff:.0%}", className="small muted"),
                ],
                className="panel hero flag" if flagged else "panel hero",
            ),
            html.Div(
                [
                    html.H3(f"Employee #{employee_id} - {emp_row.JobRole}"),
                    html.P(f"Department: {emp_row.Department}", className="small"),
                    html.P(origin, className="small muted"),
                ],
                className="panel",
            ),
        ],
        className="grid",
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
                "Features used in the explanation appear first.", className="small"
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
                f"Employee #{employee_id} - Ordered from strongest to lighter influence (longer bars = stronger effect).",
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
            employee_feature_table(employee_id, ordered),
            html.Details(
                [
                    html.Summary("How closely does the explanation match?"),
                    html.P(
                        f"The model estimated {scores.at[employee_id]:.1%}. The local explanation estimated {local_score:.1%}."
                    ),
                    html.P(
                        f"Local fit (R²): {fidelity:.2f}. Values closer to 1 indicate a closer fit across simulated profiles."
                    ),
                ],
                className="panel",
            ),
        ]
    )


if __name__ == "__main__":
    app.run(port=int(os.environ.get("PORT", 8051)))