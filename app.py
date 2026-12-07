import glob
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, dcc, html, Input, Output
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_curve, auc, confusion_matrix
import lime
import lime.lime_tabular


def find_file(patterns):
    for pattern in patterns:
        matches = glob.glob(pattern, recursive=True)
        if matches:
            return matches[0]
    return None


def format_feature_label(text):
    replacements = {
        "MonthlyIncome": "Monthly Income",
        "TotalWorkingYears": "Total Working Years",
        "YearsAtCompany": "Years at Company",
        "YearsWithCurrManager": "Years with Current Manager",
        "DistanceFromHome": "Distance from Home",
        "NumCompaniesWorked": "Num. Companies Worked",
        "StockOptionLevel": "Stock Option Level",
        "YearsInCurrentRole": "Years in Current Role",
        "PercentSalaryHike": "Percent Salary Hike",
        "JobSatisfaction": "Job Satisfaction",
        "EnvironmentSatisfaction": "Environment Satisfaction",
        "WorkLifeBalance": "Work-Life Balance",
        "JobInvolvement": "Job Involvement",
        "JobLevel": "Job Level",
        "JobRole": "Job Role",
        "BusinessTravel": "Business Travel",
        "EducationField": "Education Field",
        "MaritalStatus": "Marital Status",
        "OverTime_Yes": "OverTime: Yes",
        "OverTime_No": "OverTime: No",
        "OverTime": "OverTime",
    }
    for k, v in replacements.items():
        text = text.replace(k, v)
    return text.replace("_", ": ")


data_path = find_file(["data/*.csv", "*.csv", "**/*.csv"])
if not data_path:
    raise FileNotFoundError("Dataset CSV file not found.")

df = pd.read_csv(data_path)
df.columns = df.columns.str.strip()
for col in df.select_dtypes(include=["object", "string"]).columns:
    df[col] = df[col].str.strip()

model_path = find_file(["artifacts/random_forest.joblib", "**/random_forest.joblib"])
if not model_path:
    raise FileNotFoundError("Model artifact random_forest.joblib not found.")

artifact = joblib.load(model_path)
model = artifact["pipeline"]
threshold = artifact.get("threshold", 0.41)
random_state = artifact.get("random_state", 42)
feature_columns = artifact["feature_columns"]
cat_cols = artifact["categorical"]

df["Attrition_Flag"] = df["Attrition"].map({"Yes": 1, "No": 0})
X = df[feature_columns].copy()
y = df["Attrition_Flag"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=random_state, stratify=y
)

y_probs = model.predict_proba(X_test)[:, 1]
y_preds = (y_probs >= threshold).astype(int)

precision, recall, _ = precision_recall_curve(y_test, y_probs)
pr_auc_score = auc(recall, precision)
cm = confusion_matrix(y_test, y_preds)
detected_attrition = int(cm[1, 1])
total_actual_attrition = int(cm[1, 0] + cm[1, 1])

feature_names = model.named_steps["preprocess"].get_feature_names_out()
importances = model.named_steps["model"].feature_importances_

agg_records = []
for raw_name, imp in zip(feature_names, importances):
    clean_name = raw_name.replace("numeric__", "").replace("categorical__", "")
    matched_col = clean_name
    for col in feature_columns:
        if clean_name == col or clean_name.startswith(col + "_"):
            matched_col = col
            break
    agg_records.append({"RawFeature": matched_col, "ImportancePct": imp * 100})

feat_imp_df = (
    pd.DataFrame(agg_records)
    .groupby("RawFeature", as_index=False)["ImportancePct"]
    .sum()
    .sort_values("ImportancePct", ascending=False)
    .head(10)
)
feat_imp_df["Feature"] = feat_imp_df["RawFeature"].apply(format_feature_label)

df["IncomeBracket"] = pd.qcut(
    df["MonthlyIncome"],
    q=4,
    labels=["Q1 (Lowest)", "Q2 (Lower-Mid)", "Q3 (Upper-Mid)", "Q4 (Highest)"],
)
income_rate_df = (
    df.groupby("IncomeBracket", observed=False)["Attrition_Flag"]
    .mean()
    .mul(100)
    .reset_index(name="AttritionRate")
)

X_train_encoded = X_train.copy()
X_test_encoded = X_test.copy()
categorical_names = {}
categorical_indices = []

for idx, col in enumerate(feature_columns):
    if col in cat_cols:
        uniques = sorted(X[col].dropna().unique().tolist())
        mapping = {val: i for i, val in enumerate(uniques)}
        X_train_encoded[col] = X_train[col].map(mapping)
        X_test_encoded[col] = X_test[col].map(mapping)
        categorical_names[idx] = uniques
        categorical_indices.append(idx)


def lime_predict_fn(encoded_array):
    temp_df = pd.DataFrame(encoded_array, columns=feature_columns)
    for idx in categorical_indices:
        col = feature_columns[idx]
        uniques = categorical_names[idx]
        temp_df[col] = temp_df[col].round().astype(int).clip(0, len(uniques) - 1).map(lambda i: uniques[i])
    return model.predict_proba(temp_df)


explainer = lime.lime_tabular.LimeTabularExplainer(
    training_data=X_train_encoded.values,
    feature_names=feature_columns,
    class_names=["Stay", "Leave"],
    categorical_features=categorical_indices,
    categorical_names=categorical_names,
    mode="classification",
    random_state=random_state,
)

app = Dash(__name__)
app.title = "HR Attrition Analysis"

PALETTE = {"Yes": "#C85A53", "No": "#3B6E8C"}
CHART_CONFIG = {"displayModeBar": False}

attrition_rate = df["Attrition_Flag"].mean() * 100
total_employees = len(df)
left_employees = int(df["Attrition_Flag"].sum())

fig_dept = px.histogram(
    df,
    x="Department",
    color="Attrition",
    barmode="group",
    text_auto=True,
    title="Attrition by Department",
    color_discrete_map=PALETTE,
    template="plotly_white",
)
fig_dept.update_traces(textposition="outside", textfont_size=12, cliponaxis=False)
fig_dept.update_layout(
    yaxis_title="Employees",
    xaxis_title="",
    legend_title="Attrition",
    yaxis_range=[0, 950],
    margin=dict(t=55, b=30),
)

fig_overtime = px.histogram(
    df,
    x="OverTime",
    color="Attrition",
    barmode="group",
    text_auto=True,
    title="Attrition by OverTime Status",
    color_discrete_map=PALETTE,
    template="plotly_white",
)
fig_overtime.update_traces(textposition="outside", textfont_size=12, cliponaxis=False)
fig_overtime.update_layout(
    yaxis_title="Employees",
    xaxis_title="OverTime",
    legend_title="Attrition",
    yaxis_range=[0, 1080],
    margin=dict(t=55, b=30),
)

fig_income = px.box(
    df,
    x="Attrition",
    y="MonthlyIncome",
    color="Attrition",
    title="Monthly Income Distribution by Attrition",
    color_discrete_map=PALETTE,
    template="plotly_white",
)
fig_income.update_layout(
    yaxis_title="Monthly Income ($)",
    xaxis_title="Attrition",
    showlegend=False,
    margin=dict(t=50, b=30),
)

fig_feat_imp = px.bar(
    feat_imp_df.iloc[::-1],
    x="ImportancePct",
    y="Feature",
    orientation="h",
    text="ImportancePct",
    title="Top 10 Model Features (Share of Total Importance %)",
    color_discrete_sequence=["#3B6E8C"],
    template="plotly_white",
)
fig_feat_imp.update_traces(
    texttemplate="%{x:.1f}%",
    textposition="outside",
    textfont_size=11.5,
    cliponaxis=False,
)
fig_feat_imp.update_layout(
    yaxis_title="",
    xaxis_title="Importance Share (%)",
    xaxis_range=[0, feat_imp_df["ImportancePct"].max() * 1.18],
    height=420,
    margin=dict(t=50, b=40, l=175, r=40),
)

fig_income_rate = px.bar(
    income_rate_df,
    x="IncomeBracket",
    y="AttritionRate",
    text="AttritionRate",
    title="Actual Attrition Rate (%) by Monthly Income Quartile",
    color_discrete_sequence=["#C85A53"],
    template="plotly_white",
)
fig_income_rate.update_traces(
    texttemplate="%{y:.1f}%",
    textposition="outside",
    textfont_size=12,
    cliponaxis=False,
)
fig_income_rate.update_layout(
    yaxis_title="Attrition Rate (%)",
    xaxis_title="Income Quartile",
    yaxis_range=[0, income_rate_df["AttritionRate"].max() * 1.2],
    height=420,
    margin=dict(t=50, b=40, l=50, r=25),
)

employee_options = [
    {
        "label": f"ID #{df.loc[idx, 'EmployeeNumber'] if 'EmployeeNumber' in df.columns else idx} - {df.loc[idx, 'JobRole']} (Actual: {df.loc[idx, 'Attrition']})",
        "value": int(idx),
    }
    for idx in X_test.index
]

CARD_STYLE = {
    "flex": 1,
    "backgroundColor": "#FFFFFF",
    "padding": "18px 20px",
    "borderRadius": "4px",
    "border": "1px solid #DCE1E7",
}

TAB_STYLE = {
    "padding": "10px 18px",
    "fontWeight": "500",
    "backgroundColor": "#F1F5F9",
    "border": "1px solid #DCE1E7",
    "color": "#475569",
}

TAB_SELECTED_STYLE = {
    "padding": "10px 18px",
    "fontWeight": "600",
    "backgroundColor": "#FFFFFF",
    "borderTop": "3px solid #3B6E8C",
    "borderBottom": "none",
    "color": "#0F172A",
}

app.layout = html.Div(
    style={
        "fontFamily": "Segoe UI, Roboto, Helvetica, Arial, sans-serif",
        "backgroundColor": "#F8FAFC",
        "minHeight": "100vh",
        "padding": "24px 36px",
        "color": "#1E293B",
    },
    children=[
        html.Div(
            style={
                "borderBottom": "1px solid #CBD5E1",
                "paddingBottom": "14px",
                "marginBottom": "20px",
            },
            children=[
                html.H2(
                    "HR Employee Attrition Analysis",
                    style={"margin": "0", "fontWeight": "600", "color": "#0F172A"},
                ),
                html.P(
                    "Exploratory workforce analysis, Random Forest evaluation, and local LIME feature attributions",
                    style={"margin": "4px 0 0 0", "fontSize": "14px", "color": "#64748B"},
                ),
            ],
        ),
        dcc.Tabs(
            id="main-tabs",
            value="tab-eda",
            children=[
                dcc.Tab(
                    label="Workforce Overview",
                    value="tab-eda",
                    style=TAB_STYLE,
                    selected_style=TAB_SELECTED_STYLE,
                    children=[
                        html.Div(
                            style={"display": "flex", "gap": "16px", "marginTop": "20px"},
                            children=[
                                html.Div(
                                    style=CARD_STYLE,
                                    children=[
                                        html.Div("Total Employees", style={"fontSize": "13px", "color": "#64748B"}),
                                        html.Div(
                                            f"{total_employees:,}",
                                            style={"fontSize": "26px", "fontWeight": "600", "marginTop": "4px"},
                                        ),
                                    ],
                                ),
                                html.Div(
                                    style=CARD_STYLE,
                                    children=[
                                        html.Div("Attrition Rate", style={"fontSize": "13px", "color": "#64748B"}),
                                        html.Div(
                                            f"{attrition_rate:.1f}%",
                                            style={
                                                "fontSize": "26px",
                                                "fontWeight": "600",
                                                "color": "#C85A53",
                                                "marginTop": "4px",
                                            },
                                        ),
                                    ],
                                ),
                                html.Div(
                                    style=CARD_STYLE,
                                    children=[
                                        html.Div("Employees Left", style={"fontSize": "13px", "color": "#64748B"}),
                                        html.Div(
                                            f"{left_employees}",
                                            style={"fontSize": "26px", "fontWeight": "600", "marginTop": "4px"},
                                        ),
                                    ],
                                ),
                            ],
                        ),
                        html.Div(
                            style={"display": "flex", "gap": "16px", "marginTop": "16px"},
                            children=[
                                html.Div(
                                    dcc.Graph(figure=fig_dept, config=CHART_CONFIG),
                                    style={**CARD_STYLE, "padding": "12px"},
                                ),
                                html.Div(
                                    dcc.Graph(figure=fig_overtime, config=CHART_CONFIG),
                                    style={**CARD_STYLE, "padding": "12px"},
                                ),
                            ],
                        ),
                        html.Div(
                            dcc.Graph(figure=fig_income, config=CHART_CONFIG),
                            style={**CARD_STYLE, "marginTop": "16px", "padding": "12px"},
                        ),
                    ],
                ),
                dcc.Tab(
                    label="Model Performance",
                    value="tab-model",
                    style=TAB_STYLE,
                    selected_style=TAB_SELECTED_STYLE,
                    children=[
                        html.Div(
                            style={"display": "flex", "gap": "16px", "marginTop": "20px"},
                            children=[
                                html.Div(
                                    style=CARD_STYLE,
                                    children=[
                                        html.Div(
                                            "Attrition Cases Detected (Test Recall)",
                                            style={"fontSize": "13px", "color": "#64748B"},
                                        ),
                                        html.Div(
                                            f"{detected_attrition} / {total_actual_attrition}",
                                            style={
                                                "fontSize": "26px",
                                                "fontWeight": "600",
                                                "color": "#3B6E8C",
                                                "marginTop": "4px",
                                            },
                                        ),
                                        html.Div(
                                            f"Classification threshold: {threshold:.2f}",
                                            style={"fontSize": "12px", "color": "#94A3B8", "marginTop": "4px"},
                                        ),
                                    ],
                                ),
                                html.Div(
                                    style=CARD_STYLE,
                                    children=[
                                        html.Div("PR-AUC Score", style={"fontSize": "13px", "color": "#64748B"}),
                                        html.Div(
                                            f"{pr_auc_score:.2f}",
                                            style={"fontSize": "26px", "fontWeight": "600", "marginTop": "4px"},
                                        ),
                                        html.Div(
                                            "Precision-Recall Area Under Curve",
                                            style={"fontSize": "12px", "color": "#94A3B8", "marginTop": "4px"},
                                        ),
                                    ],
                                ),
                            ],
                        ),
                        html.Div(
                            style={"display": "flex", "gap": "16px", "marginTop": "16px"},
                            children=[
                                html.Div(
                                    dcc.Graph(figure=fig_feat_imp, config=CHART_CONFIG),
                                    style={"width": "55%", **CARD_STYLE, "padding": "12px"},
                                ),
                                html.Div(
                                    dcc.Graph(figure=fig_income_rate, config=CHART_CONFIG),
                                    style={"width": "45%", **CARD_STYLE, "padding": "12px"},
                                ),
                            ],
                        ),
                    ],
                ),
                dcc.Tab(
                    label="Individual Explanation (LIME)",
                    value="tab-lime",
                    style=TAB_STYLE,
                    selected_style=TAB_SELECTED_STYLE,
                    children=[
                        html.Div(
                            style={
                                "display": "flex",
                                "gap": "20px",
                                "marginTop": "20px",
                                "alignItems": "flex-start",
                            },
                            children=[
                                html.Div(
                                    style={
                                        "width": "32%",
                                        "backgroundColor": "#FFFFFF",
                                        "padding": "20px",
                                        "borderRadius": "4px",
                                        "border": "1px solid #DCE1E7",
                                    },
                                    children=[
                                        html.Label(
                                            "Select Test Employee",
                                            style={"fontWeight": "600", "fontSize": "14px", "color": "#334155"},
                                        ),
                                        dcc.Dropdown(
                                            id="employee-dropdown",
                                            options=employee_options,
                                            value=employee_options[0]["value"],
                                            clearable=False,
                                            style={"marginTop": "8px", "marginBottom": "20px", "fontSize": "13px"},
                                        ),
                                        html.Div(id="employee-profile-table"),
                                    ],
                                ),
                                html.Div(
                                    style={
                                        "width": "68%",
                                        "backgroundColor": "#FFFFFF",
                                        "padding": "16px",
                                        "borderRadius": "4px",
                                        "border": "1px solid #DCE1E7",
                                    },
                                    children=[
                                        dcc.Graph(
                                            id="lime-explanation-graph",
                                            config=CHART_CONFIG,
                                        ),
                                    ],
                                ),
                            ],
                        )
                    ],
                ),
            ],
        ),
    ],
)


@app.callback(
    [Output("employee-profile-table", "children"), Output("lime-explanation-graph", "figure")],
    [Input("employee-dropdown", "value")],
)
def update_lime_explanation(emp_idx):
    row_raw = X_test.loc[[emp_idx]]
    row_encoded = X_test_encoded.loc[emp_idx].values
    prob_attrition = model.predict_proba(row_raw)[0, 1] * 100

    if prob_attrition >= threshold * 100:
        status_text = "High Risk"
        status_color = "#C85A53"
    elif prob_attrition >= 25:
        status_text = "Moderate Risk"
        status_color = "#D9822B"
    else:
        status_text = "Low Risk"
        status_color = "#3B6E8C"

    exp = explainer.explain_instance(
        data_row=row_encoded,
        predict_fn=lime_predict_fn,
        num_features=10,
    )
    exp_list = exp.as_list()
    features = [format_feature_label(item[0]) for item in exp_list][::-1]
    weights = [item[1] for item in exp_list][::-1]
    colors = ["#C85A53" if w > 0 else "#3B6E8C" for w in weights]

    max_abs_w = max(abs(w) for w in weights) if weights else 0.1

    fig_lime = go.Figure(
        go.Bar(
            x=weights,
            y=features,
            orientation="h",
            marker_color=colors,
            text=weights,
            texttemplate="%{x:+.3f}",
            textposition="outside",
            textfont=dict(size=11.5),
            cliponaxis=False,
        )
    )
    fig_lime.update_layout(
        title="LIME Feature Contributions (Red: Increases Attrition | Blue: Supports Retention)",
        xaxis_title="Feature Weight",
        yaxis_title="",
        xaxis_range=[-max_abs_w * 1.25, max_abs_w * 1.25],
        template="plotly_white",
        height=440,
        margin=dict(l=220, r=45, t=50, b=40),
    )

    rows_data = [
        ("Predicted Attrition Prob.", f"{prob_attrition:.1f}% ({status_text})"),
        ("Actual Outcome", str(df.loc[emp_idx, "Attrition"])),
        ("Department", str(row_raw["Department"].values[0])),
        ("Job Role", str(row_raw["JobRole"].values[0])),
        ("Monthly Income", f"${row_raw['MonthlyIncome'].values[0]:,}"),
        ("OverTime", str(row_raw["OverTime"].values[0])),
        ("Years at Company", f"{row_raw['YearsAtCompany'].values[0]} years"),
        ("Age", str(row_raw["Age"].values[0])),
    ]

    table_rows = []
    for label, val in rows_data:
        val_style = {"padding": "9px 4px", "textAlign": "right", "fontWeight": "600", "fontSize": "13.5px"}
        if label == "Predicted Attrition Prob.":
            val_style["color"] = status_color
        table_rows.append(
            html.Tr(
                style={"borderBottom": "1px solid #EEF2F6"},
                children=[
                    html.Td(label, style={"padding": "9px 4px", "color": "#64748B", "fontSize": "13.5px"}),
                    html.Td(val, style=val_style),
                ],
            )
        )

    profile_table = html.Table(
        style={"width": "100%", "borderCollapse": "collapse"},
        children=[html.Tbody(table_rows)],
    )

    return profile_table, fig_lime


if __name__ == "__main__":
    app.run(debug=True)