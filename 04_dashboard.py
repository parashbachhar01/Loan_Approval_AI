"""Generate an interactive Plotly loan dashboard."""
import pandas as pd
import plotly.express as px
from plotly.subplots import make_subplots

df = pd.read_csv("loan_data_clean.csv")
df["decision"] = df["approved"].map({0: "Rejected", 1: "Approved"})

fig1 = px.scatter(df, x="credit_score", y="income", color="decision",
                  hover_data=["age", "loan_amount"], title="Credit score vs income")
fig2 = px.histogram(df, x="credit_score", color="decision", barmode="overlay",
                    title="Credit score distribution by decision")
fig3 = px.box(df, x="decision", y="loan_ratio", color="decision",
              title="Loan size relative to income (outliers visible)")
corr = df.drop(columns="decision").corr().round(2)
fig4 = px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r",
                 zmin=-1, zmax=1, title="Correlation")

dash = make_subplots(rows=2, cols=2, subplot_titles=[
    "Credit score vs income", "Credit score distribution",
    "Loan ratio by decision", "Correlation"])
for t in fig1.data: dash.add_trace(t, row=1, col=1)
for t in fig2.data: t.showlegend = False; dash.add_trace(t, row=1, col=2)
for t in fig3.data: t.showlegend = False; dash.add_trace(t, row=2, col=1)
for t in fig4.data: dash.add_trace(t, row=2, col=2)
dash.update_layout(height=800, title_text="Loan Data Dashboard", barmode="overlay")
dash.write_html("dashboard.html")
print("Saved dashboard.html")
