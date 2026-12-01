"""Optional demo: upload a CSV, get daily_conso predictions and a small dashboard.

Run:   python app.py      then open http://127.0.0.1:5000
Needs: railnova_model.pkl (created by the last cells of assesment.ipynb), flask, pandas, numpy, matplotlib, lightgbm.
The official deliverable is predict() in the notebook; this app uses the same model and the same feature code.
"""
import base64
import io
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from flask import Flask, render_template_string, request, send_file

with open("railnova_model.pkl", "rb") as f:
    BUNDLE = pickle.load(f)
MODEL, HIST, LAST_SEEN, FEATURES = BUNDLE["model"], BUNDLE["history"], BUNDLE["last_seen"], BUNDLE["features"]
REQUIRED = ["asset_name", "asset_class", "company", "railster_type", "date", "pct_on", "pct_on_active"]

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 300 * 1024 * 1024      # 300 MB
LAST_RESULT = {}                                          # last predictions, for the download button


# ----------------------------------------------------------------------- same logic as the notebook
def add_days_since(data, last_seen=None):
    d = data.sort_values(["asset_name", "date"])
    prev = d.groupby("asset_name").date.shift()
    if last_seen is not None:
        prev = prev.fillna(d.asset_name.map(last_seen))
    return (d.date - prev).dt.days.clip(upper=60).reindex(data.index)


def make_features(data, hist):
    out = (data.merge(hist["loco"], on="asset_name", how="left")
               .merge(hist["class"], on=["asset_class", "railster_type"], how="left")
               .merge(hist["company"], on=["company", "railster_type"], how="left")
               .merge(hist["type"], on="railster_type", how="left"))
    out["type_median"] = out.type_median.fillna(hist["type"].median())
    out["class_median"] = out.class_median.fillna(out.type_median)
    out["company_median"] = out.company_median.fillna(out.type_median)
    out["is_new_loco"] = out.loco_median.isna().astype(int)
    out["loco_median"] = out.loco_median.fillna(out.class_median)
    out["loco_q90"] = out.loco_q90.fillna(out.class_median * 2)
    out["loco_recent_median"] = out.loco_recent_median.fillna(out.loco_median)
    out["loco_mb_per_hour"] = out.loco_mb_per_hour.fillna(out.class_mb_per_hour).fillna(hist["rate"])
    out["pct_on_vs_usual"] = out.pct_on / out.loco_pct_on.fillna(hist["pct_on"]).clip(lower=0.01)
    out["pct_inactive"] = out.pct_on - out.pct_on_active
    out["is_railster2"] = (out.railster_type == "railster 2").astype(int)
    out["day_of_week"] = out.date.dt.dayofweek
    out["month"] = out.date.dt.month
    out["is_month_end"] = out.date.dt.is_month_end.astype(int)
    return out


def predict_frame(new):
    new = new.copy()
    new["date"] = pd.to_datetime(new["date"])
    new["pct_on"] = new["pct_on"].clip(0, 1)
    new["pct_on_active"] = np.minimum(new["pct_on_active"].clip(0, 1), new["pct_on"])
    new["days_since_prev"] = add_days_since(new, LAST_SEEN)
    feats = make_features(new, HIST)
    return MODEL.predict(feats[FEATURES]).clip(0), feats["is_new_loco"].to_numpy()


# ----------------------------------------------------------------------- dashboard helpers
def chart(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def build_dashboard(df):
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"])
    d["month"] = d.date.dt.to_period("M").astype(str)

    kpis = {"Rows": f"{len(d):,}", "Locomotives": f"{d.asset_name.nunique():,}",
            "New locomotives (no history)": f"{d.loc[d.is_new_loco == 1, 'asset_name'].nunique():,}",
            "Total predicted data": f"{d.daily_conso_pred.sum() / 1024:,.1f} GB",
            "Period": f"{d.date.min().date()} to {d.date.max().date()}"}

    metrics = None
    if "daily_conso" in d.columns:                        # if the true values are present, show the accuracy
        y, p = d.daily_conso.to_numpy(), d.daily_conso_pred.to_numpy()
        m = d.groupby(["asset_name", "month"])[["daily_conso", "daily_conso_pred"]].sum()
        metrics = {"MAE (MB)": f"{np.mean(np.abs(y - p)):.2f}",
                   "Asymmetric cost (3 x missing + excess)": f"{np.mean(3 * np.clip(y - p, 0, None) + np.clip(p - y, 0, None)):.2f}",
                   "Days under-predicted": f"{np.mean(p < y):.0%}",
                   "Locomotive-months under-predicted": f"{np.mean(m.daily_conso_pred < m.daily_conso):.0%}"}

    # Suggested monthly SIM limit = predicted (safe, alpha 0.8) monthly total per locomotive
    monthly = (d.groupby(["asset_name", "month"]).agg(railster=("railster_type", "first"), days=("date", "size"),
                                                       predicted_MB=("daily_conso_pred", "sum")).reset_index())
    top = monthly.sort_values("predicted_MB", ascending=False).head(15)
    top["predicted_MB"] = top.predicted_MB.round(0).astype(int)

    fig, ax = plt.subplots(figsize=(8, 3.2))
    daily = d.groupby("date").daily_conso_pred.sum() / 1024
    ax.plot(daily.index, daily.values, lw=1, label="predicted (safe)")
    if "daily_conso" in d.columns:
        ax.plot(daily.index, d.groupby("date").daily_conso.sum() / 1024, lw=1, color="black", alpha=0.6, label="actual")
    ax.legend()
    ax.xaxis.set_major_formatter(matplotlib.dates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
    ax.set_title("Fleet consumption per day (GB)")
    chart_daily = chart(fig)

    fig, ax = plt.subplots(figsize=(5, 3.2))
    dev = d.groupby("railster_type").daily_conso_pred.median()
    ax.bar(dev.index, dev.values, color=["tab:blue", "tab:green", "tab:orange"][:len(dev)])
    ax.set_title("Median predicted MB per day, by device")
    chart_device = chart(fig)

    return kpis, metrics, top.to_dict("records"), chart_daily, chart_device


# ----------------------------------------------------------------------- pages
PAGE = """
<!doctype html><html><head><meta charset="utf-8"><title>Railnova consumption forecast</title>
<style>
 body{font-family:Arial,sans-serif;margin:0;background:#f4f6f9;color:#1f2937}
 header{background:#1F3864;color:white;padding:18px 32px} header h1{margin:0;font-size:22px} header p{margin:4px 0 0;opacity:.8}
 main{padding:24px 32px;max-width:1150px} .card{background:white;border-radius:8px;padding:18px;margin-bottom:18px;box-shadow:0 1px 3px #0002}
 .kpis{display:flex;flex-wrap:wrap;gap:12px} .kpi{flex:1;min-width:170px;background:#eef3fb;border-radius:6px;padding:12px}
 .kpi b{display:block;font-size:20px;color:#1F3864} .kpi span{font-size:12px;color:#555}
 .row{display:flex;flex-wrap:wrap;gap:18px} .row .card{flex:1;min-width:320px} img{max-width:100%}
 table{border-collapse:collapse;width:100%;font-size:13px} th,td{border-bottom:1px solid #e5e7eb;padding:6px 8px;text-align:left} th{background:#eef3fb}
 .btn{background:#1F3864;color:white;border:none;padding:9px 16px;border-radius:5px;cursor:pointer;text-decoration:none;font-size:14px}
 .note{font-size:12px;color:#666} .err{color:#b91c1c;font-weight:bold}
</style></head><body>
<header><h1>Railnova - daily data consumption forecast</h1>
<p>Upload a CSV with the columns of the exercise (daily_conso not needed). Model: LightGBM, quantile 0.8 ("safe" prediction).</p></header>
<main>
 <div class="card"><form method="post" action="/predict" enctype="multipart/form-data">
  <input type="file" name="file" accept=".csv" required> <button class="btn" type="submit">Predict</button>
  <p class="note">Required columns: {{ required }}. Runs locally only - no data leaves this computer.</p>
  {% if error %}<p class="err">{{ error }}</p>{% endif %}
 </form></div>
 {% if kpis %}
 <div class="card"><div class="kpis">{% for k, v in kpis.items() %}<div class="kpi"><b>{{ v }}</b><span>{{ k }}</span></div>{% endfor %}</div>
  <p><a class="btn" href="/download">Download predictions (CSV)</a></p></div>
 {% if metrics %}<div class="card"><h3>Accuracy (the file contained daily_conso)</h3>
  <p class="note">The model was trained on 2021-2025: accuracy on those years is optimistic. The honest test result is in the notebook (section 6).</p><div class="kpis">
  {% for k, v in metrics.items() %}<div class="kpi"><b>{{ v }}</b><span>{{ k }}</span></div>{% endfor %}</div></div>{% endif %}
 <div class="row"><div class="card"><img src="data:image/png;base64,{{ chart_daily }}"></div>
  <div class="card"><img src="data:image/png;base64,{{ chart_device }}"></div></div>
 <div class="card"><h3>Highest suggested monthly SIM limits (sum of safe daily predictions)</h3>
  <table><tr><th>Locomotive</th><th>Month</th><th>Device</th><th>Days</th><th>Suggested limit (MB)</th></tr>
  {% for r in top %}<tr><td>{{ r.asset_name }}</td><td>{{ r.month }}</td><td>{{ r.railster }}</td><td>{{ r.days }}</td><td>{{ r.predicted_MB }}</td></tr>{% endfor %}
  </table></div>
 {% endif %}
</main></body></html>
"""


@app.route("/")
def index():
    return render_template_string(PAGE, required=", ".join(REQUIRED), kpis=None, error=None)


@app.route("/predict", methods=["POST"])
def predict_route():
    try:
        data = pd.read_csv(request.files["file"])
        missing = [c for c in REQUIRED if c not in data.columns]
        if missing:
            raise ValueError(f"Missing columns: {', '.join(missing)}")
        data["daily_conso_pred"], data["is_new_loco"] = predict_frame(data)
    except Exception as e:                                # show the problem on the page instead of crashing
        return render_template_string(PAGE, required=", ".join(REQUIRED), kpis=None, error=str(e))
    LAST_RESULT["csv"] = data.drop(columns="is_new_loco").to_csv(index=False).encode()
    kpis, metrics, top, chart_daily, chart_device = build_dashboard(data)
    return render_template_string(PAGE, required=", ".join(REQUIRED), kpis=kpis, metrics=metrics, top=top,
                                  chart_daily=chart_daily, chart_device=chart_device, error=None)


@app.route("/download")
def download():
    if "csv" not in LAST_RESULT:
        return "No predictions yet - upload a file first.", 400
    return send_file(io.BytesIO(LAST_RESULT["csv"]), mimetype="text/csv", as_attachment=True, download_name="predictions.csv")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
