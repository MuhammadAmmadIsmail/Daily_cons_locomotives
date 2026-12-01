Railnova - Data Science take-home exercise: daily data consumption
=================================================================

Files
-----
assesment.ipynb        Main notebook: preprocessing, EDA, features, models (LightGBM + LSTM), evaluation,
                       and the prediction function (section 7).
Summary.docx           Short summary (half a page): approach, results, limitations, next steps.
Railnova_Report.docx   Full report with the discussion and figures.
app.py                 Optional demo dashboard (upload a CSV, see predictions). Not needed for the evaluation.
railnova_model.pkl     Final model saved by the notebook, used only by app.py.

How to run
----------
1. Put railnova_conso_2021_2025.csv next to the notebook.
2. pip install pandas numpy matplotlib scikit-learn lightgbm   (torch optional: only for the LSTM comparison)
3. Run the notebook from top to bottom (about 5-7 minutes on a laptop CPU).

Predicting the 2026 file
------------------------
Put the 2026 CSV (same columns, without daily_conso) next to the notebook, set TEST_FILE in section 7 and run that
cell (after running the notebook from the top). Output: predictions_2026.csv with a daily_conso_pred column
(MB per day, one prediction per row, also for locomotives never seen before).

Optional demo
-------------
pip install flask, then: python app.py  and open http://127.0.0.1:5000
