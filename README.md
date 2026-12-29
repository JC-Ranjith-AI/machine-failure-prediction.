# Machine Failure Prediction (Predictive Maintenance)

I built a model that reads normal machine sensor values and warns before a machine fails. I also made a small web app where you can move sliders and see the failure risk, with the reasons behind it.

## Why I built it
In a factory, a sudden breakdown stops the line and costs much more than a planned repair. If maintenance gets a warning early, they can fix the machine during a planned stop. I study manufacturing, so I wanted to use that knowledge in a data science project.

## Data
I used the [AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601) from UCI (CC BY 4.0). It has 10,000 readings from a milling machine: product type, air and process temperature, spindle speed, torque and tool wear. Only about 3 in every 100 readings are failures.

## What I did
1. Looked at the data with charts: failure types, failure rate by product type, and how sensor values differ before a failure.
2. Added three features from mechanical engineering:
   - temperature difference (process minus air), because a small gap means heat can't escape
   - power (torque x spindle speed), because too little or too much power hurts the machine
   - strain (tool wear x torque), because a worn tool under heavy load breaks
3. Split the data 80/20 for training and testing, keeping the same failure rate in both. I removed the failure type columns, since those are only known after a failure.
4. Trained a baseline (always says "OK"), logistic regression and a random forest. I used class weights so the models don't ignore the rare failures.
5. Judged the models on recall and precision, not accuracy.
6. Picked the alarm level by cost, using training data only, then checked it once on the test set.
7. Checked which inputs matter most, and compared the model with and without my new features.
8. Trained XGBoost and compared it with the random forest. I picked the alarm level for each model and chose the better model on training data only, so the test set stayed untouched.
9. Used SHAP to explain each prediction: which readings pushed the risk up and which pushed it down.
10. Built a Streamlit app with sliders for the sensor values. It shows the risk, ALARM or OK, and a SHAP chart for that reading.

## Results (test set: 2,000 readings, 68 real failures)
- A model that always says "OK" is 96.6% accurate but catches zero failures. This is why accuracy is the wrong measure here.
- At the default alarm level (0.5), the random forest caught 55 of the 68 failures (81%), with only 2 false alarms.
- With example costs (Rs 50,000 per missed failure, Rs 5,000 per false alarm), I picked an alarm level of 0.35 by cost. There the random forest caught 57 of the 68 failures (84%) with 6 false alarms (90% of alarms were real), and the total cost went down to Rs 580,000, from Rs 660,000 at the default level.
- The most useful inputs were spindle speed, temperature difference and strain. Two of these three are features I created.

**Random forest vs XGBoost** (from Step 11 of the notebook, at each model's cost-based alarm level)

| | Random forest | XGBoost |
|---|---|---|
| Average precision (PR-AUC) | 0.878 | 0.889 |
| Cost-based alarm level | 0.35 | 0.54 |
| Failures caught (of 68) | 57 | 57 |
| False alarms | 6 | 12 |
| Total cost (Rs) | 580,000 | 610,000 |

- XGBoost ranked the readings slightly better overall (higher average precision), but at the alarm level picked by cost it raised twice as many false alarms for the same 57 catches. Using training data only, I chose the random forest, and the test set agreed with that choice.
- Top 3 inputs by SHAP (XGBoost): tool wear, spindle speed and power. The random forest relied most on spindle speed, temperature difference and strain. Both lists include spindle speed, and both give a big role to tool wear and load.

## How to run
**Notebook:** open `machine_failure_prediction_v2.ipynb` in Google Colab and choose Runtime > Run all. The data downloads from UCI automatically.

**App:** on your own computer, put `app.py` and `requirements.txt` in one folder and run:
```
pip install -r requirements.txt
streamlit run app.py
```
A browser tab opens. The app trains its own copy of the model the first time it starts, which takes a few seconds.

## Files
- `machine_failure_prediction_v2.ipynb`: the full project, including XGBoost and SHAP
- `machine_failure_prediction.ipynb`: my first version (random forest only)
- `app.py`: the Streamlit app
- `requirements.txt`: the libraries the app needs

## Tools
Python, pandas, NumPy, Matplotlib, seaborn, scikit-learn, XGBoost, SHAP, Streamlit

## Limits and next steps
The data is synthetic, so real plant data will be messier. Each row is one moment in time, while a real system would look at trends over hours. The costs are example numbers; with real costs from a plant, the alarm level would change. Next I want to put the app online so anyone can try it.
