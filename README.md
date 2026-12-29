# Machine Failure Prediction (Predictive Maintenance)

I built a model that reads normal machine sensor values and warns before a machine fails.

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

## Results (test set: 2,000 readings, 68 real failures)
- A model that always says "OK" is 96.6% accurate but catches zero failures. This is why accuracy is the wrong measure here.
- At the default alarm level (0.5), the random forest caught 55 of the 68 failures (81%), with only 2 false alarms.
- With example costs (Rs 50,000 per missed failure, Rs 5,000 per false alarm), choosing the alarm level by cost brought the total down to Rs 580,000, from Rs 660,000 at the default level.
- The most useful inputs were spindle speed, temperature difference and strain. Two of these three are features I created.

## How to run
Open `machine_failure_prediction.ipynb` in Google Colab and choose Runtime > Run all. The data downloads from UCI automatically.

## Tools
Python, pandas, NumPy, Matplotlib, seaborn, scikit-learn

## Limits and next steps
The data is synthetic, so real plant data will be messier. Each row is one moment in time, while a real system would look at trends over hours. Next I want to try XGBoost, explain each alarm with SHAP, and build a small Streamlit app.
