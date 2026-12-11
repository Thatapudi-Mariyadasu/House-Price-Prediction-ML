# House Price Prediction using Machine Learning

Predicts the median house value of a California district using **Linear Regression** and **Random Forest**.

## Dataset
California Housing (scikit-learn): 20,640 districts, 8 features. Target is in units of $100,000 and capped at $500,000.
This is a historical dataset, not current market data.

## Workflow
1. Load data -> 2. EDA -> 3. Train/test split (80/20) -> 4. Train both models -> 5. Evaluate (MAE, RMSE, R2) -> 6. Predict -> 7. Save model

## Results
Fill in the numbers from your own notebook run:

| Model | MAE | RMSE | R2 |
|---|---|---|---|
| Linear Regression | | | |
| Random Forest | | | |

## Run it
```bash
pip install -r requirements.txt
jupyter notebook notebooks/House_Price_Prediction.ipynb   # trains and saves the model
python src/prediction.py                                  # uses the saved model
```

## Structure
```
notebooks/   main notebook
models/      saved model (house_price_model.pkl)
images/      saved plots
src/         prediction script
```

## Tech
Python, NumPy, Pandas, Matplotlib, Seaborn, Scikit-learn, Joblib
"# House-Price-Prediction-ML" 
