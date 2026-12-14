# Food Delivery Time Prediction System

Predicts food delivery time in minutes using distance, preparation time, traffic, weather and time of day.

## Tools
Python, pandas, matplotlib, scikit-learn (Linear Regression), Flask, Streamlit

## Workflow
Dataset → Cleaning and EDA → Model training → Flask API → Streamlit dashboard

## Files
| File | Purpose |
|---|---|
| `project.py` | Cleans data, saves charts, trains and evaluates the model |
| `api.py` | Prediction API |
| `dashboard.py` | Input form and analytics charts |
| `project.csv` | Dataset |
| `clean_data.csv` | Cleaned dataset |
| `model.joblib` | Trained model |
| `evaluation.txt` | MAE and R² scores |
| `requirements.txt` | Required libraries |

## How to run
    python -m pip install -r requirements.txt
    python project.py
    python api.py

In a second terminal:

    python -m streamlit run dashboard.py

## Dataset
The dataset is synthetic: 100 AI-generated sample orders, not real delivery records.

## Exploratory data analysis
- Duplicate orders and rows without a delivery time are removed.
- Delivery time rises with distance (correlation 0.81).
- Average time by traffic: Low 53.4, Medium 65.5, High 66.8 minutes.
- Snowy weather is slowest (85.2 minutes) and Clear is fastest (56.9).
- Evening has the most orders (34).
- Afternoon has the highest average time (70.5), but the sample data was generated with no time-of-day effect, so this is chance.

## Model training
- Inputs: distance, preparation time, weather, traffic and time of day.
- Data is split 80% for training and 20% for testing.
- Missing inputs are filled with the training median or most common value.
- Text values are converted to 0/1 columns.
- A Linear Regression model is trained and saved as `model.joblib`.

## Results
On the sample data: MAE 3.41 minutes, R² 0.932. Because the data is synthetic, these scores do not show real-world accuracy.

## Limitations
- Small, synthetic dataset
- No live traffic or weather data
- The API does not validate its input
- Only one model (Linear Regression) is used

## Future improvements
- Train on real delivery data
- Compare other regression models
- Add input validation
