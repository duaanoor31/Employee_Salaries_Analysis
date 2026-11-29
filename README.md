# Employee Salary Analysis dashboard

This Streamlit app analyzes the employee salary dataset and estimates an employee's `Base_Salary` with the Linear Regression pipeline used in `Employee_Salaries_Analysis.ipynb`.

## Start the dashboard

```powershell
pip install -r requirements.txt
streamlit run app.py
```

The app uses the file uploaded in the sidebar if provided, then looks for `Employee_Salaries.csv` beside `app.py` or at `/content/Employee_Salaries.csv` (for Colab). If neither is available, it loads the official Montgomery County 2022 salary dataset from the [Open Data Portal](https://data.montgomerycountymd.gov/Human-Resources/Employee-Salaries-2022/njz9-yp4y). The CSV is excluded from this repository; the deployed app can still load the public source automatically. The model trains from the active dataset when it changes.

## Deploy on Streamlit Community Cloud

1. Push this project to a GitHub repository.
2. Sign in at [Streamlit Community Cloud](https://share.streamlit.io/) with GitHub and authorize access to the repository.
3. Create an app using this repository, its default branch (`main` or `master`), and `app.py` as the entrypoint.
4. In **Advanced settings**, choose Python 3.12, then deploy.

The app fetches the public dataset when no CSV is uploaded or stored beside the app, so the salary CSV does not need to be committed to GitHub.

For a private GitHub repository, authorize Streamlit Community Cloud to access private repositories; the deploying GitHub account must have admin access to the repository.

## Required CSV columns

| Column | Use |
| --- | --- |
| `Department` | Prediction input |
| `Department_Name` | Prediction input |
| `Division` | Prediction input |
| `Gender` | Prediction input |
| `Grade` | Prediction input |
| `Overtime_Pay` | Prediction input |
| `Longevity_Pay` | Prediction input |
| `Base_Salary` | Training target |

The dashboard has three views: dataset overview and holdout metrics, an interactive salary estimate form, and the fitted Linear Regression coefficients. It uses an 80/20 train/test split with `random_state=42`, median imputation and scaling for numeric fields, and one-hot encoding for categorical fields.

The notebook's saved benchmark for Linear Regression was MAE **$7,762.58**, RMSE **$11,156.68**, and R² **0.8707**. Dashboard metrics are recalculated from the active dataset (uploaded, local, or public) and may differ.
# Employee_Salaries_Analysis
# Employee_Salaries_Analysis
# Employee_Salaries_Analysis
# Employee_Salaries_Analysis
