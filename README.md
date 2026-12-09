# Predicting Short-Term Options Trading Profitability

CS 210: Data Management for Data Science

Madison Detrick (md1999), Siya Patel (svp117), Shreya Shah (srs462)

## Project Overview

The purpose of this project is to predict whether purchasing an American-style call or put option and holding it for three trading days will result in a positive return.

We use historical options data, stock prices, implied volatility, Greeks, liquidity measures, and market indicators to train and evaluate machine learning models.

Our final prediction dataset contains 1,312,647 eligible trading windows, of which approximately 23.12% are profitable. Due to this class imbalance, we focus on precision and recall while also evaluating accuracy, F1-score, ROC-AUC, and PR-AUC.

## 1. Open the Project in VS Code

1. Download and extract the submitted ZIP file.
2. Open Visual Studio Code.
3. Select File > Open Folder.
4. Open the integrated terminal by selecting Terminal > New Terminal.

All commands in this README should be executed from the root directory of the project.

## 2. Install Dependencies

Python 3.9.6 was used to generate the final reported model results. Python 3.13 was also used during development. To reproduce the reported results, use Python 3.9.6 and the exact dependency versions specified below.

Make sure Conda and the VS Code Python extension are installed.

Open a new terminal. If an existing Python virtual environment is active, deactivate it before creating and activating the Conda environment.

Create a Conda environment:


conda create -n cs210-reproduce python=3.9.6 -y

Activate the environment:


conda activate cs210-reproduce


Verify the Python version:


python --version


The expected output is:


Python 3.9.6


Do not activate a separate `.venv` while using the Conda environment.

If the terminal displays a different Python version, verify the Conda environment directly:


conda run -n cs210-reproduce python --version


If necessary, select the Conda environment as the Python interpreter in VS Code using the Command Palette and selecting Python: Select Interpreter. Select the `cs210-reproduce` environment.

Install the exact dependencies used to generate the reported model results by running the following command in the terminal:


python -m pip install contourpy==1.3.0 cycler==0.12.1 et_xmlfile==2.0.0 fonttools==4.60.2 importlib_resources==6.5.2 joblib==1.5.3 kiwisolver==1.4.7 lightgbm==4.6.0 matplotlib==3.9.4 numpy==2.0.2 openpyxl==3.1.5 packaging==26.3 pandas==2.3.3 pillow==11.3.0 psycopg==3.2.13 psycopg-binary==3.2.13 pyparsing==3.3.3 python-dateutil==3.0.0 python-dotenv==1.2.1 pytz==2026.6 scikit-learn==1.6.1 scipy==1.13.1 seaborn==0.13.2 six==1.17.0 SQLAlchemy==2.0.59 threadpoolctl==3.7.0 typing_extensions==4.16.0 tzdata==2026.6 xlrd==2.0.2 zipp==3.23.1


Verify that there are no dependency conflicts:


python -m pip check


Verify the installed dependency versions:


python -m pip freeze


The primary modeling dependencies are:

| Dependency | Version |
|---|---|
| Python | 3.9.6 |
| scikit-learn | 1.6.1 |
| NumPy | 2.0.2 |
| Pandas | 2.3.3 |
| SciPy | 1.13.1 |
| LightGBM | 4.6.0 |
| Joblib | 1.5.3 |
| Threadpoolctl | 3.7.0 |

The general `requirements.txt` file is included for reference. When reproducing the final reported results, use the installation command above instead of installing or upgrading packages through `requirements.txt`.

Differences in Python versions, dependency versions, hardware, and numerical libraries may affect model predictions and evaluation metrics.

Whenever a new terminal is opened, activate the environment before running any project programs:

conda activate cs210-reproduce


## 3. Database Access and Environment Setup

Our project uses a PostgreSQL database hosted on Neon. The database has already been populated with the cleaned datasets, calculated financial features, and profitability labels.

The database connection URL is provided privately through the project submission. No separate Neon account or database needs to be created.

Make sure the provided `.env` file is located in the root directory of the project.

If the `.env` file needs to be created manually, create a file named `.env` containing:


DATABASE_URL="+psycopg://neondb_owner:npg_KhPUuWlb9q7R@ep-shiny-hill-bb5weq8v.c-15.us-east-1.aws.neon.tech/neondb?sslmode=require&channel_binding=require"


Replace the placeholder with the database connection URL provided privately through the project submission.

The project structure should look similar to the following:


project/
├── .env
├── .gitignore
├── README.md
├── requirements.txt
├── data_cleaning/
├── database/
└── modeling/


The `.env` file is used to securely establish the database connection and should not be uploaded to GitHub or shared publicly.

## 4. Database Schema

The PostgreSQL database contains eight tables:

| Table | Description |
|---|---|
| `companies` | Information about the eight selected companies. |
| `option_contracts` | Option identifiers, strike prices, expiration dates, and option types. |
| `option_observations` | Historical option prices, quotes, and trading activity. |
| `stock_observations` | Historical underlying stock data. |
| `market_indicators` | VIX, EPU, GPR, and Treasury yields. |
| `dividends` | Historical dividend payments. |
| `option_features` | Calculated financial features, including implied volatility and Greeks. |
| `prediction_dataset` | Three-trading-day windows, returns, and profitability labels. |

The complete database schema is located in:


database/schema.sql


The schema defines the tables, primary keys, foreign keys, data types, and constraints used throughout the project.

Since the database is already populated, the schema creation, data cleaning, importing, feature generation, and profitability integration programs do not need to be executed.

These programs are included to demonstrate how the database and prediction dataset were originally constructed.

## 5. Test the Database Connection

Run the following command to confirm that the database connection is working:


python database/test_connection.py

If the connection fails, verify that the `.env` file is located in the project root and contains the correct database connection URL.

## 6. Validate the Database

Run the following program to inspect the database schema:


python database/verify_schema.py

Run the database validation program:

python database/validate_database.py


The completed database contains the following record counts:

| Table | Records |
|---|---:|
| `companies` | 8 |
| `option_contracts` | 55,256 |
| `option_observations` | 1,474,464 |
| `stock_observations` | 512 |
| `market_indicators` | 64 |
| `dividends` | 30 |
| `option_features` | 1,474,310 |
| `prediction_dataset` | 1,312,647 |

The database validation program checks record counts, relationships between tables, missing values, and data integrity.

To validate the calculated financial features, run:


python database/feature_engineering/validate_features.py


The feature engineering folder contains the American-option pricing model and the calculations used to generate implied volatility, Greeks, moneyness, and other financial predictors.

## 7. Validate the Modeling Dataset

Before training the machine learning models, run:


python modeling/01_validate_dataset.py


This program retrieves the modeling dataset from Neon using the SQL query located in:


database/feature_engineering/sql/modeling_dataset.sql


The program checks the dataset for missing values, duplicate observations, class imbalance, invalid values, and potential data leakage.

A local copy of the modeling dataset is cached so that subsequent programs do not need to repeatedly retrieve the same data from Neon.

## 8. Run the Machine Learning Programs

The following programs can be executed in numerical order to reproduce the model development and evaluation process.

### Logistic Regression and Random Forest


python modeling/02_train_models.py


Trains and tunes the initial logistic regression and random forest models.

### Model Evaluation


python modeling/03_evaluate_models.py


Evaluates the initial models using accuracy, precision, recall, F1-score, ROC-AUC, PR-AUC, and confusion matrices.

### Feature Importance


python modeling/04_feature_importance.py


Analyzes the importance of the financial and market variables used by the models.

### Variable Selection


python modeling/05_try_variables.py --feature-sets --ablate --thresholds --beat-baseline


Tests different combinations of variables, feature groups, and classification thresholds to determine whether they improve model performance.

### Gradient Boosting


python modeling/06_gradient_boosting.py


Trains and evaluates the original gradient boosting model.

### Final Model Selection


python modeling/07_ensemble_learning.py


Compares gradient boosting models, LightGBM, weighted ensembles, and different classification thresholds for calls and puts.

Although ensemble combinations were evaluated, the final selected model was a histogram-based gradient boosting classifier with separate classification thresholds for calls and puts.

Individual modeling programs may take several minutes or longer to complete depending on the computer's processing power, available memory, and database connection.

## 9. Run Only the Final Model

To reproduce the final model without repeating the earlier model experiments, complete the dependency installation and database connection steps, then run:


conda activate cs210-reproduce


Verify that the correct Python version is being used:


python --version


Run the following two commands separately:


python modeling/01_validate_dataset.py



python modeling/07_ensemble_learning.py


The final model selection program trains its own models and does not require the previously trained logistic regression or random forest models.

## 10. Results

Model evaluation results, comparisons, and visualizations are saved in:


modeling/outputs/


Trained machine learning models are saved in:


modeling/models/


The final selected model achieved the following results:

| Metric | Result |
|---|---:|
| Accuracy | 77.81% |
| Precision | 56.98% |
| Recall | 25.63% |
| F1-score | 0.3536 |
| ROC-AUC | 0.7190 |
| PR-AUC (Average Precision) | 0.4127 |

Predicting every observation as unprofitable produces a baseline test accuracy of approximately 76.32%. Therefore, accuracy alone is not sufficient to evaluate the performance of our models.

We selected our final model because it provided a better balance between identifying profitable options and limiting incorrect profitable predictions.

Previously generated results are included in the project submission for reference.

## 11. Optional Profitability Analysis

The profitability calculations and labels are already stored in the database. However, the original profitability analysis can be reproduced using:


python database/generate_profitability_dataset.py
python database/validate_profitability.py
python database/exploratory_analysis.py


These programs generate the profitability dataset, validate the calculations, and produce descriptive statistics and visualizations.

This step is optional and is not required to run the machine learning models.

## 12. Project Organization

| Directory | Purpose |
|---|---|
| `data_cleaning/` | Cleaning and validation of the original datasets. |
| `database/` | Database creation, importing, validation, and profitability calculations. |
| `database/feature_engineering/` | American-option pricing and financial feature calculations. |
| `database/analysis_results/` | Profitability analysis results and visualizations. |
| `modeling/` | Machine learning training, experimentation, and evaluation. |
| `modeling/outputs/` | Model performance results and visualizations. |

## 13. Project Contributions

- Shreya Shah: Database management, data cleaning, schema design, data importing, and database validation.
- Madison Detrick: Financial engineering, profitability calculations, prediction dataset integration, and model improvements.
- Siya Patel: Machine learning, model evaluation, hyperparameter tuning, and feature importance analysis.
