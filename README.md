# Weekly-Restaurant-Food-Sales-Prediction


# Weekly Restaurant Food Sales Prediction

## Project Overview

This project investigates how historical sales, weather 
conditions, and calendar information can be used to predict 
weekly restaurant food sales.

The objective is to compare different machine learning 
models and evaluate whether more complex models provide 
better predictive performance than a simple historical-sales 
baseline.

Accurate demand forecasting could help restaurants improve 
inventory planning, manage ingredient purchases, and reduce 
food waste.

**Tools:** Python, pandas, NumPy, Matplotlib, scikit-learn, 
Jupyter Notebook.

## Dataset

The project uses the YAZ restaurant dataset obtained from 
the DDOP repository.

[Original Dataset](https://github.com/d3group/ddop/tree/master/ddop/datasets/data)

- 765 daily observations
- 7 food categories
- 100 weekly observations after preprocessing
- 84 training weeks and 16 testing weeks

The seven food categories include calamari, fish, shrimp, 
chicken, koefte, lamb, and steak.

The dataset contains historical food sales, weather 
conditions, holidays, and restaurant closure information.

## Methodology

### 1. Data Cleaning and Preprocessing

- Checked missing values, duplicate records, and date 
  consistency.
- Identified and corrected an inconsistent weekday label.
- Converted daily observations into weekly data.
- Removed incomplete weeks.
- Created seasonal and weather-related variables.

### 2. Exploratory Data Analysis (EDA)

Explored the following relationships to better understand 
restaurant sales patterns:

- Sales distributions across food categories.
- Correlations between sales and external factors.
- Seasonal variations in food demand.
- Relationships between sales volume and volatility.
- Historical sales patterns and potential predictive features.

### 3. Feature Engineering

Compared different lag periods and rolling-average windows 
to identify useful historical predictors.

The eight-week rolling average achieved the lowest average 
WAPE among the tested historical forecasting candidates 
during the exploratory training-period comparison.

The final candidate features include:

| Feature | Purpose |
|---|---|
| 2-week sales lag | Capture recent historical demand |
| 8-week rolling average | Capture historical sales levels |
| 4-week rolling standard deviation | Capture short-term volatility |
| 8-week rolling standard deviation | Capture longer-term volatility |
| Average temperature | Represent weather conditions |
| Number of rainy days | Represent rainfall frequency |
| Number of holidays | Capture holiday effects |
| Seasonal indicators | Capture seasonal differences |

Historical rolling features were shifted to avoid using 
sales from the target week.

### 4. Model Development

Four regression approaches were implemented and compared:

- Linear Regression
- Forward Stepwise Regression
- Ridge Regression
- Random Forest Regression

A naive forecasting baseline, which predicts weekly sales 
using the previous week's actual sales, was included for 
performance comparison.

### 5. Model Validation

To preserve the chronological structure of the data:

- 84 weeks were used for training.
- 16 subsequent weeks were used for testing.
- Five-fold Time Series Cross-Validation was applied.
- Each validation window contained four weeks.
- Hyperparameter tuning was performed using GridSearchCV 
  for Ridge Regression and Random Forest.

Model performance was evaluated using:

- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- Weighted Absolute Percentage Error (WAPE)

The reported overall metrics are the arithmetic averages 
of the seven food-specific metrics.

## Results

### Overall Model Performance

| Model | Average MSE | Average RMSE | Average WAPE |
|---|---:|---:|---:|
| **Linear Regression** | **473.43** | **19.48** | **15.26%** |
| Forward Stepwise Regression | 598.66 | 21.71 | 17.57% |
| Ridge Regression | 575.81 | 21.40 | 17.13% |
| Random Forest | 580.34 | 21.24 | 16.94% |
| Naive Baseline | 548.09 | 21.35 | 17.90% |

Linear Regression achieved the best overall performance 
across all three test evaluation metrics.

Compared with the naive baseline, Linear Regression achieved:

- Approximately 13.62% reduction in average MSE.
- Approximately 14.71% reduction in average WAPE.
- A reduction in average WAPE from 17.90% to 15.26%.

### Prediction Performance by Food Category

Test WAPE (%):

| Food | Linear | Forward | Ridge | Random Forest |
|---|---:|---:|---:|---:|
| Calamari | **19.28** | 30.29 | 25.03 | 24.33 |
| Fish | **21.22** | 22.02 | 22.37 | 22.63 |
| Shrimp | 18.75 | 16.34 | 18.75 | **16.08** |
| Chicken | **11.32** | 13.31 | 13.07 | 13.15 |
| Koefte | 14.67 | 16.46 | **14.41** | 16.88 |
| Lamb | 9.56 | **9.47** | 10.45 | 9.64 |
| Steak | **12.05** | 15.12 | 15.85 | 15.87 |

Bold values indicate the lowest WAPE among the four 
regression models for each food category.

## Key Findings

### Model Complexity Does Not Guarantee Better Performance

Linear Regression outperformed Ridge Regression and Random 
Forest on the final test dataset.

One possible explanation is the relatively small training 
dataset, which may limit the advantages of more complex 
models. However, further experiments would be required 
to establish the underlying reason.

### Different Food Categories Benefit from Different Models

Although Linear Regression achieved the best overall 
performance, other models performed better for certain 
food categories.

Random Forest achieved the lowest WAPE for shrimp, while 
Ridge Regression performed best for koefte and Forward 
Stepwise Regression performed best for lamb.

This suggests that the most suitable forecasting model 
may depend on the characteristics of individual products.

### Sales Volume and Prediction Error

Food categories with higher sales volumes generally 
experienced larger absolute prediction errors but lower 
relative prediction errors.

For example, Linear Regression achieved a WAPE of 9.56% 
for lamb, compared with 21.22% for fish.

This highlights the importance of considering relative 
evaluation metrics such as WAPE when comparing products 
with different sales volumes.

### Cross-Validation and Test Performance

Forward Stepwise Regression achieved the lowest average 
cross-validation MSE, while Linear Regression achieved 
the lowest average test MSE.

This demonstrates the importance of evaluating models on 
a separate chronological test dataset rather than relying 
solely on cross-validation results.

## Limitations and Future Improvements

- The relatively small dataset may limit the generalizability 
  of the results.
- Observed weather conditions from the target week are used 
  in the current evaluation. Real-world advance forecasting 
  would require weather forecasts available at prediction time.
- Historical sales features are updated using actual sales 
  from preceding weeks. Therefore, the evaluation represents 
  rolling weekly predictions rather than forecasting all 
  16 test weeks in advance.
- Restaurant closure information could be incorporated into 
  future models.
- Additional variables, such as promotions and pricing, 
  could potentially improve prediction performance.
- Further rolling-origin validation could help evaluate 
  model robustness.
- The eight-week rolling-average baseline should also be 
  evaluated on the same held-out test period.

## Repository Structure

| File | Description |
|---|---|
| [Data cleaning.ipynb](Data%20cleaning.ipynb) | Data cleaning, EDA, and feature engineering |
| [Model.ipynb](Model.ipynb) | Model training, validation, and evaluation |
| [yaz_dataset.csv](yaz_dataset.csv) | Original daily dataset |
| [model_data.csv](model_data.csv) | Processed weekly dataset |

## How to Run

Install the required libraries:

```bash
pip install pandas numpy matplotlib scikit-learn statsmodels jupyter
```

1. Open Data cleaning.ipynb and run all cells to generate 
   the processed dataset.
2. Open Model.ipynb and run all cells to train and evaluate 
   the models.

The processed dataset is also included in the repository, 
allowing the modeling notebook to be executed directly.

## Conclusion

This project demonstrates an end-to-end machine learning 
workflow for restaurant demand forecasting, from raw data 
preprocessing and feature engineering to model validation 
and performance evaluation.

The results highlight the importance of selecting models 
based on empirical evidence rather than complexity alone, 
while considering the practical requirements and limitations 
of real-world forecasting applications.
