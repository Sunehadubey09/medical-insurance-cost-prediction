# Medical Insurance Cost Prediction

Predicting a person's annual medical insurance charges from their profile, comparing 10+ regression models, and serving the recommended model through a simple **Streamlit** app.

**[Try the live app](https://suneha-insurance-cost-predictor.streamlit.app/)**: enter a profile and get a predicted charge instantly.

![Model comparison](model_comparison.png)

## Problem
Insurers need to price policies fairly and anticipate high-cost customers. Can medical charges be predicted from basic information: age, sex, BMI, number of children, smoking status and region?

## Data
1,338 US policyholders (the "Medical Cost Personal Dataset"). [Source: Kaggle](https://www.kaggle.com/datasets/mirichoi0218/insurance). Download `insurance.csv` and place it in this folder to re-run the notebook.

## Approach
1. **EDA:** distributions, correlations and feature-vs-target analysis
2. **Cleaning:** no missing values. 1 duplicate removed. Charge outliers kept, because 98% are real high-cost smokers.
3. **Feature engineering:** an `obese_smoker` flag and a `bmi_smoker` interaction, based on the EDA finding that BMI only raises costs for smokers
4. **Skewness:** tested a log-transformed target. Rejected, because it worsened dollar predictions.
5. **Models:** Linear Regression, Decision Tree, Random Forest, SVR, KNN, Gradient Boosting, AdaBoost, Hist Gradient Boosting, Voting and Stacking ensembles
6. **Evaluation:** MAE, MSE, RMSE, R² and adjusted R² on train and test sets, plus 5-fold cross-validation
7. **Tuning:** GridSearchCV on Gradient Boosting and Random Forest

## Key results
| Model | Test RMSE | Test R² | CV RMSE | Overfitting |
|---|---|---|---|---|
| **Linear Regression + engineered features (recommended)** | **$4,067** | **0.910** | $4,417 | No |
| Stacking Ensemble | $4,203 | 0.904 | $4,409 | No |
| Tuned Gradient Boosting | $4,254 | 0.902 | $4,488 | No |
| Random Forest (default) | $4,721 | 0.879 | $4,862 | Yes |
| Decision Tree (default) | $6,146 | 0.794 | $6,608 | Yes |

- **Smoking is the dominant cost driver**: smokers pay about 3.8× more ($32,050 vs $8,441). Obese smokers pay about twice as much as non-obese smokers.
- **Feature engineering beat model complexity:** one interaction feature lifted Linear Regression from R² 0.81 to 0.91, putting it level with the best ensembles in cross-validation.
- **Recommendation:** Linear Regression with engineered features. It is as accurate as the ensembles, does not overfit, and stakeholders can read its coefficients.

![Actual vs predicted](actual_vs_predicted.png)

## Run the app
**Live:** https://suneha-insurance-cost-predictor.streamlit.app/

Or run it locally:
```bash
pip install -r requirements.txt
streamlit run app.py
```
Enter age, sex, BMI, children, smoker and region to get a predicted annual charge.

## Files
| File | Contents |
|---|---|
| `Medical_Insurance_Cost_Prediction.ipynb` | Full analysis, with outputs |
| `app.py` | Streamlit prediction UI |
| `insurance_model.joblib` | Trained model used by the app |
| `requirements.txt` | Python dependencies |

**Tools:** Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn, Streamlit
