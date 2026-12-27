# Customer Churn Prediction & Retention Intelligence

An end-to-end data science project that predicts which telecom customers are likely to cancel, explains why,
and recommends how to keep them.

**Live demo:** https://churn-prediction-retention-sn68uvonrmivs4ymxu9qqw.streamlit.app/

![App screenshot](reports/app_screenshot(1).png)

## Business questions

1. Which customers are likely to churn?
2. Which customers are at highest risk?
3. What factors drive churn?
4. What should the company do the retian them?

## Data

[Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (Kaggle):
7,043 customers, 21 column, overall churn rate 26.5%.
The data file is not included in this repo; download it and place it in 'data/'.

## Approach

1. **Cleaning:** 'TotalCharges' was stored as text; 11 blank values belonged to customers with tenure = 0 (no bill yet),
   so they were set to 0 rather than imputed with an average.
2. **EDA:** churn rate compared across categories and tenure groups against the 26.5% baseline.
3. **Modeling** Logistic Regression, Random Forest and XGBoost in a scikit-learn pipeline
   (one-hot encoding + scaling fitted on the training split only, to avoid data leakage).
   Class imbalance handled with class weights.
4. **Evaluation:** precision, recall, F1 and ROC-AUC rather than accuracy, since a model that predicts "nobody churn"
   would already score about 73%.
5. **Explainability:** SHAP on the XGBoost model.
6. **Risk scoring:** 5-fold cross-validated scores, so every customer is scored by a model that never saw them.
7. **Retention strategy and web app:** segment-specific actions and a Streamlit dashboard.

## Key findings

1. Customers in their first 6 months churn at 52.9%, versus 9.5% for those with 49+ months (5.6x higher).
2. Month-to-month customers churn at 42.7%, compared with 2.8% on two-year contracts(15.1x higher).
3. Customers without Online Security churn at 41.8% versus 14.6% with it; without Tech Support 41.6% versus 15.2%.
   Fiber optic users churn at 41.9% versus 19.0% for DSL.
4. Churn is nearly identical across genders (26.9% versus 26.2%), so gender is not a useful predictor.

![SHAP summary](reports/shap_beeswarm.png)

Top drivers (SHAP): month-to-month contract, short tenure, no Online Security, no Tech Support, Fiber optic internet and
electronic-check payment. Gender had almost no effect.

## Results

| Model | Precision | Recall | F1 | ROC-AUC |
| --- | ---| --- | --- | --- |
| Logistic Regression | 0.504 | 0.783 | 0.614 | 0.841 |
| Random Forest | 0.540 | 0.778 | 0.637 | 0.841 |
| XGBoost | 0.522 | 0.770 | 0.622 | 0.840 |

All three models perform almost identically, so Logistic Regression was chosen for the fianl scoring because it is the
simplest and easiest to explain. XGBoost was used for SHAP.

At a 0.5 threshold the model catches about 78% of churners, with about half of the flagged customers actually churning.
Raising or lowering the threshold trades precision for recall.

### Risk tier (cross-validated)

| Tier | Customers | Actual churn rate |
| --- | --- | --- |
| Low | 3,522 | 6.7% |
| Medium | 2,112 | 32.1% |
| High | 1,056 | 63.2% |
| Critical | 353 | 81.3% |

The top 20% of customers by risk score contain 51.0% of all churners.


## Retention recommendations

High-risk customers (High + Critical tiers, 1,409 customers, 67.7% actual churn) rarely have a single problem:
92% match two or more risk profiles (month-to-month in year one, Fiber without support, electronic-check payment)
and 43% match all three. Because the risk factors overlap, the recommended action is a combined offer
(contract upgrade incentive + free Tech Support/Security trial + autopay credit) rather than separate campaigns.

**Business scenario (assumptions, not real results):** Under illustrative assumptions ($20 cost per contacted customer,
20% of contacted churners retained), contacting the top 20% of customers by risk (1,408 customers) reaches 954 churners,
about 2.6x more than contacting customers at random, for an estimated net benefit of about $157,500 per year.
Results are sensitive to these assumptions (see sensitivity tabel).

## Limitations

- One snapshot of customers: no time dimention, so the model cannot detect churn as it develops.
- The business scenario depends on assumed costs and save rates.
- Segments overlap (a customer can belong to several).
- The risk score is for ranking; because of class weighting it is not a literal probability.
- In the web app, 'TotalCharge' is approximated as tenure x monthly charges.
- Associations are not proof of cause.

## Run it yourself

'''bash
python -m venv venv
venv\Scripts\activate
pip install -r requirments-dev.txt
jupyter notebook                     # run notebooks in order, then:
streamlit run app/app.py
'''

## Tech stack

Python, pandas, scikit-learn, XGBoost, SHAP, matplotlib/seaborn, Streamlit
