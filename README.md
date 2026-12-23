# CustomerMind AI — Customer Intelligence & Churn Analytics

![Project banner](assets/banner.svg)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![ML](https://img.shields.io/badge/ML-scikit--learn-orange) ![Streamlit](https://img.shields.io/badge/App-Streamlit-FF4B4B) ![Portfolio](https://img.shields.io/badge/Project-Portfolio-success)

An end-to-end customer analytics portfolio project combining churn prediction, customer segmentation by risk, feedback sentiment analysis, and a retention action queue. Built by **Saurabh Rastogi**.

## Live dashboard

<https://customermind-ai-customer-intelligence-nbsfmmvd3snwbkw9nkfmok.streamlit.app/>

[![Open live app](https://img.shields.io/badge/🚀_Open-Live_Dashboard-FF4B4B?style=for-the-badge)](https://customermind-ai-customer-intelligence-nbsfmmvd3snwbkw9nkfmok.streamlit.app/) · [View source code](https://github.com/SaurabhR27/CustomerMind-AI-Customer-Intelligence)

The app is deployed on Streamlit Community Cloud.

## Dashboard features
- Customer, observed churn, high-risk customer, and holdout ROC-AUC KPIs.
- Contract-level churn, risk distribution, tenure/charges scatter, and support-ticket analysis.
- Logistic-regression churn model with preprocessing pipeline.
- Ranked medium/high-risk customer retention action queue.
- Downloadable filtered action queue (CSV).
- Keyword-based sentiment baseline for generated customer feedback.
- Model evaluation panel and transparent methodology.

## Technology
Python · Pandas · NumPy · scikit-learn · NLP baseline · Streamlit · Plotly · Git/GitHub

## Run locally
~~~bash
git clone https://github.com/SaurabhR27/CustomerMind-AI-Customer-Intelligence.git
cd CustomerMind-AI-Customer-Intelligence
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python generate_data.py
streamlit run app.py
~~~

## Data
The generator creates 2,400 synthetic telecom-style customer records with tenure, monthly charges, support tickets, late payments, contract, internet service, payment method, churn label, and feedback text. No real customer information is included.

## Analytical approach
1. Stratified train/test split (75/25).
2. Median imputation and standardization for numeric features.
3. Most-frequent imputation and one-hot encoding for categorical features.
4. Class-weighted logistic regression baseline.
5. Holdout ROC-AUC and classification report.
6. Model-based risk bands for operational prioritization.
7. Rule-based feedback sentiment baseline with visible keyword logic.

## Business questions
- Which contract types have the highest churn?
- Which customer attributes are associated with elevated risk?
- Which customers should the retention team contact first?
- What are the recurring service themes in negative feedback?
- Which retention action is appropriate for each risk pattern?

## Metric definitions
- Observed churn rate = churned customers / customers in the selected population.
- Risk score = model-estimated probability of churn.
- ROC-AUC = holdout ranking metric across classification thresholds.

## Architecture
~~~mermaid
flowchart LR
 A[Synthetic customer data] --> B[Preprocessing pipeline]
 B --> C[Logistic regression]
 C --> D[Churn risk score]
 D --> E[Retention action queue]
 A --> F[Feedback text]
 F --> G[Sentiment baseline]
 D --> H[Streamlit dashboard]
 G --> H
~~~

## Responsible use and limitations
All records are synthetic. Predictive performance on generated data does not establish performance on real customers. The model is a baseline, may encode simplistic assumptions, and should not be used to make consequential customer decisions without validation, fairness testing, privacy review, and human oversight. Sentiment analysis uses transparent keyword rules, not a transformer model or an LLM.

## Author
**Saurabh Rastogi** · [GitHub](https://github.com/SaurabhR27) · [LinkedIn](https://www.linkedin.com/in/saurabhrastogi/)
