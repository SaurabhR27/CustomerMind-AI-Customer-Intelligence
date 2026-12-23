from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="CustomerMind AI", page_icon="🧠", layout="wide")
DATA=Path(__file__).parent/"data"/"customers.csv"
@st.cache_data
def get_data():
    if not DATA.exists():
        from generate_data import build_data
        build_data()
    return pd.read_csv(DATA)
df=get_data()
features=["tenure_months","monthly_charges","support_tickets","late_payments","contract_type","internet_service","payment_method"]
numeric=["tenure_months","monthly_charges","support_tickets","late_payments"]
categorical=["contract_type","internet_service","payment_method"]
X=df[features]; y=df["churned"]
pre=ColumnTransformer([("num",Pipeline([("impute",SimpleImputer(strategy="median")),("scale",StandardScaler())]),numeric),("cat",Pipeline([("impute",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore"))]),categorical)])
model=Pipeline([("prep",pre),("model",LogisticRegression(max_iter=1000,class_weight="balanced",random_state=42))])
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,random_state=42,stratify=y)
model.fit(Xtr,ytr)
probs=model.predict_proba(Xte)[:,1]
auc=roc_auc_score(yte,probs)
df["risk_score"]=model.predict_proba(X)[:,1]
df["risk_band"]=pd.cut(df.risk_score,[-.01,.35,.65,1],labels=["Low","Medium","High"])
st.title("🧠 CustomerMind AI")
st.caption("Customer intelligence, churn prediction and retention prioritization | Synthetic telecom-style dataset")
with st.sidebar:
    st.header("Customer filters")
    contract=st.multiselect("Contract type",sorted(df.contract_type.unique()),default=sorted(df.contract_type.unique()))
    risk=st.multiselect("Risk band",["Low","Medium","High"],default=["Low","Medium","High"])
    min_tenure=st.slider("Minimum tenure (months)",0,72,0)
f=df[df.contract_type.isin(contract)&df.risk_band.astype(str).isin(risk)&(df.tenure_months>=min_tenure)]
churn=f.churned.mean()*100 if len(f) else 0
a,b,c,d=st.columns(4)
a.metric("Customers",f"{len(f):,}")
b.metric("Observed churn",f"{churn:.1f}%")
c.metric("High-risk customers",f"{(f.risk_band=='High').sum():,}")
d.metric("Model ROC-AUC",f"{auc:.3f}")
l,r=st.columns([1.2,1])
with l:
    st.subheader("Churn rate by contract")
    g=f.groupby("contract_type",as_index=False).churned.mean()
    g["churn_rate"]=g.churned*100
    st.plotly_chart(px.bar(g,x="contract_type",y="churn_rate",labels={"churn_rate":"Churn rate (%)"},template="plotly_dark"),use_container_width=True)
with r:
    st.subheader("Customer risk distribution")
    counts=f.risk_band.astype(str).value_counts().rename_axis("risk_band").reset_index(name="customers")
    st.plotly_chart(px.pie(counts,names="risk_band",values="customers",hole=.55,template="plotly_dark"),use_container_width=True)
l,r=st.columns(2)
with l:
    st.subheader("Monthly charges vs tenure")
    st.plotly_chart(px.scatter(f,x="tenure_months",y="monthly_charges",color="risk_band",opacity=.65,template="plotly_dark"),use_container_width=True)
with r:
    st.subheader("Support tickets and churn")
    t=f.groupby("support_tickets",as_index=False).churned.mean()
    t["churn_rate"]=t.churned*100
    st.plotly_chart(px.line(t,x="support_tickets",y="churn_rate",markers=True,template="plotly_dark"),use_container_width=True)
st.divider()
st.header("Retention action queue")
queue=f[f.risk_band.astype(str).isin(["High","Medium"])].sort_values("risk_score",ascending=False).copy()
queue["recommended_action"]=np.select([queue.support_tickets>=4,queue.late_payments>=2,queue.contract_type=="Month-to-month"],["Proactive service recovery","Billing support and payment plan","Offer annual-plan incentive"],default="Personalized loyalty outreach")
st.dataframe(queue[["customer_id","tenure_months","monthly_charges","support_tickets","contract_type","risk_score","risk_band","recommended_action"]].head(100),use_container_width=True,hide_index=True)
st.download_button("Download filtered retention queue",queue.to_csv(index=False).encode("utf-8"),"retention_action_queue.csv","text/csv")
st.divider()
st.header("Customer feedback sentiment")
st.caption("Transparent keyword-based baseline on generated feedback text; not a fine-tuned language model.")
def sentiment(text):
    pos=["helpful","quick","great","excellent","easy","resolved","friendly","satisfied"]
    neg=["slow","poor","issue","problem","late","billing","angry","waiting","unhappy","cancel"]
    s=text.lower()
    score=sum(w in s for w in pos)-sum(w in s for w in neg)
    return "Positive" if score>0 else ("Negative" if score<0 else "Neutral")
feedback=df[["customer_id","feedback"]].copy()
feedback["sentiment"]=feedback.feedback.apply(sentiment)
sent=feedback.sentiment.value_counts().rename_axis("sentiment").reset_index(name="comments")
st.plotly_chart(px.bar(sent,x="sentiment",y="comments",color="sentiment",template="plotly_dark"),use_container_width=True)
st.dataframe(feedback[feedback.sentiment=="Negative"].head(20),use_container_width=True,hide_index=True)
with st.expander("Model evaluation and methodology"):
    st.write("A logistic-regression baseline is trained on a stratified 75/25 split. Numeric features are imputed and standardized; categorical features are imputed and one-hot encoded.")
    st.write(f"Holdout ROC-AUC: {auc:.3f}. This is a demonstration metric on synthetic data, not evidence of production performance.")
    st.code(classification_report(yte,(probs>=.5).astype(int)),language="text")
    st.caption("Risk scores are model estimates for prioritization, not certainty. Validate on representative, consented production data before operational use.")
st.caption("Built by Saurabh Rastogi | Python · Pandas · scikit-learn · NLP baseline · Streamlit · Plotly")
