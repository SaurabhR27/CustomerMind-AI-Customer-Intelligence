from pathlib import Path
import numpy as np
import pandas as pd

def build_data(rows=2400,seed=17):
    rng=np.random.default_rng(seed)
    records=[]
    for i in range(rows):
        tenure=int(rng.integers(1,73))
        charges=float(rng.normal(78,24))
        tickets=int(rng.poisson(1.4))
        late=int(rng.poisson(.45))
        contract=rng.choice(["Month-to-month","One year","Two year"],p=[.55,.27,.18])
        internet=rng.choice(["Fiber","DSL","None"],p=[.52,.34,.14])
        payment=rng.choice(["Electronic check","Auto debit","Credit card","Bank transfer"])
        logit=-2.0 + (contract=="Month-to-month")*1.15 + (tenure<12)*.85 + (charges>95)*.45 + tickets*.32 + late*.48 + (internet=="Fiber")*.15
        probability=1/(1+np.exp(-logit))
        churn=int(rng.random()<probability)
        feedback=rng.choice(["Support was quick and helpful","Billing problem and slow response","Excellent service, very satisfied","Waiting too long for issue resolution","Friendly team and easy setup","Unhappy with billing, considering cancel","Problem resolved after long wait","Great experience and quick support"])
        records.append([f"CUST-{i+1:05d}",tenure,round(max(15,charges),2),tickets,late,contract,internet,payment,churn,feedback])
    folder=Path(__file__).parent/"data"; folder.mkdir(exist_ok=True)
    path=folder/"customers.csv"
    pd.DataFrame(records,columns=["customer_id","tenure_months","monthly_charges","support_tickets","late_payments","contract_type","internet_service","payment_method","churned","feedback"]).to_csv(path,index=False)
    return path
if __name__=="__main__": print(build_data())
