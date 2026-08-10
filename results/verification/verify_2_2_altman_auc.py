"""Item 2.2: standalone Altman Z-score as a risk score (no training), evaluated
on the SAME held-out test split (basis_year 2015-2018) and within_horizon labels
as the main benchmark. Risk score = -altman_z (higher Z = safer). Reports ROC-AUC
per horizon to compare against the best classical (0.823 at h1)."""
import pandas as pd, numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

df=pd.read_csv("american_bankruptcy_clean.csv").sort_values(["company_name","year"]).reset_index(drop=True)
maxy=df.groupby("company_name")["year"].transform("max"); failed=df.status_label.eq("failed")
df["event_year"]=np.where(failed, maxy+1, np.nan)
def sd(a,b): b=b.where(b.abs()>1e-9,np.nan); return a/b
WC=sd(df.X1-df.X14,df.X10);RE=sd(df.X15,df.X10);EB=sd(df.X12,df.X10);MK=sd(df.X8,df.X17);S=sd(df.X9,df.X10)
df["altman_z"]=1.2*WC+1.4*RE+3.3*EB+0.6*MK+1.0*S
df["risk"]=-df["altman_z"]

rows=[]
for h in [1,2,3,4,5]:
    d=df.copy()
    d["basis"]=d["year"]+h
    d["y"]=((d.event_year>d.year)&(d.event_year<=d.year+h)).astype(int)
    test=d[(d.basis>=2015)&(d.basis<=2018)].dropna(subset=["risk"])
    auc=roc_auc_score(test.y, test.risk)
    ap=average_precision_score(test.y, test.risk)
    rows.append({"horizon":h,"test_n":len(test),"test_pos":int(test.y.sum()),
                 "altman_roc_auc":round(auc,3),"altman_pr_auc":round(ap,4),
                 "altman_pr_lift":round(ap/test.y.mean(),2)})
res=pd.DataFrame(rows); res.to_csv("results/verification/verify_2_2_altman_auc.csv",index=False)
print(res.to_string(index=False))
print("\nBest classical (validation-selected) test ROC-AUC: h1=0.823 h2=0.804 h3=0.752 h4=0.742 h5=0.712")
