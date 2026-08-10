"""Item 2.1: Altman Z-zone x outcome crosstab, using the pipeline's exact
Altman formula (features.py) and event labels (data.py). Tests several outcome
definitions to see which reproduces the chat's '27.6% bankrupt in Safe zone'.
"""
import pandas as pd, numpy as np

df=pd.read_csv("american_bankruptcy_clean.csv").sort_values(["company_name","year"]).reset_index(drop=True)

# --- event labels exactly per data.py ---
maxy=df.groupby("company_name")["year"].transform("max")
failed=df["status_label"].eq("failed")
df["event_year"]=np.where(failed, maxy+1, np.nan)
df["event_1y"]=(failed & df["year"].eq(maxy)).astype(int)
df["static_status"]=failed.astype(int)

def sd(a,b):
    b=b.where(b.abs()>1e-9, np.nan); return a/b
WC_TA=sd(df.X1-df.X14, df.X10); RE_TA=sd(df.X15,df.X10); EBIT_TA=sd(df.X12,df.X10)
Mk_TL=sd(df.X8,df.X17); S_TA=sd(df.X9,df.X10)
df["altman_z"]=1.2*WC_TA+1.4*RE_TA+3.3*EBIT_TA+0.6*Mk_TL+1.0*S_TA

def zone(z):
    if pd.isna(z): return "NaN"
    if z>2.99: return "Safe"
    if z>=1.81: return "Grey"
    return "Distress"
df["zone"]=df["altman_z"].map(zone)
valid=df[df.zone!="NaN"]
print("rows with valid Z:", len(valid), "of", len(df), " (NaN Z:", int((df.zone=='NaN').sum()),")")

def safe_share(sub):
    n=len(sub); 
    return (round((sub.zone=="Safe").mean()*100,2) if n else float('nan')), n

print("\n=== %% in SAFE zone under different outcome definitions ===")
# (1) bankrupt = event_1y==1 rows (final pre-bankruptcy year, one per failed firm)
s,n=safe_share(valid[valid.event_1y==1]); print(f"(1) event_1y==1 (bankrupt final yr): {s}%  (n={n})")
# (2) non-event rows
s,n=safe_share(valid[valid.event_1y==0]); print(f"(2) event_1y==0 (all others)      : {s}%  (n={n})")
# (3) alive firms' rows (status alive)
s,n=safe_share(valid[valid.status_label=='alive']); print(f"(3) status=alive rows            : {s}%  (n={n})")
# (4) alive firms, last observed row only
alive_last=valid[(valid.status_label=='alive')].groupby("company_name").tail(1)
s,n=safe_share(alive_last); print(f"(4) alive firms, last row         : {s}%  (n={n})")
# (5) within_horizon anytime bankrupt rows (event_year>year) vs never
for h in [1,5]:
    wh=valid[(valid.event_year>valid.year)&(valid.event_year<=valid.year+h)]
    s,n=safe_share(wh); print(f"(5h{h}) within_horizon={h} positive rows: {s}%  (n={n})")

print("\n=== full crosstab: event_1y (final-year bankrupt) vs zone ===")
ct=pd.crosstab(valid.event_1y, valid.zone, normalize='index')[["Safe","Grey","Distress"]].round(4)*100
print(ct)
ct.to_csv("results/verification/verify_2_1_altman_crosstab.csv")
print("\nChecklist claim: 27.6% bankrupt in Safe zone vs 34.4% alive in Safe zone")
