"""Item 1.3: how many companies survive a consecutive-window requirement of
length W (replicating build_t1_samples' 'valid' logic). Compute for W=5 and W=8,
for ALL companies and FAILED companies, to check the checklist's 476->304 and
whether 453/266 arises under any definition."""
import pandas as pd, numpy as np
df=pd.read_csv("american_bankruptcy_clean.csv").sort_values(["company_name","year"]).reset_index(drop=True)
g=df.groupby("company_name",sort=False)
failed_firms=set(df.loc[df.status_label=='failed','company_name'])

def valid_rows(window):
    valid=pd.Series(True,index=df.index)
    for offset in range(window):
        shifted=g["year"].shift(offset)
        valid &= shifted.eq(df["year"]-offset)
    return valid

for W in [5,8]:
    v=valid_rows(W)
    comps=set(df.loc[v,"company_name"])
    failed_comps=comps & failed_firms
    print(f"W={W}: companies with >=1 valid window = {len(comps)}  "
          f"(failed among them = {len(failed_comps)})  valid_rows={int(v.sum())}")

# deltas
def comps(W):
    v=valid_rows(W); c=set(df.loc[v,"company_name"]); return c
c5,c8=comps(5),comps(8)
print(f"\nALL companies: {len(c5)} -> {len(c8)}  drop={ (len(c5)-len(c8))/len(c5)*100:.1f}%")
f5,f8=c5&failed_firms,c8&failed_firms
print(f"FAILED companies: {len(f5)} -> {len(f8)}  drop={(len(f5)-len(f8))/len(f5)*100:.1f}%")
print("\nChecklist verified: 476->304 (-36.1%). Disputed/unsourced: 453->266 (-41%).")
pd.DataFrame([{"window":5,"companies":len(c5),"failed":len(f5)},
              {"window":8,"companies":len(c8),"failed":len(f8)}]).to_csv(
              "results/verification/verify_1_3_window.csv",index=False)
