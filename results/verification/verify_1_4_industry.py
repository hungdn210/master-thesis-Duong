"""Item 1.4: industry failure rates. Compute BOTH conventions to see which the
paper/checklist numbers correspond to. Save backing CSV."""
import pandas as pd
df=pd.read_csv("american_bankruptcy_clean.csv")
DIVNAME={'A':'Agriculture','B':'Mining','C':'Construction','D':'Manufacturing',
 'E':'Transport & Utilities','F':'Wholesale Trade','G':'Retail Trade',
 'H':'Finance & Insurance','I':'Services','J':'Public Administration'}
rows=[]
for d,g in df.groupby('Division'):
    total_rows=len(g); failed_rows=int((g.status_label=='failed').sum())
    total_firms=g.company_name.nunique()
    failed_firms=g[g.status_label=='failed'].company_name.nunique()
    rows.append({'div':d,'name':DIVNAME.get(d,d),
        'row_level_pct':round(failed_rows/total_rows*100,2),
        'firm_level_pct':round(failed_firms/total_firms*100,2),
        'total_firms':total_firms,'failed_firms':failed_firms,'total_rows':total_rows})
res=pd.DataFrame(rows).sort_values('firm_level_pct',ascending=False)
res.to_csv("results/verification/verify_1_4_industry.csv",index=False)
print(res.to_string(index=False))
print("\nPaper currently: Mining 18.1, Retail 10.3, Transport 8.9")
print("Checklist firm-level: Mining 16.27, Retail 11.42, Transport 8.55")
