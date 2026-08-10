"""Item 1.1 verification: skewness / kurtosis / negativity on the REAL clean CSV.
Independent recomputation to check the checklist numbers before touching PAPER.md.
Outputs a machine-readable CSV + printed summary.
"""
import pandas as pd, numpy as np, json

RAW = [f"X{i}" for i in range(1, 19)]
NAMES = {
    "X1":"Current Assets","X2":"COGS","X3":"Depreciation & Amort","X4":"EBITDA",
    "X5":"Inventory","X6":"Net Income","X7":"Total Receivables","X8":"Market Value",
    "X9":"Net Sales","X10":"Total Assets","X11":"LT Debt","X12":"EBIT",
    "X13":"Gross Profit","X14":"Current Liabilities","X15":"Retained Earnings",
    "X16":"Total Revenue","X17":"Total Liabilities","X18":"Operating Expenses",
}
df = pd.read_csv("american_bankruptcy_clean.csv")
print("rows,cols:", df.shape)

rows = []
for c in RAW:
    s = df[c]
    rows.append({
        "var": c, "name": NAMES[c],
        "skew_fisher": round(float(s.skew()), 4),          # pandas: sample (adjusted) skew
        "kurt_excess_fisher": round(float(s.kurt()), 4),   # pandas: excess kurtosis (normal=0)
        "kurt_pearson": round(float(s.kurt()) + 3.0, 4),   # raw Pearson kurtosis
        "n_neg": int((s < 0).sum()),
        "pct_neg": round(float((s < 0).mean()*100), 4),
        "min": float(s.min()), "max": float(s.max()),
    })
res = pd.DataFrame(rows)
res.to_csv("results/verification/verify_1_1_eda.csv", index=False)

print("\n=== per-variable (sorted by |skew|) ===")
print(res.reindex(res.skew_fisher.abs().sort_values(ascending=False).index)
        [["var","name","skew_fisher","kurt_excess_fisher","kurt_pearson","pct_neg"]].to_string(index=False))

max_skew = res.loc[res.skew_fisher.abs().idxmax()]
max_kurt = res.loc[res.kurt_excess_fisher.idxmax()]
x15 = res[res["var"]=="X15"].iloc[0]
n_vars_neg = int((res.n_neg > 0).sum())

print("\n=== KEY ANSWERS ===")
print(f"max |skew|          : {max_skew['skew_fisher']}  ({max_skew['var']} {max_skew['name']})")
print(f"max kurt (excess)   : {max_kurt['kurt_excess_fisher']}  ({max_kurt['var']} {max_kurt['name']})")
print(f"max kurt (Pearson)  : {res.kurt_pearson.max()}  ({res.loc[res.kurt_pearson.idxmax(),'var']})")
print(f"X15 skew/kurt(excess): {x15['skew_fisher']} / {x15['kurt_excess_fisher']}")
print(f"# vars with any neg : {n_vars_neg} / 18")
print("\nNegativity for the three the paper names:")
for c in ["X12","X6","X11","X15"]:
    r = res[res['var']==c].iloc[0]
    print(f"  {c} {r['name']:<22} neg%={r['pct_neg']}")
print(f"\nWhich var ~51.2% neg? -> " +
      ", ".join(f"{r['var']}({r['pct_neg']}%)" for _,r in res.iterrows() if 50<=r['pct_neg']<=52) )
