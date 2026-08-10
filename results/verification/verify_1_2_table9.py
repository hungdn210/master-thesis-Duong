"""Item 1.2: rebuild Table 9 by applying the paper's OWN rule
(Section 8.1): a result is 'robust' only when the bootstrap 95% CI
excludes zero AND the BH-adjusted q < 0.05. Metric = test ROC-AUC
(reproduces the headline 'temporal beats raw at 4y,5y').
Symbol: candidate robustly better = check ; baseline robustly better = X ; else = tilde.
"""
import pandas as pd
df=pd.read_csv("results/research_horizon_ensemble_main/dissertation/robustness_feature_blocks.csv")

def verdict(lo, hi, q, alpha=0.05):
    excludes0 = (lo>0 and hi>0) or (lo<0 and hi<0)
    if not excludes0 or q>=alpha:
        return "~"
    return "check" if lo>0 else "X"   # positive improvement=candidate better

order=["raw_ratios","raw_ratios_temporal","raw_ratios_temporal_industry","full_macro"]
tab={}
for blk in order:
    row={}
    for h in [1,2,3,4,5]:
        r=df[(df.feature_block==blk)&(df.horizon==h)].iloc[0]
        row[h]=verdict(r.test_roc_auc_ci95_low_improvement,
                       r.test_roc_auc_ci95_high_improvement,
                       r.test_roc_auc_q_value_bh_global)
    tab[blk]=row

current={  # what PAPER.md Table 9 currently shows
 "raw_ratios":{1:"X",2:"~",3:"X",4:"X",5:"X"},
 "raw_ratios_temporal":{1:"X",2:"~",3:"X",4:"check",5:"check"},
 "raw_ratios_temporal_industry":{1:"X",2:"X",3:"X",4:"~",5:"check"},
 "full_macro":{1:"X",2:"X",3:"~",4:"check",5:"check"},
}
print(f"{'block':32} | corrected (h1..h5)      | current                 | changed cells")
diffs=[]
for blk in order:
    cor=[tab[blk][h] for h in range(1,6)]
    cur=[current[blk][h] for h in range(1,6)]
    ch=[f"h{h}:{cur[h-1]}->{cor[h-1]}" for h in range(1,6) if cur[h-1]!=cor[h-1]]
    diffs+= [f"{blk} {c}" for c in ch]
    print(f"{blk:32} | {str(cor):23} | {str(cur):23} | {ch}")

# also verify against the raw numbers per changed cell
print("\n=== evidence for each changed cell (ROC-AUC) ===")
for blk in order:
    for h in range(1,6):
        if current[blk][h]!=tab[blk][h]:
            r=df[(df.feature_block==blk)&(df.horizon==h)].iloc[0]
            print(f"{blk} h{h}: impr={r.test_roc_auc_improvement:+.5f} "
                  f"CI=[{r.test_roc_auc_ci95_low_improvement:+.5f},{r.test_roc_auc_ci95_high_improvement:+.5f}] "
                  f"q={r.test_roc_auc_q_value_bh_global:.5f} -> {tab[blk][h]}")

pd.DataFrame(tab).T.to_csv("results/verification/verify_1_2_table9_corrected.csv")
print("\nsaved results/verification/verify_1_2_table9_corrected.csv")
print("total changed cells:", len(diffs))
