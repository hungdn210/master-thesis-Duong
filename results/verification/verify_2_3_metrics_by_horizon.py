"""Item 2.3: assemble Top-K / Brier / ECE / PR-lift across all 5 horizons.
Uses the SAME validation-selected best classical model+block per horizon as
Table 4 (master_model_comparison), so the operating-metric table is consistent
with the headline. Also verifies the h1 numbers quoted in Section 7.5."""
import pandas as pd
base="results/research_horizon_ensemble_main/"
topk=pd.read_csv(base+"topk_risk_results.csv")
cal=pd.read_csv(base+"calibration_results.csv")
mm=pd.read_csv(base+"dissertation/master_model_comparison.csv")

# Table-4 winners per horizon:
winners={int(r.horizon):(r.classical_model,r.classical_block) for _,r in mm.iterrows()}
print("Table-4 validation-selected winners:",winners)

def lk(dfr,model,block,h):
    m=dfr[(dfr.system=='model')&(dfr.name==model)&(dfr.feature_block==block)&(dfr.horizon==h)]
    return m.iloc[0] if len(m) else None

rows=[]
prev={1:0.0089,2:0.0174,3:0.0252,4:0.0320,5:0.0386}  # test prevalence from label_event_rates (approx)
for h in [1,2,3,4,5]:
    model,block=winners[h]
    t=lk(topk,model,block,h); c=lk(cal,model,block,h)
    rows.append({"horizon":h,"model":model,"block":block,
        "top1_recall":round(t.test_top1_recall_mean,3),"top1_lift":round(t.test_top1_lift_mean,2),
        "top5_recall":round(t.test_top5_recall_mean,3),"top5_lift":round(t.test_top5_lift_mean,2),
        "top10_recall":round(t.test_top10_recall_mean,3),"top10_lift":round(t.test_top10_lift_mean,2),
        "pr_auc":round(t.test_pr_auc_mean,4),
        "brier":round(c.test_brier_mean,5),"ece":round(c.test_ece_mean,5)})
res=pd.DataFrame(rows)
res.to_csv("results/verification/verify_2_3_metrics_by_horizon.csv",index=False)
print("\n=== validation-selected best classical: operating metrics by horizon ===")
print(res.to_string(index=False))

print("\n=== cross-check: what Section 7.5 currently claims for h1 ===")
print("paper says: Brier ~0.009, ECE ~0.002, top-5% recall ~29% (5.8x), top-1% 8.3x, top-10% ~45%")
for mb in [("catboost","raw_ratios"),("catboost","full_macro")]:
    t=lk(topk,mb[0],mb[1],1);c=lk(cal,mb[0],mb[1],1)
    print(f"  {mb}: top5_recall={t.test_top5_recall_mean:.3f} top5_lift={t.test_top5_lift_mean:.2f} "
          f"top1_lift={t.test_top1_lift_mean:.2f} top10_recall={t.test_top10_recall_mean:.3f} "
          f"Brier={c.test_brier_mean:.5f} ECE={c.test_ece_mean:.5f}")
