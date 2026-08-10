"""Item 1.3 RE-VERIFY using the ACTUAL build_t1_samples/load_dataset functions
from reproduce_bankruptcy.py (not a re-implementation). Count failed companies
retained under several definitions to isolate 476 vs 488."""
import importlib.util, sys
from pathlib import Path
spec=importlib.util.spec_from_file_location("repro","reproduce_bankruptcy.py")
repro=importlib.util.module_from_spec(spec); sys.modules["repro"]=repro
spec.loader.exec_module(repro)

df=repro.load_dataset(Path("american_bankruptcy_clean.csv"))
print("loaded df:", df.shape, "| unique companies:", df.company_name.nunique(),
      "| failed companies:", df.loc[df.status_label=='failed','company_name'].nunique())

for W in [5,8]:
    X,y,years=repro.build_t1_samples(df, window_length=W, label_strategy='event', split_basis='feature_year')
    # A: distinct failed companies with >=1 valid window row (ANY row)
    failed_any = X.loc[X.company_name.isin(
        df.loc[df.status_label=='failed','company_name']), 'company_name'].nunique()
    # B: distinct companies with a POSITIVE (event) row surviving the valid filter
    failed_pos = X.loc[y.values==1, 'company_name'].nunique()
    n_pos = int(y.sum())
    print(f"\nW={W}: valid rows={len(X)}  positive rows(event)={n_pos}")
    print(f"   A) failed companies with >=1 valid row  = {failed_any}")
    print(f"   B) failed companies whose EVENT row valid = {failed_pos}   (== #positive rows if 1/firm)")
