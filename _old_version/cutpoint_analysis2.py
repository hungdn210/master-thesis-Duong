import sys
sys.path.insert(0, '/sessions/laughing-focused-volta/mnt/master_dissertation')
import pandas as pd
import numpy as np
from reproduce_bankruptcy import load_dataset, build_t1_samples, PAPER_FEATURES

df = load_dataset('/sessions/laughing-focused-volta/mnt/master_dissertation/american_bankruptcy_clean.csv')

X_meta, y, years = build_t1_samples(df, window_length=5, label_strategy='event', split_basis='feature_year')
print("Total valid T1 window=5 rows:", len(X_meta))
print("Total positive labels (event, offset=0/basis=last year before failure):", y.sum())

# merge back company_name and max_year per company
maxyear = df.groupby('company_name')['year'].max().rename('y_fail_minus? ')
company_max = df.groupby('company_name')['year'].max()
is_failed = df.groupby('company_name')['status_label'].apply(lambda s: (s=='failed').any())
failed_companies = is_failed[is_failed].index

X_meta['company_max_year'] = X_meta['company_name'].map(company_max)
X_meta['is_failed_co'] = X_meta['company_name'].isin(failed_companies)

# offset=0 basis: end_year == company_max_year (Y_fail), among failed companies
off0 = X_meta[(X_meta['is_failed_co']) & (X_meta['end_year']==X_meta['company_max_year'])]
print("\noffset=0 (end_year==Y_fail) valid 5-yr-window rows, failed companies:", off0['company_name'].nunique())

for off in range(5):
    sub = X_meta[(X_meta['is_failed_co']) & (X_meta['end_year']==X_meta['company_max_year']-off)]
    print(f"offset={off}: {sub['company_name'].nunique()} companies have valid 5yr window ending at Y_fail-{off}")
