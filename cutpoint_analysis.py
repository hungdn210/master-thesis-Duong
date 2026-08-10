import pandas as pd
import numpy as np

# Run from the repo root: .venv/bin/python cutpoint_analysis.py
df = pd.read_csv('american_bankruptcy_clean.csv')

print("Total rows:", len(df))
print("Columns:", list(df.columns)[:10])
print("status_label unique:", df['status_label'].unique())

failed_companies = df.loc[df['status_label']=='failed', 'company_name'].unique()
print("Num failed companies:", len(failed_companies))

# Build per-company year sets (use ALL rows for that company, since raw data marks all years 'failed')
company_years = df.groupby('company_name')['year'].apply(lambda s: sorted(s.unique()))

def continuous_history_length(years_sorted, y_fail):
    """Count how many consecutive years ending at y_fail (or before) exist without gaps,
    walking backward from y_fail."""
    years_set = set(years_sorted)
    if y_fail not in years_set:
        return 0
    length = 0
    y = y_fail
    while y in years_set:
        length += 1
        y -= 1
    return length

results = []
for c in failed_companies:
    years_sorted = company_years[c]
    y_fail = max(years_sorted)
    years_set = set(years_sorted)
    # continuous history ending at y_fail
    cont_len_at_fail = continuous_history_length(years_sorted, y_fail)
    results.append({
        'company_name': c,
        'y_fail': y_fail,
        'n_years_total': len(years_sorted),
        'cont_len_at_fail': cont_len_at_fail,
        'years_set': years_set,
    })

res_df = pd.DataFrame(results)

# For each offset 0..4, cutpoint_year = y_fail - offset
# Need: (a) valid row at cutpoint_year, (b) at least 5 years continuous history ending at or before cutpoint_year
# i.e., continuous run backward from cutpoint_year (inclusive) must be >=5

offsets = [0,1,2,3,4]
qualify = {}
for off in offsets:
    qual_list = []
    for r in results:
        y_fail = r['y_fail']
        years_set = r['years_set']
        cutpoint_year = y_fail - off
        if cutpoint_year not in years_set:
            qual_list.append(False)
            continue
        # continuous history ending at or before cutpoint_year: walk backward from cutpoint_year
        length = 0
        y = cutpoint_year
        while y in years_set:
            length += 1
            y -= 1
        qual_list.append(length >= 5)
    qualify[off] = qual_list

for off in offsets:
    res_df[f'qual_off{off}'] = qualify[off]

print("\n--- Counts per offset (valid row + >=5yr continuous history ending at/before cutpoint) ---")
for off in offsets:
    cnt = res_df[f'qual_off{off}'].sum()
    print(f"offset={off}: {cnt} companies qualify")

# Cumulative unique companies for offsets 0-3
mask_0_3 = res_df[['qual_off0','qual_off1','qual_off2','qual_off3']].any(axis=1)
cum_unique_0_3 = mask_0_3.sum()
total_instances_0_3 = res_df[['qual_off0','qual_off1','qual_off2','qual_off3']].sum().sum()

print(f"\nCumulative unique companies (offsets 0-3, any qualifies): {cum_unique_0_3}")
print(f"Total (company, cutpoint) positive instances at offsets 0-3 combined: {total_instances_0_3}")

# breakdown per offset within 0-3
print("Per-offset counts (0-3):", {off: int(res_df[f'qual_off{off}'].sum()) for off in [0,1,2,3]})

# offset=0 qualifiers count (measured: 476 — see results/verification/README.md)
off0_qual = res_df[res_df['qual_off0']]
print(f"\noffset=0 qualifiers: {len(off0_qual)}")

# of those, how many do NOT qualify at offset=3
off0_not_off3 = res_df[(res_df['qual_off0']) & (~res_df['qual_off3'])]
print(f"Qualify at offset=0 but NOT at offset=3: {len(off0_not_off3)}")

# also qualify at offset0 AND offset3 (extra mileage overlap)
off0_and_off3 = res_df[(res_df['qual_off0']) & (res_df['qual_off3'])]
print(f"Qualify at both offset=0 and offset=3: {len(off0_and_off3)}")

# Sanity: total rows in data
print(f"\nSanity: total rows in full dataset: {len(df)}")
print(f"Sanity: total rows belonging to failed companies: {len(df[df['company_name'].isin(failed_companies)])}")

# distribution of cont_len_at_fail (history available at offset 0, i.e. y_fail itself)
print("\nDistribution of continuous history length ending at y_fail (offset=0):")
print(res_df['cont_len_at_fail'].value_counts().sort_index())

# also print n companies with cont_len_at_fail >= 5 (should roughly match offset0 qualify, since offset0 cutpoint=y_fail always valid)
print(f"\ncont_len_at_fail >= 5 count: {(res_df['cont_len_at_fail']>=5).sum()}")
