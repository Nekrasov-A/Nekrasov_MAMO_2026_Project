import pandas as pd

from evaluate_sku import (
    build_evaluation,
    compute_mase_per_sku,
    compute_wape,
    split_history,
)
from src.train import DATA_DIR, fit_and_predict, make_hgb_model

SEASONAL_CUTOFFS = ['2020-11', '2021-02', '2021-05', '2021-08']
ROLLING_CUTOFFS = [
    '2020-11', '2020-12', '2021-01', '2021-02', '2021-03',
    '2021-04', '2021-05', '2021-06', '2021-07', '2021-08',
]

train = pd.read_csv(DATA_DIR / 'train.csv')
all_months = [c for c in train.columns if c.startswith('20')]
unit_codes = pd.Categorical(train['unit']).codes

rows = []
for cutoff in ROLLING_CUTOFFS:
    pos = all_months.index(cutoff)
    target_months = all_months[pos + 1 : pos + 4]
    history, actuals = split_history(train, cutoff)
    hist_months = [c for c in history.columns if c.startswith('20')]
    vals_hist = history[hist_months].to_numpy(dtype=float)
    cutoff_idx = vals_hist.shape[1] - 1

    preds_df = fit_and_predict(make_hgb_model(), history, vals_hist, unit_codes, cutoff_idx, target_months)
    ev = build_evaluation(actuals, preds_df)
    wape = compute_wape(ev['actual'].to_numpy(float), ev['prediction'].to_numpy(float))
    mase = compute_mase_per_sku(history, ev)
    rows.append({
        'cutoff': cutoff,
        'wape': wape,
        'median_mase': float(mase.median()),
        'share_mase_lt_1': float((mase < 1).mean()),
    })

df = pd.DataFrame(rows)
print('=== Скользящая валидация (10 месяцев) ===')
print(df.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
print(f"\nСреднее по 10 месяцам: WAPE={df['wape'].mean():.4f}, MASE={df['median_mase'].mean():.4f}, доля <1={df['share_mase_lt_1'].mean():.1%}")