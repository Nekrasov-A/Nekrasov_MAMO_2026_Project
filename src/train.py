from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

DATA_DIR = Path('data')

FEATURES = [
    # контекст
    'horizon',            # 1 = прогноз на декабрь, 2 = январь, 3 = февраль
    'unit_code',          # код единицы измерения

    # недавние продажи
    'last_1',             # ctrl+c ctrl+v продажи за последний известный месяц (для финала это ноя21)
    'last_2',             # за предпоследний
    'last_3',             # за предпредпоследний
    'mean_3m',            # среднее за последние три месяца
    'median_3m',          # медиана за последние три месяца
    'mean_6m',            # среднее за последние полгода
    'mean_12m',           # среднее за последний год
    'median_12m',         # медиана за последний год
    'q25_12m',            # 0.25 квантиль за последний год
    'q75_12m',            # 0.75 квантиль за последний год
    'max_12m',            # самая большая продажа за последний год
    
    # стабильность товара
    'cv_12m',             # коэффициент вариации, 
                          # то есть покупают постоянно или раз в год но много: (std_12m / (mean_12m + 1))
    'zero_share_12m',     # доля месяцев с 0 (нулем) продаж в году

    # прошлый год
    'same_month_1y_ago',  # ctrl+c ctrl+v прогнозируемый месяц в прошлом году
    'seas_3m_1y_ago',     # год назад среднее за (месяц до, этот месяц, месяц после)
    'seas_3m_med_1y_ago', # год назад медиана за (месяц до, этот месяц, месяц после)

    # годовые тренды year over year
    'yoy_1m',             # годовой рост, например (ноя21 / ноя20) 
                          # (т.е. "сегодня продали в 1,5 больше чем год назад")
    'yoy_3m',             # как yoy_1m, только для среднего за три месяца: ((сен21+окт21+ноя21)/3) / ((сен20+окт20+ноя20)/3)
    'yoy_med_3m',         # как yoy_3m, только с медианой
    'yoy_6m',             # как yoy_3m, только за шесть месяцев: ((июн21--ноя21)/6) / ((июн20--ноя20)/6)

    # сезонность и прикидки
    'seas_profile',       # сильный это месяц относительно года или слабый: (same_month_1y_ago / mean_12m)
    'seas_3m_profile',    # как seas_profile, но по трём месяцам: (seas_3m_1y_ago / mean_12m)
    'seas_step',          # (предсказываемый / последний) в прошлом году
    'last_1_seasonal',    # последний месяц * seas_step
    'seasonal_adj',       # same_month_1y_ago * yoy_3m
    'spike_1y_ago',       # не был ли предсказываемый месяц год назад выбросом: (same_month_1y_ago / seas_3m_1y_ago)

    # ближайшая динамика
    'mom_ratio',          # последний месяц растёт или падает: (last_1 / mean_3m)
    'slope_3m',           # как изменился за последние два месяца: (last_1 / last_3)
    'trend_3_to_12',      # как вырос последний квартал относительно года: (mean_3m / mean_12m)
    'ratio_med3_12',      # как trend_3_to_12, только с медианой: (median_3m / mean_12m)
    'ratio_last1_max12',  # как далеко последний от годового пика: (last_1 / max_12m)

    # весь магазин целиком
    'global_yoy_3m',      # для ВСЕХ товаров, глобально: сумма(сен21+окт21+ноя21) / сумма(сен20+окт20+ноя20)
    'global_mom',         # для ВСЕХ товаров, глобально: (last_1 / mean_3m)
]


def make_features(df, raw_vals, unit_codes, cutoff_idx, horizon):
    target_idx = cutoff_idx + horizon # индекс прогнозируемого месяца
    vals = np.clip(raw_vals, 0.0, None) # минусы превращаются в нули

    last_1 = vals[:, cutoff_idx] # ctrl+c ctrl+v продажи за последний известный месяц (для финала это ноя21)
    last_2 = vals[:, cutoff_idx - 1] # за предпоследний
    last_3 = vals[:, cutoff_idx - 2] # за предпредпоследний

    w3 = vals[:, cutoff_idx - 2 : cutoff_idx + 1] # последние три месяца
    w6 = vals[:, cutoff_idx - 5 : cutoff_idx + 1] # последние полгода
    w12 = vals[:, cutoff_idx - 11 : cutoff_idx + 1] # последний год

    mean_3m = w3.mean(axis=1) # среднее за последние три месяца
    median_3m = np.median(w3, axis=1) # медиана за последние три месяца
    mean_6m = w6.mean(axis=1) # среднее за последние полгода
    mean_12m = w12.mean(axis=1) # среднее за последний год
    median_12m = np.median(w12, axis=1) # медиана за последний год
    q25_12m = np.percentile(w12, 25, axis=1) # 0.25 квантиль за последний год
    q75_12m = np.percentile(w12, 75, axis=1) # 0.75 квантиль за последний год
    max_12m = w12.max(axis=1) # самая большая продажа за последний год
    std_12m = w12.std(axis=1) # стандартное отклонение за последний год
    zero_share_12m = (w12 == 0).mean(axis=1) # доля месяцев с 0 (нулем) продаж в году

    same_month_1y_ago = vals[:, target_idx - 12] # ctrl+c ctrl+v прогнозируемый месяц в прошлом году
    w3_1y = vals[:, target_idx - 13 : target_idx - 10] # (месяц до, этот месяц, месяц после) год назад
    seas_3m_1y_ago = w3_1y.mean(axis=1) # год назад среднее за (месяц до, этот месяц, месяц после)
    seas_3m_med_1y_ago = np.median(w3_1y, axis=1) # год назад медиана за (месяц до, этот месяц, месяц после)

    cutoff_1y_ago = vals[:, cutoff_idx - 12] # последний месяц год назад
    yoy_1m = np.clip((last_1 + 1.0) / (cutoff_1y_ago + 1.0), 0.2, 5.0) # годовой рост, например (ноя21 / ноя20) (т.е. "сегодня продали в 1,5 больше чем год назад")

    w3_yoy = min(3, cutoff_idx - 11) # длина окна (обычно 3, для янв2020 - 1, для фев2020 - 2)
    recent_w3 = vals[:, cutoff_idx - w3_yoy + 1 : cutoff_idx + 1] # последние 3 (искл. - 1, 2) месяца перед отсечкой
    past_w3 = vals[:, cutoff_idx - 12 - w3_yoy + 1 : cutoff_idx - 11] # те же месяцы ровно год назад
    recent_3 = recent_w3.mean(axis=1) # среднее за три последних месяца
    past_3 = past_w3.mean(axis=1) # среднее за те же месяцы год назад
    yoy_3m = np.clip((recent_3 + 1.0) / (past_3 + 1.0), 0.2, 5.0) # как yoy_1m, только для среднего за три месяца: ((сен21+окт21+ноя21)/3) / ((сен20+окт20+ноя20)/3)
    yoy_med_3m = np.clip((np.median(recent_w3, axis=1) + 1.0) / (np.median(past_w3, axis=1) + 1.0), 0.2, 5.0) # как yoy_3m, только с медианой

    w6_yoy = min(6, cutoff_idx - 11) # аналогично длина окна для полугода
    recent_6 = vals[:, cutoff_idx - w6_yoy + 1 : cutoff_idx + 1].mean(axis=1) # среднее за последние полгода
    past_6 = vals[:, cutoff_idx - 12 - w6_yoy + 1 : cutoff_idx - 11].mean(axis=1) # среднее за те же полгода год назад
    yoy_6m = np.clip((recent_6 + 1.0) / (past_6 + 1.0), 0.2, 5.0) # как yoy_3m, только за шесть месяцев: ((июн21--ноя21)/6) / ((июн20--ноя20)/6)

    mom_ratio = np.clip((last_1 + 1.0) / (mean_3m + 1.0), 0.1, 5.0) # последний месяц растёт или падает: (last_1 / mean_3m)
    slope_3m = np.clip((last_1 + 1.0) / (last_3 + 1.0), 0.2, 5.0) # как изменился за последние два месяца: (last_1 / last_3)
    trend_3_to_12 = np.clip((mean_3m + 1.0) / (mean_12m + 1.0), 0.1, 5.0) # как вырос последний квартал относительно года: (mean_3m / mean_12m)
    ratio_med3_12 = np.clip((median_3m + 1.0) / (mean_12m + 1.0), 0.1, 5.0) # как trend_3_to_12, только с медианой: (median_3m / mean_12m)
    ratio_last1_max12 = last_1 / (max_12m + 1.0) # как далеко последний от годового пика: (last_1 / max_12m)

    seas_profile = np.clip((same_month_1y_ago + 1.0) / (mean_12m + 1.0), 0.1, 5.0) # сильный это месяц относительно года или слабый: (same_month_1y_ago / mean_12m)
    seas_3m_profile = np.clip((seas_3m_1y_ago + 1.0) / (mean_12m + 1.0), 0.1, 5.0) # как seas_profile, но по трём месяцам: (seas_3m_1y_ago / mean_12m)
    seas_step = np.clip((same_month_1y_ago + 1.0) / (cutoff_1y_ago + 1.0), 0.1, 5.0) # (предсказываемый / последний) в прошлом году
    spike_1y_ago = np.clip((same_month_1y_ago + 1.0) / (seas_3m_1y_ago + 1.0), 0.2, 5.0) # не был ли предсказываемый год назад выбросом: (same_month_1y_ago / seas_3m_1y_ago)
    cv_12m = std_12m / (mean_12m + 1.0) # коэффициент вариации, то есть покупают постоянно или раз в год но много: (std_12m / (mean_12m + 1))

    seasonal_adj = same_month_1y_ago * yoy_3m # прошлый год с поправкой на годовой рост
    last_1_seasonal = last_1 * seas_step # последний месяц * seas_step

    global_yoy_3m = float((recent_3.sum() + 1.0) / (past_3.sum() + 1.0)) # для ВСЕХ товаров, глобально: сумма(сен21+окт21+ноя21) / сумма(сен20+окт20+ноя20)
    global_mom = float((last_1.sum() + 1.0) / (mean_3m.sum() + 1.0)) # для ВСЕХ товаров, глобально: (last_1 / mean_3m)

    anchor = 0.5 * same_month_1y_ago + 0.5 * seas_3m_1y_ago # базовый сезонный ориентир
    anchor = np.where(anchor > 0.5, anchor, mean_12m) # если год назад были нули, берём среднее за год

    return pd.DataFrame({
        'sku': df['sku'].to_numpy(),
        'horizon': horizon,
        'unit_code': unit_codes,
        'last_1': last_1,
        'last_2': last_2,
        'last_3': last_3,
        'mean_3m': mean_3m,
        'median_3m': median_3m,
        'mean_6m': mean_6m,
        'mean_12m': mean_12m,
        'median_12m': median_12m,
        'q25_12m': q25_12m,
        'q75_12m': q75_12m,
        'max_12m': max_12m,
        'same_month_1y_ago': same_month_1y_ago,
        'seas_3m_1y_ago': seas_3m_1y_ago,
        'seas_3m_med_1y_ago': seas_3m_med_1y_ago,
        'yoy_1m': yoy_1m,
        'yoy_3m': yoy_3m,
        'yoy_med_3m': yoy_med_3m,
        'yoy_6m': yoy_6m,
        'seas_profile': seas_profile,
        'seas_3m_profile': seas_3m_profile,
        'seas_step': seas_step,
        'last_1_seasonal': last_1_seasonal,
        'seasonal_adj': seasonal_adj,
        'spike_1y_ago': spike_1y_ago,
        'cv_12m': cv_12m,
        'zero_share_12m': zero_share_12m,
        'mom_ratio': mom_ratio,
        'slope_3m': slope_3m,
        'trend_3_to_12': trend_3_to_12,
        'ratio_med3_12': ratio_med3_12,
        'ratio_last1_max12': ratio_last1_max12,
        'global_yoy_3m': global_yoy_3m,
        'global_mom': global_mom,
        'anchor': anchor,
    })


def make_train_xy(history_df, unit_codes):
    month_cols = [c for c in history_df.columns if c.startswith('20')]
    vals = history_df[month_cols].to_numpy(dtype=float)
    n_months = len(month_cols)

    x_parts, y_parts = [], []
    for c_idx in range(12, n_months - 1):
        for h in (1, 2, 3):
            t_idx = c_idx + h
            if t_idx >= n_months:
                continue
            x_parts.append(make_features(history_df, vals, unit_codes, c_idx, h))
            y_parts.append(np.clip(vals[:, t_idx], 0.0, None))

    return pd.concat(x_parts, ignore_index=True), np.concatenate(y_parts)


def make_hgb_model():
    return HistGradientBoostingRegressor(
        loss='absolute_error',
        learning_rate=0.05,
        max_iter=200,
        max_leaf_nodes=31,
        min_samples_leaf=30,
        early_stopping=False,
        random_state=42,
    )


def fit_and_predict(model, history_df, vals_hist, unit_codes, cutoff_idx, target_months):
    skus = history_df['sku'].to_numpy()
    is_dead = np.clip(vals_hist, 0.0, None).sum(axis=1) == 0

    X_train, y_train = make_train_xy(history_df, unit_codes)
    y_delta = np.log1p(y_train) - np.log1p(X_train['anchor'].to_numpy(float))
    model.fit(X_train[FEATURES], y_delta)

    parts = []
    for h, month_str in enumerate(target_months, start=1):
        X_pred = make_features(history_df, vals_hist, unit_codes, cutoff_idx, h)
        anchor_p = X_pred['anchor'].to_numpy(float)
        pred_log = np.log1p(anchor_p) + model.predict(X_pred[FEATURES])
        p = np.expm1(np.clip(pred_log, 0.0, 20.0))
        p = np.clip(p, 0.0, None)
        p[is_dead] = 0.0
        parts.append(pd.DataFrame({'id': [f'{s}_{month_str}' for s in skus], 'prediction': p}))

    return pd.concat(parts, ignore_index=True)


if __name__ == '__main__':
    train = pd.read_csv(DATA_DIR / 'train.csv')
    test = pd.read_csv(DATA_DIR / 'test.csv')
    all_months = [c for c in train.columns if c.startswith('20')]
    unit_codes = pd.Categorical(train['unit']).codes

    vals_full = train[all_months].to_numpy(dtype=float)
    full_cutoff_idx = vals_full.shape[1] - 1
    test_months = sorted(test['month'].unique())

    final_preds = fit_and_predict(make_hgb_model(), train, vals_full, unit_codes, full_cutoff_idx, test_months)
    submission = test[['id']].merge(final_preds, on='id', how='left')
    submission.to_csv('submission.csv', index=False)

    print(f'Готово! submission.csv сохранён ({len(submission)} строк)')