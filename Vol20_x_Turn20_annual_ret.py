# -*- coding: utf-8 -*-
"""
Vol20 x Turn20 Double-Sort 100-Group Annualized Return Analysis
================================================================
Strictly follows Turn20_div_Vol20_annual_ret_PRD.md:
- Turn20 factor: 20-day rolling mean of daily turnover
- Vol20 factor: 20-day rolling std of daily adjusted returns
- Both factors are size-neutralized independently
- Double sort: first 10 Vol20 groups, then 10 Turn20 groups = 100 portfolios
- Backtest period: 2006-01-01 to 2025-08-31
- Output: annualized return matrix (CSV) + heatmap (PNG)
"""

import pandas as pd
import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
from pathlib import Path
import warnings

warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)


# ============================================================
# 1. Data Loading & Alignment (PRD §2, §3.1)
# ============================================================

def load_data(data_path):
    """
    Load all Feather files and align to a common index/columns.
    """
    print("=" * 60)
    print("Step 1: Loading and aligning data...")
    print("=" * 60)

    file_mapping = {
        'Turn':       'BasicFactor_S_Dq_Turn.txt',
        'MV':         'BasicFactor_DqMV.txt',
        'Open':       'BasicFactor_Open.txt',
        'Close':      'BasicFactor_Close.txt',
        'AdjFactor':  'BasicFactor_AdjFactor.txt',
        'isST':       'BasicFactor_isST.txt',
        'StockHalt':  'BasicFactor_StockHaltDay.txt',
        'ListedTime': 'BasicFactor_ListedTime.txt',
        'UpDownLimit': 'BasicFactor_Up_Down_Limit_Status.txt',
    }

    def read_and_prepare(file_path):
        df = pd.read_feather(file_path)
        if 'time' in df.columns:
            date_col = 'time'
        elif 'index' in df.columns:
            date_col = 'index'
        else:
            raise ValueError(f"Date column not found in {file_path.name}")
        df[date_col] = pd.to_datetime(df[date_col].astype(str), format='%Y%m%d')
        df = df.set_index(date_col)
        return df

    data_dict = {}
    for key, filename in file_mapping.items():
        file_path = data_path / filename
        if not file_path.exists():
            raise FileNotFoundError(f"Required data file not found: {file_path}")
        data_dict[key] = read_and_prepare(file_path)
        print(f"  Loaded {key:<12s} from {filename}")

    # Align all DataFrames to Close's index/columns
    master_index = data_dict['Close'].index
    master_columns = data_dict['Close'].columns

    for key in data_dict:
        if key != 'Close':
            data_dict[key] = data_dict[key].reindex(
                index=master_index, columns=master_columns
            )

    print(f"  Aligned shape: {len(master_index)} days x {len(master_columns)} stocks")
    print("  Data loading complete.\n")
    return data_dict


# ============================================================
# 2. Raw Factor Calculation (PRD §3.3 Step 1 & 2)
# ============================================================

def calculate_turn20(all_data):
    """
    Turn20 = 20-day rolling mean of daily turnover.
    Validity: min_periods=11.
    """
    print("Step 2a: Calculating raw Turn20 factor...")
    raw_turn20 = all_data['Turn'].rolling(window=20, min_periods=11).mean()
    print("  Turn20 calculation complete.")
    return raw_turn20


def calculate_vol20(all_data):
    """
    Vol20 = 20-day rolling std of daily adjusted returns.
    DailyReturn_t = (Close_t * AdjFactor_t) / (Close_{t-1} * AdjFactor_{t-1}) - 1
    Validity: min_periods=11.
    """
    print("Step 2b: Calculating raw Vol20 factor...")
    adjusted_close = all_data['Close'] * all_data['AdjFactor']
    daily_returns = adjusted_close.pct_change()
    raw_vol20 = daily_returns.rolling(window=20, min_periods=11).std()
    print("  Vol20 calculation complete.")
    return raw_vol20


# ============================================================
# 3. Cross-Sectional Preprocessing (PRD §3.2, §3.3 Step 3)
# ============================================================

def winsorize_3mad(series):
    """3-MAD Winsorization."""
    median = series.median()
    mad = (series - median).abs().median()
    upper = median + 3 * 1.4826 * mad
    lower = median - 3 * 1.4826 * mad
    return series.clip(lower=lower, upper=upper)


def get_valid_universe(factor_date, all_data):
    """
    Apply all sample filters for a given month-end date.
    Returns a pd.Index of valid stock codes.
    """
    date_loc = all_data['Close'].index.get_loc(factor_date)
    if date_loc < 21:
        return pd.Index([])

    # Lookback window (~1 month of trading days)
    lookback_window = all_data['Close'].index[date_loc - 21: date_loc + 1]

    all_stocks = all_data['Close'].columns

    # 1) Exclude BJ stocks
    valid = all_stocks[~all_stocks.str.endswith('.BJ')]

    # 2) Exclude ST: ST days > non-ST days in lookback
    st_data = all_data['isST'].loc[lookback_window, valid]
    st_days = st_data.sum(axis=0)
    is_st = st_days > (len(lookback_window) - st_days)
    valid = valid[~is_st]

    # 3) Exclude Halted: halt days > normal days in lookback
    halt_data = all_data['StockHalt'].loc[lookback_window, valid]
    halt_days = halt_data.sum(axis=0)
    is_halt = halt_days > (len(lookback_window) - halt_days)
    valid = valid[~is_halt]

    # 4) Exclude new stocks (listed < 60 trading days)
    listed = all_data['ListedTime'].loc[factor_date, valid]
    is_new = listed < 60
    valid = valid[~is_new]

    return valid


def neutralize_factor(factor_series, mv_series):
    """
    Size-neutralize a factor via OLS: y = a + b*ln(MV) + eps.
    Returns residuals (the neutralized factor).
    """
    # Clean MV: 3MAD winsorize + fill NaN with mean
    clipped_mv = winsorize_3mad(mv_series)
    clipped_mv = clipped_mv.fillna(clipped_mv.mean())

    # Drop NaN from both factor and MV
    combined = pd.concat(
        [factor_series.rename('factor'), clipped_mv.rename('mv')], axis=1
    ).dropna()

    if combined.empty or len(combined) < 3:
        return None

    Y = combined['factor']
    X = sm.add_constant(np.log(combined['mv']))

    try:
        model = sm.OLS(Y, X).fit()
        return model.resid
    except Exception:
        return None


def cross_sectional_preprocess(factor_date, raw_turn20, raw_vol20, all_data):
    """
    For a given month-end date:
    1) Get valid universe
    2) Extract raw Turn20 & Vol20
    3) Neutralize both independently
    Returns (neutralized_turn20, neutralized_vol20) as pd.Series, or (None, None).
    """
    valid_universe = get_valid_universe(factor_date, all_data)
    if valid_universe.empty:
        return None, None

    turn20_raw = raw_turn20.loc[factor_date, valid_universe]
    vol20_raw = raw_vol20.loc[factor_date, valid_universe]
    mv_raw = all_data['MV'].loc[factor_date, valid_universe]

    # Keep only stocks that have BOTH factors non-NaN
    both_valid = turn20_raw.dropna().index.intersection(vol20_raw.dropna().index)
    if len(both_valid) < 10:
        return None, None

    turn20_raw = turn20_raw.loc[both_valid]
    vol20_raw = vol20_raw.loc[both_valid]
    mv_raw = mv_raw.loc[both_valid]

    # Neutralize each factor independently
    neut_turn20 = neutralize_factor(turn20_raw, mv_raw)
    neut_vol20 = neutralize_factor(vol20_raw, mv_raw)

    if neut_turn20 is None or neut_vol20 is None:
        return None, None

    # Keep only stocks present in both neutralized results
    common = neut_turn20.index.intersection(neut_vol20.index)
    if len(common) < 100:  # Need at least 100 stocks for meaningful 10x10 groups
        return None, None

    return neut_turn20.loc[common], neut_vol20.loc[common]


# ============================================================
# 4. Double-Sort Grouping (PRD §3.4) — Vol20 first, then Turn20
# ============================================================

def double_sort_groups(neut_turn20, neut_vol20, n_groups=10):
    """
    First sort by Vol20 into n_groups, then within each Vol20 group
    sort by Turn20 into n_groups. Returns a DataFrame with columns
    ['stock', 'turn20_group', 'vol20_group'].

    Turn20 groups: T1 (lowest) .. T10 (highest)
    Vol20 groups:  V1 (lowest) .. V10 (highest)
    """
    turn_labels = [f'T{i+1}' for i in range(n_groups)]
    vol_labels = [f'V{i+1}' for i in range(n_groups)]

    # Sort by Vol20 into 10 equal groups
    try:
        vol_groups = pd.qcut(
            neut_vol20.rank(method='first'), n_groups,
            labels=vol_labels
        )
    except ValueError:
        return None

    result_records = []

    for v_label in vol_labels:
        stocks_in_v = vol_groups[vol_groups == v_label].index
        if len(stocks_in_v) < n_groups:
            # Not enough stocks to sub-divide; assign all to T1..Tk
            for i, s in enumerate(stocks_in_v):
                t_idx = min(i, n_groups - 1)
                result_records.append((s, turn_labels[t_idx], v_label))
            continue

        turn_subset = neut_turn20.loc[stocks_in_v]
        try:
            turn_sub_groups = pd.qcut(
                turn_subset.rank(method='first'), n_groups,
                labels=turn_labels
            )
        except ValueError:
            # Fallback: equal-split manually
            sorted_stocks = turn_subset.sort_values().index
            chunk = len(sorted_stocks) // n_groups
            for i, s in enumerate(sorted_stocks):
                g = min(i // max(chunk, 1), n_groups - 1)
                result_records.append((s, turn_labels[g], v_label))
            continue

        for s in stocks_in_v:
            result_records.append((s, turn_sub_groups.loc[s], v_label))

    df = pd.DataFrame(result_records, columns=['stock', 'turn20_group', 'vol20_group'])
    df['group_key'] = df['turn20_group'] + '_' + df['vol20_group']
    return df


# ============================================================
# 5. Backtest Engine (PRD §3.5)
# ============================================================

def run_backtest(raw_turn20, raw_vol20, all_data,
                 start_date='2006-01-01', end_date='2025-08-31'):
    """
    Monthly backtest with double-sort 100-group logic.
    Handles buy/sell limit-up/down per PRD specs.
    Returns dict: {group_key -> cumulative NAV series}.
    """
    print("\n" + "=" * 60)
    print("Step 3: Running double-sort backtest...")
    print("=" * 60)

    trading_days = all_data['Close'].index
    n_groups = 10
    turn_labels = [f'T{i+1}' for i in range(n_groups)]
    vol_labels = [f'V{i+1}' for i in range(n_groups)]
    all_group_keys = [f'{t}_{v}' for t in turn_labels for v in vol_labels]

    # Find month-end signal dates
    signal_dates = trading_days.to_series().resample('ME').last()
    signal_dates = signal_dates[
        (signal_dates >= pd.to_datetime(start_date)) &
        (signal_dates <= pd.to_datetime(end_date))
    ]

    # Initialize NAV for all 100 groups
    nav = {gk: 1.0 for gk in all_group_keys}
    nav_history = []  # list of (date, {gk: nav_value})
    monthly_returns_history = []  # list of (date, {gk: return_value})

    # Track locked stocks: {stock_ticker: group_key}
    locked_stocks = {}  # From previous month, to be applied this month
    newly_locked = {}   # Built during this month, applied next month

    processed_months = 0

    for signal_date in signal_dates:
        # Update locked stocks from previous month
        locked_stocks = newly_locked.copy()
        newly_locked = {}

        all_locked_tickers = set(locked_stocks.keys())

        # Get neutralized factors
        neut_turn20, neut_vol20 = cross_sectional_preprocess(
            signal_date, raw_turn20, raw_vol20, all_data
        )
        if neut_turn20 is None:
            # Carry over NAV
            nav_history.append((signal_date, nav.copy()))
            continue

        # Double-sort grouping
        group_df = double_sort_groups(neut_turn20, neut_vol20, n_groups)
        if group_df is None:
            nav_history.append((signal_date, nav.copy()))
            continue

        # Determine entry and exit dates
        # Entry: first trading day after signal_date
        entry_candidates = trading_days[trading_days > signal_date]
        if entry_candidates.empty:
            break
        entry_date = entry_candidates.min()

        # Exit: last trading day of the entry month
        next_month_end = entry_date + pd.DateOffset(months=1, day=1) - pd.DateOffset(days=1)
        exit_candidates = trading_days[trading_days <= next_month_end]
        if exit_candidates.empty:
            break
        exit_date = exit_candidates.max()

        if entry_date >= exit_date:
            nav_history.append((signal_date, nav.copy()))
            continue

        # Previous trading day before exit (for limit-down check)
        exit_loc = trading_days.get_loc(exit_date)
        if exit_loc < 1:
            nav_history.append((signal_date, nav.copy()))
            continue
        prev_exit_date = trading_days[exit_loc - 1]

        # Build group -> stock list mapping
        group_stock_map = {}
        for gk in all_group_keys:
            group_stock_map[gk] = set()

        # a) Add new factor-assigned stocks to their groups
        for _, row in group_df.iterrows():
            stock = row['stock']
            gk = row['group_key']
            if stock not in all_locked_tickers:
                group_stock_map[gk].add(stock)

        # b) Handle locked stocks
        # Locked stocks: retained in original group + also assigned to new factor group
        if all_locked_tickers:
            # Re-assign locked stocks by current factor
            locked_in_factor = neut_turn20.index.intersection(pd.Index(list(all_locked_tickers)))
            locked_turn20 = neut_turn20.loc[locked_in_factor].dropna()
            locked_vol20 = neut_vol20.loc[locked_in_factor].dropna()
            common_locked = locked_turn20.index.intersection(locked_vol20.index)

            if len(common_locked) >= n_groups:
                locked_group_df = double_sort_groups(
                    locked_turn20.loc[common_locked],
                    locked_vol20.loc[common_locked],
                    n_groups
                )
                if locked_group_df is not None:
                    for _, row in locked_group_df.iterrows():
                        stock = row['stock']
                        new_gk = row['group_key']
                        group_stock_map[new_gk].add(stock)

            # Also keep in original group
            for stock, orig_gk in locked_stocks.items():
                group_stock_map[orig_gk].add(stock)

        # c) Buy-limit check: remove stocks that are limit-up at open
        for gk in all_group_keys:
            stocks_to_remove = set()
            for stock in group_stock_map[gk]:
                if stock in all_locked_tickers:
                    continue  # Locked stocks don't need buy check
                try:
                    close_prev = all_data['Close'].loc[signal_date, stock]
                    open_curr = all_data['Open'].loc[entry_date, stock]
                    if pd.isna(open_curr) or pd.isna(close_prev):
                        stocks_to_remove.add(stock)
                    elif open_curr > close_prev * 1.098:
                        stocks_to_remove.add(stock)
                except (KeyError, IndexError):
                    stocks_to_remove.add(stock)
            group_stock_map[gk] -= stocks_to_remove

        # d) Calculate returns for each group
        month_returns = {}
        for gk in all_group_keys:
            stocks = list(group_stock_map[gk])
            if not stocks:
                month_returns[gk] = 0.0
                continue

            # Get price data
            adj_start = all_data['AdjFactor'].loc[entry_date, stocks]
            adj_end = all_data['AdjFactor'].loc[exit_date, stocks]
            open_price = all_data['Open'].loc[entry_date, stocks]
            close_price = all_data['Close'].loc[exit_date, stocks]

            # Valid stocks: all four values must be non-NaN
            valid_mask = (
                adj_start.notna() & adj_end.notna() &
                open_price.notna() & close_price.notna()
            )
            valid_stocks = valid_mask[valid_mask].index.tolist()

            if not valid_stocks:
                month_returns[gk] = 0.0
                continue

            # Equal-weight return
            n = len(valid_stocks)
            stock_ret = (
                (close_price.loc[valid_stocks] * adj_end.loc[valid_stocks]) /
                (open_price.loc[valid_stocks] * adj_start.loc[valid_stocks])
            ) - 1
            month_returns[gk] = stock_ret.mean()

            # e) Sell-limit check (for next month's lock-in)
            close_end = all_data['Close'].loc[exit_date, valid_stocks]
            close_prev_end = all_data['Close'].loc[prev_exit_date, valid_stocks]
            is_limit_down = close_end < (close_prev_end * 0.902)

            for stock in is_limit_down[is_limit_down].index:
                newly_locked[stock] = gk

        # Update NAV
        for gk in all_group_keys:
            nav[gk] *= (1 + month_returns.get(gk, 0.0))

        nav_history.append((exit_date, nav.copy()))
        monthly_returns_history.append((exit_date, month_returns))
        processed_months += 1

        if processed_months % 12 == 0:
            print(f"  Processed {processed_months} months "
                  f"(through {exit_date.strftime('%Y-%m-%d')})")

    print(f"  Backtest complete: {processed_months} months processed.\n")
    return nav_history, monthly_returns_history, processed_months


# ============================================================
# 6. Annualized Return Calculation (PRD §3.5)
# ============================================================

def calculate_annualized_returns(nav_history, total_months):
    """
    Annualized Return: R = X^(12/N) - 1
    where X = final NAV, N = number of trading months.
    """
    print("Step 4: Calculating annualized returns...")

    if not nav_history or total_months == 0:
        print("  No data to calculate returns.")
        return None

    # Get final NAV for each group
    final_navs = nav_history[-1][1]

    n_groups = 10
    turn_labels = [f'T{i+1}' for i in range(n_groups)]
    vol_labels = [f'V{i+1}' for i in range(n_groups)]

    # Build matrix: rows=T1..T10, columns=V1..V10
    matrix = pd.DataFrame(index=turn_labels, columns=vol_labels, dtype=float)

    for t in turn_labels:
        for v in vol_labels:
            gk = f'{t}_{v}'
            final_nav = final_navs.get(gk, 1.0)
            if final_nav > 0:
                ann_ret = final_nav ** (12.0 / total_months) - 1
            else:
                ann_ret = -1.0
            matrix.loc[t, v] = ann_ret * 100  # Store as percentage

    print("  Annualized return matrix computed.")
    print(f"  Range: {matrix.min().min():.2f}% ~ {matrix.max().max():.2f}%\n")
    return matrix


# ============================================================
# 7. Output Generation (PRD §4)
# ============================================================

def generate_outputs(ann_ret_matrix, output_path):
    """
    Generate CSV and heatmap PNG per PRD §4.1 and §4.2.
    """
    print("=" * 60)
    print("Step 5: Generating outputs...")
    print("=" * 60)

    output_path.mkdir(exist_ok=True)

    # --- 4.1 CSV ---
    csv_path = output_path / 'annualized_return_matrix.csv'
    formatted_matrix = ann_ret_matrix.round(2)
    formatted_matrix.to_csv(csv_path, encoding='utf-8-sig')
    print(f"  Saved CSV: {csv_path}")

    # --- 4.2 Heatmap PNG ---
    png_path = output_path / 'annualized_return_heatmap_vol20_first.png'

    try:
        plt.rcParams['font.sans-serif'] = ['SimHei']
        plt.rcParams['axes.unicode_minus'] = False
    except Exception:
        print("  Warning: Chinese font 'SimHei' not found.")

    # Build custom colormap: #5A8AC6 (min/blue) -> white (mid) -> #F8696B (max/red)
    color_min = '#5A8AC6'  # Blue - smallest value
    color_mid = '#FFFFFF'  # White - middle
    color_max = '#F8696B'  # Red - largest value
    cmap = mcolors.LinearSegmentedColormap.from_list(
        'custom_diverging', [color_min, color_mid, color_max], N=256
    )

    # Determine symmetric vmin/vmax around center for uniform gradient
    data_values = ann_ret_matrix.values.astype(float)
    data_center = np.nanmean(data_values)
    data_max_dev = max(
        abs(np.nanmax(data_values) - data_center),
        abs(np.nanmin(data_values) - data_center)
    )
    vmin = data_center - data_max_dev
    vmax = data_center + data_max_dev

    fig, ax = plt.subplots(figsize=(14, 10))

    # Build annotation labels with "%" suffix
    annot_labels = ann_ret_matrix.astype(float).applymap(lambda x: f'{x:.2f}%')

    sns.heatmap(
        ann_ret_matrix.astype(float),
        annot=annot_labels, fmt='', cmap=cmap,
        vmin=vmin, vmax=vmax,
        center=data_center,
        linewidths=0.5, linecolor='gray',
        cbar_kws={'label': 'Annualized Return (%)'},
        ax=ax
    )

    ax.set_title('Vol20 与 Turn20 双重分组年化收益热力图 (先Vol20后Turn20)', fontsize=16, pad=15)
    ax.set_xlabel('Vol20 Group (V1=lowest, V10=highest)', fontsize=12)
    ax.set_ylabel('Turn20 Group (T1=lowest, T10=highest)', fontsize=12)

    # T1 on top, T10 on bottom (default heatmap order)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)

    fig.tight_layout()
    plt.savefig(png_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved heatmap: {png_path}")
    print("  Output generation complete.\n")


# ============================================================
# 8. Main Orchestration
# ============================================================

def main():
    BASE_DIR = Path(__file__).resolve().parent
    DATA_PATH = BASE_DIR / 'data'
    OUTPUT_PATH = BASE_DIR / 'output'

    print("\n" + "#" * 60)
    print("# Vol20 x Turn20 Double-Sort 100-Group Analysis")
    print("# (Sort by Vol20 first, then Turn20 within each group)")
    print("# Period: 2006-01-01 to 2025-08-31")
    print("#" * 60 + "\n")

    # 1. Load data
    all_data = load_data(DATA_PATH)

    # 2. Calculate raw factors
    print("=" * 60)
    print("Step 2: Calculating raw factors...")
    print("=" * 60)
    raw_turn20 = calculate_turn20(all_data)
    raw_vol20 = calculate_vol20(all_data)

    # 3. Run backtest
    nav_history, monthly_returns_history, total_months = run_backtest(
        raw_turn20, raw_vol20, all_data
    )

    if total_months == 0:
        print("ERROR: Backtest produced no results. Exiting.")
        return

    # 4. Calculate annualized returns
    ann_ret_matrix = calculate_annualized_returns(nav_history, total_months)
    if ann_ret_matrix is None:
        print("ERROR: Failed to calculate annualized returns. Exiting.")
        return

    # 5. Generate outputs
    generate_outputs(ann_ret_matrix, OUTPUT_PATH)

    # Summary
    print("=" * 60)
    print("EXECUTION COMPLETE")
    print("=" * 60)
    print(f"Total trading months: {total_months}")
    print(f"Output directory: {OUTPUT_PATH}")
    print("\nAnnualized Return Matrix (%):")
    print(ann_ret_matrix.round(2).to_string())
    print()


if __name__ == '__main__':
    main()
