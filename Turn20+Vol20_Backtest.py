# -*- coding: utf-8 -*-
"""
This script performs a backtest of the Turn20+Vol20 combined factor.
The factor is calculated as: Z(Turn20) + Z(Vol20), where Z is cross-sectional standardization.
"""

import pandas as pd
import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt
from pathlib import Path
import warnings
import matplotlib.dates as mdates

# Suppress warnings
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)


def load_data(data_path):
    """
    Loads all specified data files, including Turn for the combined factor.
    Aligns all dataframes to a common index and columns based on the 'Close' price data.
    """
    print("Loading and aligning data...")
    
    file_mapping = {
        'Turn': 'BasicFactor_S_Dq_Turn.txt',  # Added for Turn20
        'MV': 'BasicFactor_DqMV.txt',
        'Open': 'BasicFactor_Open.txt',
        'Close': 'BasicFactor_Close.txt',
        'AdjFactor': 'BasicFactor_AdjFactor.txt',
        'isST': 'BasicFactor_isST.txt',
        'StockHalt': 'BasicFactor_StockHaltDay.txt',
        'ListedTime': 'BasicFactor_ListedTime.txt',
        'UpDownLimit': 'BasicFactor_Up_Down_Limit_Status.txt',
    }

    data_dict = {}

    def read_and_prepare(file_path):
        """Helper to read feather and set datetime index."""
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

    for key, filename in file_mapping.items():
        file_path = data_path / filename
        if not file_path.exists():
            raise FileNotFoundError(f"Required data file not found: {file_path}")
        data_dict[key] = read_and_prepare(file_path)
        print(f"Loaded {key} from {filename}")

    master_index = data_dict['Close'].index
    master_columns = data_dict['Close'].columns
    
    for key in data_dict:
        if key != 'Close':
            data_dict[key] = data_dict[key].reindex(index=master_index, columns=master_columns)
            print(f"Aligned {key} to Close data shape.")
            
    print("Data loading and alignment complete.")
    return data_dict


def calculate_vol20(all_data):
    """
    Calculates the Vol20 factor: past 20-day standard deviation of daily returns.
    """
    print("Calculating raw Vol20 factor...")
    close_prices = all_data['Close']
    adj_factors = all_data['AdjFactor']
    adjusted_close = close_prices * adj_factors
    daily_returns = adjusted_close.pct_change()
    raw_vol20 = daily_returns.rolling(window=20, min_periods=11).std()
    print("Raw Vol20 factor calculation complete.")
    return raw_vol20


def calculate_turn20(all_data):
    """
    Calculates the Turn20 factor: past 20-day mean of daily turnover.
    """
    print("Calculating raw Turn20 factor...")
    turn_data = all_data['Turn']
    raw_turn20 = turn_data.rolling(window=20, min_periods=11).mean()
    print("Raw Turn20 factor calculation complete.")
    return raw_turn20


def cross_sectional_preprocessing(factor_date, raw_turn20, raw_vol20, all_data):
    """
    Performs cross-sectional preprocessing for the combined Turn20+Vol20 factor.
    1. Combines factors: Standardizes Turn20 and Vol20, then sums them up.
    2. Universe Filtering
    3. MV Cleaning
    4. Size Neutralization on the combined factor.
    """
    # Slicing data for the given date
    turn20_series_raw = raw_turn20.loc[factor_date]
    vol20_series_raw = raw_vol20.loc[factor_date]
    mv_series_raw = all_data['MV'].loc[factor_date]
    
    # --- 1. Universe Filtering (based on availability of BOTH factors) ---
    initial_universe = turn20_series_raw.dropna().index.intersection(vol20_series_raw.dropna().index)
    if initial_universe.empty:
        return None
    
    date_loc = all_data['Close'].index.get_loc(factor_date)
    if date_loc < 21: return None 
    lookback_window_dates = all_data['Close'].index[date_loc - 21 : date_loc + 1]

    valid_universe = initial_universe[~initial_universe.str.endswith('.BJ')]
    
    st_data = all_data['isST'].loc[lookback_window_dates, valid_universe]
    st_days = st_data.sum(axis=0)
    total_days_in_window = len(lookback_window_dates)
    non_st_days = total_days_in_window - st_days
    is_st_for_month = st_days > non_st_days
    valid_universe = valid_universe[~is_st_for_month]

    halt_data = all_data['StockHalt'].loc[lookback_window_dates, valid_universe]
    halt_days = halt_data.sum(axis=0)
    non_halt_days = total_days_in_window - halt_days
    is_halt_for_month = halt_days > non_halt_days
    valid_universe = valid_universe[~is_halt_for_month]

    if not valid_universe.empty:
        listed_time_series = all_data['ListedTime'].loc[factor_date]
        listed_check = listed_time_series.loc[valid_universe]
        new_stock_flag = listed_check < 60
        valid_universe = valid_universe[~new_stock_flag]

    turn20_series = turn20_series_raw.loc[valid_universe].copy()
    vol20_series = vol20_series_raw.loc[valid_universe].copy()
    mv_series = mv_series_raw.loc[valid_universe].copy()

    combined_data_for_na_check = pd.concat([turn20_series, vol20_series, mv_series], axis=1).dropna()
    if combined_data_for_na_check.empty:
        return None
    
    turn20_series = combined_data_for_na_check.iloc[:, 0]
    vol20_series = combined_data_for_na_check.iloc[:, 1]
    mv_series = combined_data_for_na_check.iloc[:, 2]

    # --- 2. Factor Standardization and Combination ---
    def winsorize_3mad(series):
        median = series.median()
        mad = (series - median).abs().median()
        upper = median + 3 * 1.4826 * mad
        lower = median - 3 * 1.4826 * mad
        return series.clip(lower=lower, upper=upper)

    turn20_cleaned = winsorize_3mad(turn20_series)
    vol20_cleaned = winsorize_3mad(vol20_series)

    norm_turn20 = (turn20_cleaned - turn20_cleaned.mean()) / turn20_cleaned.std()
    norm_vol20 = (vol20_cleaned - vol20_cleaned.mean()) / vol20_cleaned.std()

    combined_factor = (norm_turn20 + norm_vol20).dropna()

    if combined_factor.empty:
        return None

    # --- 3. MV Cleaning & Size Neutralization ---
    mv_series_aligned = mv_series.loc[combined_factor.index]
    clipped_mv = winsorize_3mad(mv_series_aligned)
    clipped_mv = clipped_mv.fillna(clipped_mv.mean())
    
    common_index_for_neutralization = combined_factor.index.intersection(clipped_mv.index)
    if common_index_for_neutralization.empty:
        return None

    Y = combined_factor.loc[common_index_for_neutralization]
    X_mv = np.log(clipped_mv.loc[common_index_for_neutralization])
    
    X = sm.add_constant(X_mv)

    try:
        model = sm.OLS(Y, X).fit()
        neutralized_factor = model.resid
    except ValueError:
        return None
    
    return neutralized_factor


def run_backtest(raw_turn20, raw_vol20, all_data, start_date='2014-01-01', end_date='2025-08-31'):
    """
    Runs the monthly backtesting engine for the combined factor.
    """
    print("Running backtest for combined factor...")

    trading_days = all_data['Close'].index
    
    all_month_ends = pd.date_range(start=trading_days.min(), end=trading_days.max(), freq='M')
    signal_dates = []
    for me in all_month_ends:
        valid_signal_date = trading_days[trading_days <= me].max()
        if pd.notna(valid_signal_date) and pd.to_datetime(start_date) <= valid_signal_date <= pd.to_datetime(end_date):
            signal_dates.append(valid_signal_date)
    signal_dates = pd.to_datetime(signal_dates)

    if signal_dates.empty:
        print("No valid signal dates found within the backtest period.")
        return None, None

    num_groups = 10
    group_names = [f'G{i+1}' for i in range(num_groups)]
    ls_name = 'L-S'
    all_portfolios = group_names + [ls_name]
    
    initial_nav_date = signal_dates[0] - pd.DateOffset(days=1)
    nav_series = pd.DataFrame(index=[initial_nav_date], columns=all_portfolios, dtype=float)
    nav_series.loc[initial_nav_date] = 1.0
    
    monthly_returns = {}
    
    all_currently_locked_tickers = set() 
    original_locked_group_map = {} 
    current_month_newly_locked_map = {}

    for i, signal_date in enumerate(signal_dates):
        print(f"Processing signal date: {signal_date.strftime('%Y-%m-%d')}")
        
        all_currently_locked_tickers = set(current_month_newly_locked_map.keys())
        original_locked_group_map = current_month_newly_locked_map.copy()
        current_month_newly_locked_map = {}
        
        neutralized_factor = cross_sectional_preprocessing(signal_date, raw_turn20, raw_vol20, all_data)
        if neutralized_factor is None or neutralized_factor.empty:
            print(f"No valid factor for {signal_date}, carrying over previous NAV.")
            nav_series.loc[signal_date] = nav_series.iloc[-1]
            continue
            
        factor_no_na = neutralized_factor.dropna().sort_values()
        
        if factor_no_na.empty or len(factor_no_na) < num_groups:
            print(f"Not enough valid factors for grouping on {signal_date}, carrying over previous NAV.")
            nav_series.loc[signal_date] = nav_series.iloc[-1]
            continue

        try:
            groups = pd.qcut(factor_no_na, num_groups, labels=group_names, duplicates='drop')
        except ValueError as e: 
            print(f"Grouping failed for {signal_date}: {e}, carrying over previous NAV.")
            nav_series.loc[signal_date] = nav_series.iloc[-1]
            continue

        trade_month_start_locs = trading_days[trading_days > signal_date]
        if trade_month_start_locs.empty:
            print(f"No entry date found after {signal_date}, ending backtest.")
            break
        
        entry_date = trade_month_start_locs.min()
        
        next_month_calendar_end = entry_date + pd.DateOffset(months=1, day=1) - pd.DateOffset(days=1)
        
        exit_date_candidates = trading_days[trading_days <= next_month_calendar_end]
        if exit_date_candidates.empty:
            print(f"No exit date found for month starting {entry_date}, ending backtest.")
            break
        exit_date = exit_date_candidates.max()

        if entry_date >= exit_date: 
            print(f"Entry date {entry_date} is on or after exit date {exit_date}, carrying over previous NAV.")
            nav_series.loc[signal_date] = nav_series.iloc[-1]
            continue

        exit_date_loc_in_trading_days = all_data['Close'].index.get_loc(exit_date)
        if exit_date_loc_in_trading_days == 0:
            print(f"No previous trading day for exit_date {exit_date}, carrying over previous NAV.")
            nav_series.loc[signal_date] = nav_series.iloc[-1]
            continue
        prev_exit_date = all_data['Close'].index[exit_date_loc_in_trading_days - 1]

        group_returns = {}
        
        for g_name in group_names:
            new_targets_factor_assigned = set(groups[groups == g_name].index.tolist())
            locked_from_this_group_originally = {s for s, orig_g in original_locked_group_map.items() if orig_g == g_name}
            reassigned_locked_stocks_by_current_factor = set()
            
            if all_currently_locked_tickers:
                locked_stocks_current_neutralized_factor = neutralized_factor.loc[neutralized_factor.index.intersection(pd.Index(list(all_currently_locked_tickers)))].dropna()
                if not locked_stocks_current_neutralized_factor.empty:
                    if len(locked_stocks_current_neutralized_factor) >= num_groups:
                        try:
                            locked_groups_current_factor = pd.qcut(locked_stocks_current_neutralized_factor.sort_values(), num_groups, labels=group_names, duplicates='drop')
                            reassigned_locked_stocks_by_current_factor = set(locked_groups_current_factor[locked_groups_current_factor == g_name].index.tolist())
                        except ValueError:
                            pass
            
            truly_new_to_group_targets = (new_targets_factor_assigned - all_currently_locked_tickers)
            buyable_stocks_this_group = []
            if truly_new_to_group_targets:
                close_on_signal_date_new_targets = all_data['Close'].loc[signal_date, list(truly_new_to_group_targets)]
                open_on_entry_date_new_targets = all_data['Open'].loc[entry_date, list(truly_new_to_group_targets)]
                valid_buy_check_stocks = close_on_signal_date_new_targets.index.intersection(open_on_entry_date_new_targets.index)
                if not valid_buy_check_stocks.empty:
                    close_filtered = close_on_signal_date_new_targets.loc[valid_buy_check_stocks]
                    open_filtered = open_on_entry_date_new_targets.loc[valid_buy_check_stocks]
                    is_limit_up_new_targets = (open_filtered > (close_filtered * 1.098)) | (open_filtered.isna())
                    buyable_stocks_this_group = [s for s, is_up in is_limit_up_new_targets.items() if not is_up]
            
            actual_stocks_in_this_group_for_returns = sorted(list(
                set(buyable_stocks_this_group) | 
                locked_from_this_group_originally | 
                reassigned_locked_stocks_by_current_factor
            ))
            
            if not actual_stocks_in_this_group_for_returns:
                group_returns[g_name] = 0.0
                continue
            
            adj_factor_start_all = all_data['AdjFactor'].loc[entry_date, actual_stocks_in_this_group_for_returns]
            adj_factor_end_all = all_data['AdjFactor'].loc[exit_date, actual_stocks_in_this_group_for_returns]
            open_price_all = all_data['Open'].loc[entry_date, actual_stocks_in_this_group_for_returns]
            close_price_all = all_data['Close'].loc[exit_date, actual_stocks_in_this_group_for_returns]
            
            valid_for_return_calc = (
                adj_factor_start_all.notna() & adj_factor_end_all.notna() &
                open_price_all.notna() & close_price_all.notna()
            )
            valid_tickers = valid_for_return_calc[valid_for_return_calc].index.tolist()
            
            if not valid_tickers:
                group_returns[g_name] = 0.0
                continue
            
            adj_factor_start = adj_factor_start_all.loc[valid_tickers]
            adj_factor_end = adj_factor_end_all.loc[valid_tickers]
            open_price = open_price_all.loc[valid_tickers]
            close_price = close_price_all.loc[valid_tickers]
            valid_weights = pd.Series(1.0 / len(valid_tickers), index=valid_tickers)
            start_val = open_price * adj_factor_start
            end_val = close_price * adj_factor_end
            stock_returns = (end_val / start_val - 1)
            group_returns[g_name] = (valid_weights * stock_returns).sum()

            close_end = all_data['Close'].loc[exit_date, valid_tickers]
            close_prev_end = all_data['Close'].loc[prev_exit_date, valid_tickers]
            valid_sell_check_stocks = close_end.index.intersection(close_prev_end.index)
            if not valid_sell_check_stocks.empty:
                close_end_filtered = close_end.loc[valid_sell_check_stocks]
                close_prev_end_filtered = close_prev_end.loc[valid_sell_check_stocks]
                is_limit_down = (close_end_filtered < (close_prev_end_filtered * 0.902)) | (close_end_filtered.isna())
                for stock in valid_sell_check_stocks:
                    if is_limit_down.get(stock, False):
                        current_month_newly_locked_map[stock] = g_name 
        
        returns_this_month = pd.Series(group_returns)
        monthly_returns[exit_date] = returns_this_month
        
        last_nav_date = nav_series.index.max()
        last_nav = nav_series.loc[last_nav_date]
        new_nav_row = last_nav.copy()
        
        for g_name in group_names:
            new_nav_row[g_name] *= (1 + returns_this_month.get(g_name, 0.0))
        
        ls_return = returns_this_month.get('G1', 0.0) - returns_this_month.get('G10', 0.0)
        new_nav_row[ls_name] *= (1 + ls_return)
        
        nav_series.loc[exit_date] = new_nav_row

    print("Backtest finished.")
    nav_series.index.name = 'Date'
    monthly_returns_df = pd.DataFrame.from_dict(monthly_returns, orient='index')
    
    return nav_series, monthly_returns_df


def calculate_performance_metrics(nav_series, monthly_returns_df, raw_turn20, raw_vol20, all_data, start_date='2014-01-01', end_date='2025-08-31'):
    """
    Calculates and returns a dictionary of performance metrics for the combined factor.
    """
    print("Calculating performance metrics for combined factor...")
    metrics = {}
    
    if 'L-S' not in nav_series.columns or nav_series['L-S'].empty:
        print("L-S portfolio NAV not available for metric calculation.")
        return metrics

    ls_nav = nav_series['L-S']
    initial_date_for_dd = nav_series.index[0] - pd.DateOffset(days=1)
    ls_nav_for_dd = pd.concat([pd.Series([1.0], index=[initial_date_for_dd]), ls_nav])
        
    ls_monthly_returns = ls_nav.pct_change().dropna()
    
    total_months = len(ls_monthly_returns)
    if total_months > 0:
        final_nav_for_return = ls_nav.iloc[-1]
        annualized_return = (final_nav_for_return)**(12 / total_months) - 1
        annualized_volatility = ls_monthly_returns.std() * np.sqrt(12)
        metrics['Annualized Return'] = annualized_return
        metrics['Annualized Volatility'] = annualized_volatility
        metrics['Information Ratio'] = annualized_return / annualized_volatility if annualized_volatility != 0 else 0.0
        metrics['Win Rate'] = (ls_monthly_returns > 0).sum() / total_months
        cumulative_max = ls_nav_for_dd.cummax()
        drawdown = (ls_nav_for_dd - cumulative_max) / cumulative_max
        metrics['Max Drawdown'] = drawdown.min()
    else:
        metrics.update({k: 0.0 for k in ['Annualized Return', 'Annualized Volatility', 'Information Ratio', 'Win Rate', 'Max Drawdown']})

    trading_days = all_data['Close'].index
    all_month_ends = pd.date_range(start=trading_days.min(), end=trading_days.max(), freq='M')
    ic_signal_dates = [trading_days[trading_days <= me].max() for me in all_month_ends if pd.notna(trading_days[trading_days <= me].max()) and pd.to_datetime(start_date) <= trading_days[trading_days <= me].max() <= pd.to_datetime(end_date)]
    ic_signal_dates = pd.to_datetime(ic_signal_dates)

    ic_list, rank_ic_list = [], []

    for signal_date in ic_signal_dates:
        factor = cross_sectional_preprocessing(signal_date, raw_turn20, raw_vol20, all_data)
        if factor is None or factor.empty: continue
            
        trade_month_start_locs = trading_days[trading_days > signal_date]
        if trade_month_start_locs.empty: continue
        entry_date = trade_month_start_locs.min()
        
        next_month_calendar_end = entry_date + pd.DateOffset(months=1, day=1) - pd.DateOffset(days=1)
        exit_date_candidates = trading_days[trading_days <= next_month_calendar_end]
        if exit_date_candidates.empty: continue
        exit_date = exit_date_candidates.max()

        if entry_date >= exit_date: continue
        
        common_tickers_for_ic = factor.index.intersection(all_data['Close'].columns)
        if common_tickers_for_ic.empty: continue

        adj_factor_start = all_data['AdjFactor'].loc[entry_date, common_tickers_for_ic]
        adj_factor_end = all_data['AdjFactor'].loc[exit_date, common_tickers_for_ic]
        open_price = all_data['Open'].loc[entry_date, common_tickers_for_ic]
        close_price = all_data['Close'].loc[exit_date, common_tickers_for_ic]
        
        valid_for_ic_returns = (adj_factor_start.notna() & adj_factor_end.notna() & open_price.notna() & close_price.notna())
        valid_ic_tickers = common_tickers_for_ic[valid_for_ic_returns.values]

        if len(valid_ic_tickers) < 2: continue

        returns = ((close_price.loc[valid_ic_tickers] * adj_factor_end.loc[valid_ic_tickers]) / (open_price.loc[valid_ic_tickers] * adj_factor_start.loc[valid_ic_tickers])) - 1
        
        final_common_for_ic = factor.loc[valid_ic_tickers].index.intersection(returns.dropna().index)

        if len(final_common_for_ic) > 1:
            aligned_factor = factor.loc[final_common_for_ic]
            aligned_returns = returns.loc[final_common_for_ic]
            ic_list.append(aligned_factor.corr(aligned_returns))
            rank_ic_list.append(aligned_factor.rank().corr(aligned_returns.rank()))
            
    ic_s, rank_ic_s = pd.Series(ic_list), pd.Series(rank_ic_list)
    metrics['Monthly IC Mean'] = ic_s.mean()
    metrics['Annualized ICIR'] = (ic_s.mean() / ic_s.std()) * np.sqrt(12) if ic_s.std() != 0 else 0.0
    metrics['Monthly RankIC Mean'] = rank_ic_s.mean()
    metrics['Annualized RankICIR'] = (rank_ic_s.mean() / rank_ic_s.std()) * np.sqrt(12) if rank_ic_s.std() != 0 else 0.0
    
    print("Performance metrics calculation complete.")
    return metrics


def generate_output_files(nav_series, metrics, output_path):
    """
    Generates all output files, updated for the combined factor.
    """
    print("Generating output files...")

    nav_path = output_path / 'cumulative_net_values.csv'
    nav_series.to_csv(nav_path)
    print(f"Saved cumulative net values to {nav_path}")

    metrics_path = output_path / 'metrics.csv'
    prd_metric_names = {'Annualized Return': '年化收益率', 'Annualized Volatility': '年化波动率', 'Information Ratio': '信息比率', 'Win Rate': '月度胜率', 'Max Drawdown': '最大回撤', 'Monthly IC Mean': '月度 IC 均值', 'Annualized ICIR': '年化 ICIR', 'Monthly RankIC Mean': '月度 RankIC 均值', 'Annualized RankICIR': '年化 RankICIR'}
    formatted_metrics = {prd_name: f"{metrics[key]:.2%}" if key in ['Annualized Return', 'Annualized Volatility', 'Win Rate', 'Max Drawdown'] else f"{metrics[key]:.3f}" if 'IC' in key and 'ICIR' not in key else f"{metrics[key]:.2f}" for key, prd_name in prd_metric_names.items() if key in metrics}
    pd.DataFrame.from_dict(formatted_metrics, orient='index', columns=['Value']).rename_axis('Metric').to_csv(metrics_path, encoding='utf-8-sig')
    print(f"Saved performance metrics to {metrics_path}")

    plot_path = output_path / 'Turn20+Vol20_performance.png'
    try:
        plt.rcParams['font.sans-serif'] = ['SimHei']
        plt.rcParams['axes.unicode_minus'] = False
    except Exception as e:
        print(f"Warning: Chinese font 'SimHei' not found. Plot may not display correctly. Error: {e}")

    color_palette = {'G1': '#c00000', 'G2': '#ff0000', 'G3': '#ffc000', 'G4': '#ffff00', 'G5': '#95d74f', 'G6': '#00b54f', 'G7': '#37c3f7', 'G8': '#378dd1', 'G9': '#37497f', 'G10': '#7936ac'}
    fig, ax1 = plt.subplots(figsize=(16, 9))

    for group, color in color_palette.items():
        if group in nav_series.columns:
            ax1.plot(nav_series.index, nav_series[group], color=color, label=group)
    
    ax1.set_xlabel('日期')
    ax1.set_ylabel('分组累计净值')
    ax1.legend(loc='upper left')
    ax1.grid(axis='y', linestyle='--', alpha=0.7)
    
    ax2 = ax1.twinx()
    if 'L-S' in nav_series.columns:
        ax2.plot(nav_series.index, nav_series['L-S'], color='#898989', linestyle='--', label='Group 1 - Group 10 (右轴)')
    ax2.set_ylabel('多空对冲累计净值 (右轴)')
    ax2.legend(loc='upper right')

    ax1.yaxis.set_major_locator(plt.MaxNLocator(8))
    ax2.yaxis.set_major_locator(plt.MaxNLocator(8))
    
    ax1.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=10, maxticks=15))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    plt.setp(ax1.get_xticklabels(), rotation=90, ha='center')

    plt.title('传统换手率(Turn20)+波动率(Vol20)因子 的 10 分组及多空对冲净值走势', fontsize=16)
    
    fig.tight_layout()
    plt.savefig(plot_path)
    print(f"Saved performance plot to {plot_path}")


def main():
    """
    Main orchestration function for the combined Turn20+Vol20 factor backtest.
    """
    BASE_DIR = Path(__file__).resolve().parent
    DATA_PATH = BASE_DIR / 'data'
    OUTPUT_PATH = BASE_DIR / 'output'
    OUTPUT_PATH.mkdir(exist_ok=True)

    print("Script execution started.")
    all_data = load_data(DATA_PATH)
    if not all_data:
        print("Failed to load data. Exiting.")
        return
    
    raw_turn20 = calculate_turn20(all_data)
    raw_vol20 = calculate_vol20(all_data)
    if raw_turn20 is None or raw_vol20 is None:
        print("Failed to calculate raw factors. Exiting.")
        return

    nav_series, monthly_returns = run_backtest(raw_turn20, raw_vol20, all_data)
    
    if nav_series is None or monthly_returns is None:
        print("Backtest failed to produce results.")
        return
    print("Backtest complete. Final NAV values:")
    print(nav_series.tail())

    metrics = calculate_performance_metrics(nav_series, monthly_returns, raw_turn20, raw_vol20, all_data)
    
    if not metrics:
        print("Failed to calculate performance metrics.")
        return
    print("Performance Metrics:")
    for key, value in metrics.items():
        if isinstance(value, float):
             print(f"- {key}: {value:.4f}")
        else:
             print(f"- {key}: {value}")

    generate_output_files(nav_series, metrics, OUTPUT_PATH)

    print("Script execution finished successfully.")


if __name__ == "__main__":
    main()
