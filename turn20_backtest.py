# -*- coding: utf-8 -*-
"""
This script performs a backtest of the Turn20 factor as specified in the PRD and AI Implementation Spec.
"""

import pandas as pd
import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt
import os
from pathlib import Path
import warnings


# Suppress warnings from statsmodels
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)


def load_data(data_path):
    """
    Loads all specified data files from the data_path, converting them from Feather format.
    Aligns all dataframes to a common index and columns based on the 'Close' price data.
    """
    print("Loading and aligning data...")
    
    # Mapping from PRD variable names to filenames
    file_mapping = {
        'Turn': 'BasicFactor_S_Dq_Turn.txt',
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
        # Handle inconsistent date column names ('time' or 'index')
        if 'time' in df.columns:
            date_col = 'time'
        elif 'index' in df.columns:
            date_col = 'index'
        else:
            raise ValueError(f"Date column not found in {file_path.name}")
        
        df[date_col] = pd.to_datetime(df[date_col].astype(str), format='%Y%m%d')
        df = df.set_index(date_col)
        return df

    # Load all files
    for key, filename in file_mapping.items():
        file_path = data_path / filename
        if not file_path.exists():
            raise FileNotFoundError(f"Required data file not found: {file_path}")
        data_dict[key] = read_and_prepare(file_path)
        print(f"Loaded {key} from {filename}")

    # Use 'Close' data as the master reference for alignment
    master_index = data_dict['Close'].index
    master_columns = data_dict['Close'].columns
    
    # Align all other dataframes
    for key in data_dict:
        if key != 'Close':
            data_dict[key] = data_dict[key].reindex(index=master_index, columns=master_columns)
            print(f"Aligned {key} to Close data shape.")
            
    print("Data loading and alignment complete.")
    return data_dict


def calculate_turn20(turn_data):
    """
    Calculates the 20-day rolling average of turnover.
    Applies the validity rule (NaN if < 11 valid days).
    """
    print("Calculating raw Turn20 factor...")
    # 20-day rolling arithmetic mean, requiring at least 11 valid observations.
    raw_turn20 = turn_data.rolling(window=20, min_periods=11).mean()
    print("Raw Turn20 factor calculation complete.")
    return raw_turn20


def cross_sectional_preprocessing(factor_date, raw_factor, all_data):
    """
    Performs cross-sectional preprocessing for a given date:
    1. Universe Filtering
    2. MV Cleaning (3-MAD Winsorization)
    3. Size Neutralization (OLS Regression)
    
    Args:
        factor_date: The specific date for which to process the factor.
        raw_factor: DataFrame of the raw factor values.
        all_data: Dictionary containing all loaded DataFrames.

    Returns:
        A pandas Series with the final, neutralized factor for the given date,
        or None if processing is not possible.
    """
    # Slicing data for the given date
    factor_series = raw_factor.loc[factor_date]
    mv_series = all_data['MV'].loc[factor_date]
    listed_time_series = all_data['ListedTime'].loc[factor_date]

    # --- 1. Universe Filtering ---
    
    # Get the 22-trading-day window for ST and Halt checks
    date_loc = all_data['Close'].index.get_loc(factor_date)
    if date_loc < 21:
        return None # Not enough history
    lookback_window = all_data['Close'].index[date_loc - 21 : date_loc + 1]

    # Exclude .BJ stocks
    valid_universe = factor_series.index[~factor_series.index.str.endswith('.BJ')]
    
    # Exclude ST stocks
    st_data = all_data['isST'].loc[lookback_window, valid_universe]
    is_st_flag = st_data.sum(axis=0) > (len(lookback_window) * 0.5)
    valid_universe = valid_universe[~is_st_flag]

    # Exclude Halted stocks
    halt_data = all_data['StockHalt'].loc[lookback_window, valid_universe]
    is_halt_flag = halt_data.sum(axis=0) > (len(lookback_window) * 0.5)
    valid_universe = valid_universe[~is_halt_flag]

    # Exclude New Stocks
    new_stock_flag = listed_time_series[valid_universe] < 60
    valid_universe = valid_universe[~new_stock_flag]

    # Filter all series to the valid universe
    factor_series = factor_series[valid_universe]
    mv_series = mv_series[valid_universe]
    
    if factor_series.empty: # Check if factor_series is empty after universe filtering
        return None

    # --- 2. MV (Market Value) Cleaning ---
    # Apply to mv_series before combining, so missing values can be filled
    # 3-MAD Winsorization
    median = mv_series.median()
    mad = (mv_series - median).abs().median()
    upper_bound = median + 3 * 1.4826 * mad
    lower_bound = median - 3 * 1.4826 * mad
    clipped_mv = mv_series.clip(lower=lower_bound, upper=upper_bound)

    # Missing Value Fill: fill after winsorization but before regression if any NaN remain
    clipped_mv = clipped_mv.fillna(clipped_mv.mean())
    
    # Drop stocks with NaN factor for the regression, now that MV is clean
    valid_data = pd.concat([factor_series, clipped_mv], axis=1, keys=['factor', 'mv']).dropna()


    # --- 3. Size Neutralization ---
    Y = valid_data['factor']
    X = np.log(valid_data['mv'])
    X = sm.add_constant(X) # Add intercept

    # Model: Y = a + b*X + e
    model = sm.OLS(Y, X).fit()
    
    # Final Factor is the residual
    neutralized_factor = model.resid
    
    return neutralized_factor


def run_backtest(raw_factor, all_data, start_date='2006-01-01', end_date='2025-08-31'):
    """
    Runs the monthly backtesting engine.
    - Iterates through months, processing factors at each month-end.
    - Groups stocks into 10 deciles based on the factor.
    - Calculates portfolio returns for each group and a long-short strategy.
    - Handles trading limits (buy-side and sell-side lock-ins).
    - Generates NAV series for all portfolios.
    """
    print("Running backtest...")

    # --- 1. Setup and Initialization ---
    
    # Get all available trading days
    trading_days = all_data['Close'].index
    
    # Identify month-end signal dates within the specified range
    signal_dates = trading_days.to_series().resample('M').last()
    signal_dates = signal_dates[(signal_dates >= pd.to_datetime(start_date)) & (signal_dates <= pd.to_datetime(end_date))]
    
    # Initialize state variables
    num_groups = 10
    group_names = [f'G{i+1}' for i in range(num_groups)]
    ls_name = 'L-S'
    all_portfolios = group_names + [ls_name]
    
    # NAV (Net Asset Value) DataFrame
    nav_series = pd.DataFrame(index=pd.to_datetime([signal_dates.index[0] - pd.DateOffset(days=1)]) , columns=all_portfolios, dtype=float)
    nav_series.iloc[0] = 1.0
    
    monthly_returns = {}
    # This set stores all tickers that are currently locked (from previous month's limit-down)
    all_currently_locked_tickers = set() 
    # This dictionary stores {stock_ticker: original_group_name_when_locked_in_previous_month}
    # This is crucial for the "retained in original group" part of the PRD
    original_locked_group_map = {} 

    # For capturing stocks that become locked in the *current* month
    # This will update `all_currently_locked_tickers` and `original_locked_group_map` for the *next* month
    current_month_newly_locked_map = {}


    # --- 2. Main Monthly Backtesting Loop ---
    for signal_date in signal_dates:
        # At the start of a new month, update the locked stock lists from previous month's lock-ins
        all_currently_locked_tickers = set(current_month_newly_locked_map.keys())
        original_locked_group_map = current_month_newly_locked_map.copy()
        current_month_newly_locked_map = {} # Reset for current month's lock-ins
        
        # --- a. Get Factor ---
        neutralized_factor = cross_sectional_preprocessing(signal_date, raw_factor, all_data)
        if neutralized_factor is None or neutralized_factor.empty:
            # If no factor, carry over previous month's NAV
            nav_series.loc[signal_date] = nav_series.iloc[-1]
            continue
            
        # --- b. Grouping ---
        factor_no_na = neutralized_factor.dropna()
        try:
            groups = pd.qcut(factor_no_na, num_groups, labels=group_names)
        except ValueError: # Not enough unique values to form groups
             # Carry over previous month's NAV
            nav_series.loc[signal_date] = nav_series.iloc[-1]
            continue

        # --- c. Trade Date Identification ---
        trade_month_start_loc = trading_days.searchsorted(signal_date + pd.Timedelta(days=1))
        if trade_month_start_loc >= len(trading_days): continue
        entry_date = trading_days[trade_month_start_loc]
        
        # Find the last day of the *trading* month
        next_month_signal_date = signal_date + pd.DateOffset(months=1)
        exit_date = trading_days[trading_days <= next_month_signal_date].max()
        if entry_date > exit_date: continue
            
        exit_date_loc = trading_days.get_loc(exit_date)
        prev_exit_date = trading_days[exit_date_loc - 1]

        # --- d. Portfolio Construction & Return Calculation ---
        group_returns = {}
        
        for g_name in group_names:
            # 1. Stocks newly assigned to this group by current month's factor
            new_targets_factor_assigned = set(groups[groups == g_name].index.tolist())

            # 2. Stocks that were locked-in from previous month AND their original group was 'g_name'
            # These are guaranteed to be in this group's portfolio for return calculation
            locked_from_this_group_originally = {
                s for s, orig_g in original_locked_group_map.items() if orig_g == g_name
            }

            # 3. Stocks that were locked-in from previous month (from any group)
            # AND whose current factor assignment places them in 'g_name'
            reassigned_locked_stocks_by_current_factor = set()
            
            if all_currently_locked_tickers:
                locked_stocks_current_neutralized_factor = neutralized_factor.loc[neutralized_factor.index.intersection(all_currently_locked_tickers)].dropna()
                if not locked_stocks_current_neutralized_factor.empty:
                    try:
                        locked_groups_current_factor = pd.qcut(locked_stocks_current_neutralized_factor, num_groups, labels=group_names)
                        reassigned_locked_stocks_by_current_factor = set(locked_groups_current_factor[locked_groups_current_factor == g_name].index.tolist())
                    except ValueError:
                        pass # Not enough unique values or other qcut issues

            # --- Buy-Limit Check ---
            # Stocks that are genuinely new targets for this group (not previously locked)
            truly_new_to_group_targets = (new_targets_factor_assigned - all_currently_locked_tickers)

            buyable_stocks_this_group = []
            if truly_new_to_group_targets:
                close_on_signal_date_new_targets = all_data['Close'].loc[signal_date, list(truly_new_to_group_targets)]
                open_on_entry_date_new_targets = all_data['Open'].loc[entry_date, list(truly_new_to_group_targets)]
                is_limit_up_new_targets = open_on_entry_date_new_targets > (close_on_signal_date_new_targets * 1.098)
                buyable_stocks_this_group = [s for s, is_up in is_limit_up_new_targets.items() if not is_up and pd.notna(open_on_entry_date_new_targets[s])]
            
            # All stocks whose returns contribute to *this* group for *this* month:
            # 1. Stocks that were truly buyable new targets for this group.
            # 2. All previously locked stocks that were originally in this group.
            # 3. All previously locked stocks that are now factor-assigned to this group.
            actual_stocks_in_this_group_for_returns = sorted(list(
                set(buyable_stocks_this_group) | 
                locked_from_this_group_originally | 
                reassigned_locked_stocks_by_current_factor
            ))
            
            if not actual_stocks_in_this_group_for_returns:
                group_returns[g_name] = 0.0
                continue

            weights = pd.Series(1.0 / len(actual_stocks_in_this_group_for_returns), index=actual_stocks_in_this_group_for_returns)
            
            # --- Return Calculation ---
            adj_factor_start = all_data['AdjFactor'].loc[entry_date, actual_stocks_in_this_group_for_returns]
            adj_factor_end = all_data['AdjFactor'].loc[exit_date, actual_stocks_in_this_group_for_returns]
            open_price = all_data['Open'].loc[entry_date, actual_stocks_in_this_group_for_returns]
            close_price = all_data['Close'].loc[exit_date, actual_stocks_in_this_group_for_returns]
            
            start_val = open_price * adj_factor_start
            end_val = close_price * adj_factor_end
            stock_returns = (end_val / start_val - 1).fillna(0)
            
            group_returns[g_name] = (weights * stock_returns).sum()

            # --- Sell-Limit Check (for current month's lock-ins) ---
            # This determines what stocks will be locked for the *next* month.
            close_end = all_data['Close'].loc[exit_date, actual_stocks_in_this_group_for_returns]
            close_prev_end = all_data['Close'].loc[prev_exit_date, actual_stocks_in_this_group_for_returns]
            is_limit_down = close_end < (close_prev_end * 0.902)
            
            for stock in actual_stocks_in_this_group_for_returns:
                if is_limit_down.get(stock, False):
                    # This stock is locked in this month. Store it for the *next* month.
                    # Key is stock ticker, value is the group name it was in *this* month.
                    current_month_newly_locked_map[stock] = g_name 
        
        # --- e. State and NAV Update ---
        # `current_month_newly_locked_map` will be used to update `all_currently_locked_tickers` and `original_locked_group_map`
        # at the start of the *next* iteration. This is handled by the loop's initialization.
        
        returns_this_month = pd.Series(group_returns)
        monthly_returns[exit_date] = returns_this_month
        
        last_nav = nav_series.loc[nav_series.index.max()]
        new_nav_row = last_nav.copy()
        for g_name in group_names:
            new_nav_row[g_name] *= (1 + returns_this_month.get(g_name, 0.0))
        
        # Long-Short NAV
        ls_return = returns_this_month.get('G1', 0.0) - returns_this_month.get('G10', 0.0)
        new_nav_row[ls_name] *= (1 + ls_return)
        
        nav_series.loc[exit_date] = new_nav_row

    print("Backtest finished.")
    
    # Post-processing
    nav_series.index.name = 'Date'
    monthly_returns_df = pd.DataFrame.from_dict(monthly_returns, orient='index')
    
    return nav_series, monthly_returns_df


def calculate_performance_metrics(nav_series, monthly_returns_df, raw_factor, all_data, start_date='2006-01-01', end_date='2025-08-31'):
    """
    Calculates and returns a dictionary of performance metrics as specified in the PRD.
    """
    print("Calculating performance metrics...")
    metrics = {}
    
    # --- 1. Portfolio Performance Metrics (for L-S portfolio) ---
    ls_nav = nav_series['L-S']
    # Ensure the initial 1.0 is included for drawdown calculation
    ls_nav_for_dd = pd.concat([pd.Series([1.0], index=[ls_nav.index[0] - pd.DateOffset(days=1)]), ls_nav])
    ls_monthly_returns = ls_nav.pct_change().dropna()
    
    # Annualized Return
    total_months = len(ls_monthly_returns)
    if total_months > 0:
        annualized_return = (ls_nav.iloc[-1])**(12 / total_months) - 1
        
        # Annualized Volatility
        annualized_volatility = ls_monthly_returns.std() * np.sqrt(12)
        
        # Information Ratio (IR)
        metrics['Information Ratio'] = annualized_return / annualized_volatility if annualized_volatility != 0 else 0.0
        
        # Monthly Win Rate
        metrics['Win Rate'] = (ls_monthly_returns > 0).sum() / total_months
        
        # Max Drawdown
        cumulative_max = ls_nav_for_dd.cummax()
        drawdown = (ls_nav_for_dd - cumulative_max) / cumulative_max
        metrics['Max Drawdown'] = drawdown.min()

    else:
        annualized_return = 0.0
        annualized_volatility = 0.0
        metrics['Information Ratio'] = 0.0
        metrics['Win Rate'] = 0.0
        metrics['Max Drawdown'] = 0.0

    metrics['Annualized Return'] = annualized_return
    metrics['Annualized Volatility'] = annualized_volatility

    # --- 2. IC (Information Coefficient) Metrics ---
    trading_days = all_data['Close'].index
    signal_dates = trading_days.to_series().resample('M').last()
    signal_dates = signal_dates[(signal_dates >= pd.to_datetime(start_date)) & (signal_dates <= pd.to_datetime(end_date))]
    
    ic_list = []
    rank_ic_list = []

    for signal_date in signal_dates:
        factor = cross_sectional_preprocessing(signal_date, raw_factor, all_data)
        if factor is None or factor.empty:
            continue
            
        trade_month_start_loc = trading_days.searchsorted(signal_date + pd.Timedelta(days=1))
        if trade_month_start_loc >= len(trading_days): continue
        entry_date = trading_days[trade_month_start_loc]
        
        next_month_signal_date = signal_date + pd.DateOffset(months=1)
        exit_date = trading_days[trading_days <= next_month_signal_date].max()
        if entry_date > exit_date: continue
        
        common_index = factor.index.intersection(all_data['Close'].columns)
        factor = factor.loc[common_index]
        
        # Calculate next month's adjusted Open-to-Close return
        adj_factor_start = all_data['AdjFactor'].loc[entry_date, common_index]
        adj_factor_end = all_data['AdjFactor'].loc[exit_date, common_index]
        open_price = all_data['Open'].loc[entry_date, common_index]
        close_price = all_data['Close'].loc[exit_date, common_index]
        
        start_val = open_price * adj_factor_start
        end_val = close_price * adj_factor_end
        
        returns = (end_val / start_val - 1).dropna()
        
        # Align factor and returns
        common_final = factor.index.intersection(returns.index)
        if len(common_final) > 1:
            aligned_factor = factor.loc[common_final]
            aligned_returns = returns.loc[common_final]
            
            ic_list.append(aligned_factor.corr(aligned_returns))
            rank_ic_list.append(aligned_factor.rank().corr(aligned_returns.rank()))
            
    # Calculate final IC metrics
    ic_s = pd.Series(ic_list)
    rank_ic_s = pd.Series(rank_ic_list)
    
    metrics['Monthly IC Mean'] = ic_s.mean()
    metrics['Annualized ICIR'] = (ic_s.mean() / ic_s.std()) * np.sqrt(12) if ic_s.std() != 0 else 0.0
    metrics['Monthly RankIC Mean'] = rank_ic_s.mean()
    metrics['Annualized RankICIR'] = (rank_ic_s.mean() / rank_ic_s.std()) * np.sqrt(12) if rank_ic_s.std() != 0 else 0.0
    
    print("Performance metrics calculation complete.")
    return metrics


import matplotlib.dates as mdates

def generate_output_files(nav_series, metrics, output_path):
    """
    Generates all output files according to PRD specifications:
    - metrics.csv (with Chinese headers)
    - cumulative_net_values.csv
    - Turn20_performance.png (with Chinese title and improved date formatting)
    """
    print("Generating output files...")

    # --- 1. Save Cumulative Net Values ---
    # Per PRD: "在序列起始位置补入初始值 1.0" - this is handled by the NAV initialization.
    nav_path = output_path / 'cumulative_net_values.csv'
    nav_series.to_csv(nav_path)
    print(f"Saved cumulative net values to {nav_path}")

    # --- 2. Format and Save Performance Metrics ---
    metrics_path = output_path / 'metrics.csv'
    
    # Mapping from internal metric names to PRD-specified Chinese names
    prd_metric_names = {
        'Annualized Return': '年化收益率',
        'Annualized Volatility': '年化波动率',
        'Information Ratio': '信息比率',
        'Win Rate': '月度胜率',
        'Max Drawdown': '最大回撤',
        'Monthly IC Mean': '月度 IC 均值',
        'Annualized ICIR': '年化 ICIR',
        'Monthly RankIC Mean': '月度 RankIC 均值',
        'Annualized RankICIR': '年化 RankICIR'
    }

    # Apply formatting rules from PRD
    formatted_metrics = {}
    for key, prd_name in prd_metric_names.items():
        if key in metrics:
            value = metrics[key]
            if key in ['Annualized Return', 'Annualized Volatility', 'Win Rate', 'Max Drawdown']:
                formatted_metrics[prd_name] = f"{value:.2%}"
            elif 'IC' in key and 'ICIR' not in key:
                 formatted_metrics[prd_name] = f"{value:.3f}"
            else:
                formatted_metrics[prd_name] = f"{value:.2f}"
    
    # Create a DataFrame with the correct index names for the CSV
    metrics_df = pd.DataFrame.from_dict(formatted_metrics, orient='index', columns=['Value'])
    metrics_df.index.name = 'Metric'
    metrics_df.to_csv(metrics_path, encoding='utf-8-sig') # Use utf-8-sig for Excel compatibility
    print(f"Saved performance metrics to {metrics_path}")

    # --- 3. Generate and Save Performance Plot ---
    plot_path = output_path / 'Turn20_performance.png'
    
    # Set Matplotlib to use a font that supports Chinese characters
    # This is a common requirement; SimHei is a widely available fallback.
    try:
        plt.rcParams['font.sans-serif'] = ['SimHei']
        plt.rcParams['axes.unicode_minus'] = False # To display negative signs correctly
    except:
        print("Warning: Chinese font 'SimHei' not found. Plot title may not display correctly.")

    # Color palette from spec
    color_palette = {
        'G1': '#c00000', 'G2': '#ff0000', 'G3': '#ffc000', 'G4': '#ffff00', 
        'G5': '#95d74f', 'G6': '#00b54f', 'G7': '#37c3f7', 'G8': '#378dd1',
        'G9': '#37497f', 'G10': '#7936ac'
    }
    
    fig, ax1 = plt.subplots(figsize=(16, 9))

    # Plotting group NAVs on the left axis
    for group in color_palette:
        ax1.plot(nav_series.index, nav_series[group], color=color_palette[group], label=group)
    
    ax1.set_xlabel('日期')
    ax1.set_ylabel('分组累计净值')
    ax1.legend(loc='upper left')
    ax1.grid(axis='y', linestyle='--', alpha=0.7)
    
    # Create a second y-axis for the Long-Short portfolio
    ax2 = ax1.twinx()
    ax2.plot(nav_series.index, nav_series['L-S'], color='#898989', linestyle='--', label='Group 1 - Group 10 (右轴)')
    ax2.set_ylabel('多空对冲累计净值 (右轴)')
    ax2.legend(loc='upper right')

    # Set tick limits as per spec (max 8 ticks)
    ax1.yaxis.set_major_locator(plt.MaxNLocator(8))
    ax2.yaxis.set_major_locator(plt.MaxNLocator(8))
    
    # Set date formatting for the x-axis
    ax1.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=10, maxticks=15))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    plt.setp(ax1.get_xticklabels(), rotation=90, ha='center')

    # Set title as per PRD
    plt.title('传统换手率因子 Turn20 的 10 分组及多空对冲净值走势', fontsize=16)
    
    fig.tight_layout()
    plt.savefig(plot_path)
    print(f"Saved performance plot to {plot_path}")


def main():
    """
    Main orchestration function.
    """
    # Define paths
    BASE_DIR = Path(__file__).resolve().parent
    DATA_PATH = BASE_DIR / 'data'
    OUTPUT_PATH = BASE_DIR / 'output'

    # Ensure output directory exists
    OUTPUT_PATH.mkdir(exist_ok=True)

    print("Script execution started.") # Added for clarity

    # 1. Load Data
    all_data = load_data(DATA_PATH)

    if not all_data:
        print("Failed to load data. Exiting.")
        return
    print("Data loaded successfully.")

    # 2. Calculate Raw Factor
    raw_turn20 = calculate_turn20(all_data['Turn'])
    if raw_turn20 is None:
        print("Failed to calculate raw Turn20 factor. Exiting.")
        return
    print("Raw Turn20 factor calculated successfully.")

    # 3. Run Backtest
    nav_series, monthly_returns = run_backtest(raw_turn20, all_data)
    
    if nav_series is None:
        print("\nBacktest failed to produce results.")
        return
    print("\nBacktest complete. Final NAV values:")
    print(nav_series.tail())

    # 4. Calculate Performance Metrics
    metrics = calculate_performance_metrics(nav_series, monthly_returns, raw_turn20, all_data)
    
    if not metrics:
        print("\nFailed to calculate performance metrics.")
        return
    print("\nPerformance Metrics:")
    for key, value in metrics.items():
        # Temporarily format for printing; raw values passed to output function
        if isinstance(value, float):
             print(f"- {key}: {value:.4f}")
        else:
             print(f"- {key}: {value}")


    # 5. Generate Output Files
    generate_output_files(nav_series, metrics, OUTPUT_PATH)

    print("\nScript execution finished successfully.")


if __name__ == "__main__":
    main()
