# -*- coding: utf-8 -*-
"""
This script performs a backtest of the Vol20 factor as specified in the PRD.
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
    
    # Mapping from PRD variable names to filenames for Vol20
    file_mapping = {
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


def calculate_vol20(all_data):
    """
    Calculates the Vol20 factor: past 20-day standard deviation of daily returns.
    Applies the validity rule (NaN if <= 10 valid daily return data points).
    """
    print("Calculating raw Vol20 factor...")
    
    close_prices = all_data['Close']
    adj_factors = all_data['AdjFactor']

    # Calculate adjusted close prices
    adjusted_close = close_prices * adj_factors

    # Calculate daily returns
    daily_returns = adjusted_close.pct_change()

    # Calculate 20-day rolling standard deviation of daily returns
    # Require at least 11 valid observations (non-NaN returns) for a valid STD
    raw_vol20 = daily_returns.rolling(window=20, min_periods=11).std()
    
    print("Raw Vol20 factor calculation complete.")
    return raw_vol20


def cross_sectional_preprocessing(factor_date, raw_factor, all_data):
    """
    Performs cross-sectional preprocessing for a given date:
    1. Universe Filtering
    2. MV Cleaning (3-MAD Winsorization)
    3. Size Neutralization (OLS Regression)
    4. Raw Factor Cleaning (3-MAD Winsorization & Missing Value Fill)
    
    Args:
        factor_date: The specific date for which to process the factor.
        raw_factor: DataFrame of the raw factor values (Vol20).
        all_data: Dictionary containing all loaded DataFrames.

    Returns:
        A pandas Series with the final, neutralized factor for the given date,
        or None if processing is not possible.
    """
    # Slicing data for the given date
    factor_series_raw = raw_factor.loc[factor_date]
    mv_series_raw = all_data['MV'].loc[factor_date]
    listed_time_series = all_data['ListedTime'].loc[factor_date]
    is_st_series = all_data['isST'].loc[factor_date]
    stock_halt_series = all_data['StockHalt'].loc[factor_date]


    # --- 1. Universe Filtering ---
    # Get the 22-trading-day window for ST and Halt checks
    date_loc = all_data['Close'].index.get_loc(factor_date)
    # Ensure sufficient history for the 22-day lookback window
    if date_loc < 21: # Need 22 days (index 0 to 21)
        return None # Not enough history

    lookback_window_dates = all_data['Close'].index[date_loc - 21 : date_loc + 1]

    # Start with all stocks that have a factor value on factor_date
    current_universe = factor_series_raw.dropna().index

    # Exclude .BJ stocks
    valid_universe = current_universe[~current_universe.str.endswith('.BJ')]
    
    # Exclude ST stocks (more than half the days in lookback window were ST)
    # Only consider stocks currently in valid_universe
    st_data = all_data['isST'].loc[lookback_window_dates, valid_universe]
    # Calculate count of ST days and non-ST days. If ST days > non-ST days, it's ST
    st_days = st_data.sum(axis=0)
    total_days_in_window = len(lookback_window_dates)
    non_st_days = total_days_in_window - st_days
    
    is_st_for_month = st_days > non_st_days
    valid_universe = valid_universe[~is_st_for_month]

    # Exclude Halted stocks (more than half the days in lookback window were halted)
    # Only consider stocks currently in valid_universe
    halt_data = all_data['StockHalt'].loc[lookback_window_dates, valid_universe]
    halt_days = halt_data.sum(axis=0)
    non_halt_days = total_days_in_window - halt_days

    is_halt_for_month = halt_days > non_halt_days
    valid_universe = valid_universe[~is_halt_for_month]

    # Exclude New Stocks (listed less than 60 days)
    # Only consider stocks currently in valid_universe
    if not valid_universe.empty:
        listed_check = listed_time_series.loc[valid_universe]
        new_stock_flag = listed_check < 60
        valid_universe = valid_universe[~new_stock_flag]

    # Apply to all relevant series, ensuring only stocks in valid_universe are kept
    factor_series = factor_series_raw.loc[valid_universe].copy()
    mv_series = mv_series_raw.loc[valid_universe].copy()
    
    # Remove NaN values in MV and factor before further processing
    # Any stock with NaN MV or factor at this point cannot be processed.
    combined_data_for_na_check = pd.concat([factor_series, mv_series], axis=1).dropna()
    factor_series = combined_data_for_na_check.iloc[:, 0]
    mv_series = combined_data_for_na_check.iloc[:, 1]


    if factor_series.empty or mv_series.empty:
        return None

    # --- 2. MV (Market Value) Cleaning ---
    # 3-MAD Winsorization
    median_mv = mv_series.median()
    mad_mv = (mv_series - median_mv).abs().median()
    upper_bound_mv = median_mv + 3 * 1.4826 * mad_mv
    lower_bound_mv = median_mv - 3 * 1.4826 * mad_mv
    clipped_mv = mv_series.clip(lower=lower_bound_mv, upper=upper_bound_mv)

    # Missing Value Fill: fill after winsorization (though should be few if any after initial dropna)
    clipped_mv = clipped_mv.fillna(clipped_mv.mean())
    
    # --- 3. Raw Factor Cleaning (Vol20) ---
    # 3-MAD Winsorization for Vol20
    median_factor = factor_series.median()
    mad_factor = (factor_series - median_factor).abs().median()
    upper_bound_factor = median_factor + 3 * 1.4826 * mad_factor
    lower_bound_factor = median_factor - 3 * 1.4826 * mad_factor
    clipped_factor = factor_series.clip(lower=lower_bound_factor, upper=upper_bound_factor)
    
    # Missing Value Fill for Vol20 (using cross-sectional median as per PRD)
    clipped_factor = clipped_factor.fillna(clipped_factor.median())

    # --- 4. Size Neutralization ---
    # Ensure indices align after all cleaning steps
    common_index_for_neutralization = clipped_factor.index.intersection(clipped_mv.index)
    
    Y = clipped_factor.loc[common_index_for_neutralization]
    X_mv = np.log(clipped_mv.loc[common_index_for_neutralization])
    
    # If Y or X_mv is empty after intersection, skip
    if Y.empty or X_mv.empty:
        return None

    X = sm.add_constant(X_mv) # Add intercept

    # Model: Y = a + b*X + e
    try:
        model = sm.OLS(Y, X).fit()
        # Final Factor is the residual
        neutralized_factor = model.resid
    except ValueError: # Catch cases where OLS might fail (e.g., singular matrix)
        return None
    
    return neutralized_factor


def run_backtest(raw_factor, all_data, start_date='2014-01-01', end_date='2025-08-31'):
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
    # Ensure signal dates are actual trading days
    all_month_ends = pd.date_range(start=trading_days.min(), end=trading_days.max(), freq='M')
    signal_dates = []
    for me in all_month_ends:
        # Find the last trading day on or before the month-end
        valid_signal_date = trading_days[trading_days <= me].max()
        if pd.notna(valid_signal_date) and pd.to_datetime(start_date) <= valid_signal_date <= pd.to_datetime(end_date):
            signal_dates.append(valid_signal_date)
    signal_dates = pd.to_datetime(signal_dates)

    if signal_dates.empty:
        print("No valid signal dates found within the backtest period.")
        return None, None


    # Initialize state variables
    num_groups = 10
    group_names = [f'G{i+1}' for i in range(num_groups)]
    ls_name = 'L-S'
    all_portfolios = group_names + [ls_name]
    
    # NAV (Net Asset Value) DataFrame
    # Initialize with the day *before* the first signal date, with NAV 1.0
    initial_nav_date = signal_dates[0] - pd.DateOffset(days=1)
    nav_series = pd.DataFrame(index=[initial_nav_date], columns=all_portfolios, dtype=float)
    nav_series.loc[initial_nav_date] = 1.0
    
    monthly_returns = {}
    
    all_currently_locked_tickers = set() 
    original_locked_group_map = {} 
    current_month_newly_locked_map = {}


    # --- 2. Main Monthly Backtesting Loop ---
    for i, signal_date in enumerate(signal_dates):
        print(f"Processing signal date: {signal_date.strftime('%Y-%m-%d')}")
        
        # At the start of a new month, update the locked stock lists from previous month's lock-ins
        all_currently_locked_tickers = set(current_month_newly_locked_map.keys())
        original_locked_group_map = current_month_newly_locked_map.copy()
        current_month_newly_locked_map = {} # Reset for current month's lock-ins
        
        # --- a. Get Factor ---
        neutralized_factor = cross_sectional_preprocessing(signal_date, raw_factor, all_data)
        if neutralized_factor is None or neutralized_factor.empty:
            print(f"No valid factor for {signal_date}, carrying over previous NAV.")
            nav_series.loc[signal_date] = nav_series.iloc[-1]
            continue
            
        # --- b. Grouping ---
        # Sort factor for consistent qcut behavior when values are identical
        factor_no_na = neutralized_factor.dropna().sort_values()
        
        if factor_no_na.empty or len(factor_no_na) < num_groups:
            print(f"Not enough valid factors for grouping on {signal_date}, carrying over previous NAV.")
            nav_series.loc[signal_date] = nav_series.iloc[-1]
            continue

        try:
            # use duplicates='drop' to handle identical factor values
            groups = pd.qcut(factor_no_na, num_groups, labels=group_names, duplicates='drop')
            # If some groups are dropped due to duplicates, ensure all group_names are in `groups`
            # If not, some groups will be empty and handled gracefully.
        except ValueError as e: 
            print(f"Grouping failed for {signal_date}: {e}, carrying over previous NAV.")
            nav_series.loc[signal_date] = nav_series.iloc[-1]
            continue

        # --- c. Trade Date Identification ---
        # Find the first trading day *after* signal_date (T+1 month start)
        trade_month_start_locs = trading_days[trading_days > signal_date]
        if trade_month_start_locs.empty:
            print(f"No entry date found after {signal_date}, ending backtest.")
            break # No more trading days
        
        entry_date = trade_month_start_locs.min()
        
        # Find the last trading day of the T+1 month (T+1 month end)
        # This is the last trading day on or before the calendar month end of entry_date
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

        # --- d. Portfolio Construction & Return Calculation ---
        group_returns = {}
        
        # Collect all stocks we *might* consider for this month
        all_possible_stocks = factor_no_na.index.union(pd.Index(list(all_currently_locked_tickers)))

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
                # Ensure we only consider tickers that are actually in `neutralized_factor`
                locked_stocks_current_neutralized_factor = neutralized_factor.loc[neutralized_factor.index.intersection(pd.Index(list(all_currently_locked_tickers)))].dropna()
                if not locked_stocks_current_neutralized_factor.empty:
                    if len(locked_stocks_current_neutralized_factor) >= num_groups:
                        try:
                            locked_groups_current_factor = pd.qcut(locked_stocks_current_neutralized_factor.sort_values(), num_groups, labels=group_names, duplicates='drop')
                            reassigned_locked_stocks_by_current_factor = set(locked_groups_current_factor[locked_groups_current_factor == g_name].index.tolist())
                        except ValueError:
                            pass # Not enough unique values or other qcut issues, no reassignment for these
                    else: # Not enough locked stocks to form groups
                        pass


            # --- Buy-Limit Check ---
            # Stocks that are genuinely new targets for this group (not previously locked)
            truly_new_to_group_targets = (new_targets_factor_assigned - all_currently_locked_tickers)

            buyable_stocks_this_group = []
            if truly_new_to_group_targets:
                close_on_signal_date_new_targets = all_data['Close'].loc[signal_date, list(truly_new_to_group_targets)]
                open_on_entry_date_new_targets = all_data['Open'].loc[entry_date, list(truly_new_to_group_targets)]
                
                # Filter out any stocks where signal_date close or entry_date open is NaN
                valid_buy_check_stocks = close_on_signal_date_new_targets.index.intersection(open_on_entry_date_new_targets.index)
                
                if not valid_buy_check_stocks.empty:
                    close_filtered = close_on_signal_date_new_targets.loc[valid_buy_check_stocks]
                    open_filtered = open_on_entry_date_new_targets.loc[valid_buy_check_stocks]

                    is_limit_up_new_targets = (open_filtered > (close_filtered * 1.098)) | (open_filtered.isna())
                    buyable_stocks_this_group = [s for s, is_up in is_limit_up_new_targets.items() if not is_up]
            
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
            adj_factor_start_all = all_data['AdjFactor'].loc[entry_date, actual_stocks_in_this_group_for_returns]
            adj_factor_end_all = all_data['AdjFactor'].loc[exit_date, actual_stocks_in_this_group_for_returns]
            open_price_all = all_data['Open'].loc[entry_date, actual_stocks_in_this_group_for_returns]
            close_price_all = all_data['Close'].loc[exit_date, actual_stocks_in_this_group_for_returns]
            
            # Filter out stocks with NaN data needed for return calculation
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

            # Re-distribute weights for valid tickers
            valid_weights = pd.Series(1.0 / len(valid_tickers), index=valid_tickers)

            start_val = open_price * adj_factor_start
            end_val = close_price * adj_factor_end
            
            stock_returns = (end_val / start_val - 1)
            
            group_returns[g_name] = (valid_weights * stock_returns).sum()

            # --- Sell-Limit Check (for current month's lock-ins) ---
            # This determines what stocks will be locked for the *next* month.
            # Only consider stocks that were actually traded (i.e., in valid_tickers)
            close_end = all_data['Close'].loc[exit_date, valid_tickers]
            close_prev_end = all_data['Close'].loc[prev_exit_date, valid_tickers]
            
            # Ensure no NaNs in close_end or close_prev_end before comparison
            valid_sell_check_stocks = close_end.index.intersection(close_prev_end.index)

            if not valid_sell_check_stocks.empty:
                close_end_filtered = close_end.loc[valid_sell_check_stocks]
                close_prev_end_filtered = close_prev_end.loc[valid_sell_check_stocks]
                
                is_limit_down = (close_end_filtered < (close_prev_end_filtered * 0.902)) | (close_end_filtered.isna())
                
                for stock in valid_sell_check_stocks:
                    if is_limit_down.get(stock, False):
                        current_month_newly_locked_map[stock] = g_name 
        
        # --- e. State and NAV Update ---
        returns_this_month = pd.Series(group_returns)
        monthly_returns[exit_date] = returns_this_month
        
        last_nav_date = nav_series.index.max()
        last_nav = nav_series.loc[last_nav_date]
        new_nav_row = last_nav.copy()
        
        for g_name in group_names:
            new_nav_row[g_name] *= (1 + returns_this_month.get(g_name, 0.0))
        
        # Long-Short NAV
        # Ensure G1 and G10 are present, otherwise return is 0 for that leg
        ls_return = returns_this_month.get('G1', 0.0) - returns_this_month.get('G10', 0.0)
        new_nav_row[ls_name] *= (1 + ls_return)
        
        nav_series.loc[exit_date] = new_nav_row

    print("Backtest finished.")
    
    # Post-processing
    nav_series.index.name = 'Date'
    monthly_returns_df = pd.DataFrame.from_dict(monthly_returns, orient='index')
    
    return nav_series, monthly_returns_df


def calculate_performance_metrics(nav_series, monthly_returns_df, raw_factor, all_data, start_date='2014-01-01', end_date='2025-08-31'):
    """
    Calculates and returns a dictionary of performance metrics as specified in the PRD.
    """
    print("Calculating performance metrics...")
    metrics = {}
    
    # --- 1. Portfolio Performance Metrics (for L-S portfolio) ---
    if 'L-S' not in nav_series.columns or nav_series['L-S'].empty:
        print("L-S portfolio NAV not available for metric calculation.")
        return metrics

    ls_nav = nav_series['L-S']
    # Ensure the initial 1.0 is included for drawdown calculation
    # If the first entry in ls_nav is already 1.0, and it's the result of calculation, keep it.
    # If the backtest didn't run or first nav is not 1.0, manually add it.
    if ls_nav.index[0] != pd.to_datetime(nav_series.index[0]): # If the first calculated NAV is not 1.0
        # If the first date in nav_series is not the initial_nav_date from run_backtest,
        # it means the nav_series already starts with a calculated value.
        # We need to prepend the actual starting point (1.0)
        initial_date_for_dd = nav_series.index[0] - pd.DateOffset(days=1)
        ls_nav_for_dd = pd.concat([pd.Series([1.0], index=[initial_date_for_dd]), ls_nav])
    else:
        ls_nav_for_dd = ls_nav # It already starts with 1.0 (from run_backtest initialization)
        
    ls_monthly_returns = ls_nav.pct_change().dropna()
    
    total_months = len(ls_monthly_returns)
    if total_months > 0:
        # Annualized Return
        # Make sure to use the correct final NAV and account for the number of months in the return series
        final_nav_for_return = ls_nav.iloc[-1]
        annualized_return = (final_nav_for_return)**(12 / total_months) - 1
        
        # Annualized Volatility
        annualized_volatility = ls_monthly_returns.std() * np.sqrt(12)
        
        # Information Ratio (IR)
        metrics['Annualized Return'] = annualized_return
        metrics['Annualized Volatility'] = annualized_volatility
        metrics['Information Ratio'] = annualized_return / annualized_volatility if annualized_volatility != 0 else 0.0
        
        # Monthly Win Rate
        metrics['Win Rate'] = (ls_monthly_returns > 0).sum() / total_months
        
        # Max Drawdown
        cumulative_max = ls_nav_for_dd.cummax()
        drawdown = (ls_nav_for_dd - cumulative_max) / cumulative_max
        metrics['Max Drawdown'] = drawdown.min()

    else:
        metrics['Annualized Return'] = 0.0
        metrics['Annualized Volatility'] = 0.0
        metrics['Information Ratio'] = 0.0
        metrics['Win Rate'] = 0.0
        metrics['Max Drawdown'] = 0.0


    # --- 2. IC (Information Coefficient) Metrics ---
    trading_days = all_data['Close'].index
    
    # Re-align signal dates as done in run_backtest to ensure consistency
    all_month_ends = pd.date_range(start=trading_days.min(), end=trading_days.max(), freq='M')
    ic_signal_dates = []
    for me in all_month_ends:
        valid_signal_date = trading_days[trading_days <= me].max()
        if pd.notna(valid_signal_date) and pd.to_datetime(start_date) <= valid_signal_date <= pd.to_datetime(end_date):
            ic_signal_dates.append(valid_signal_date)
    ic_signal_dates = pd.to_datetime(ic_signal_dates)

    ic_list = []
    rank_ic_list = []

    for signal_date in ic_signal_dates:
        factor = cross_sectional_preprocessing(signal_date, raw_factor, all_data)
        if factor is None or factor.empty:
            continue
            
        # Find entry and exit dates for return calculation (same logic as backtest)
        trade_month_start_locs = trading_days[trading_days > signal_date]
        if trade_month_start_locs.empty: continue
        entry_date = trade_month_start_locs.min()
        
        next_month_calendar_end = entry_date + pd.DateOffset(months=1, day=1) - pd.DateOffset(days=1)
        exit_date_candidates = trading_days[trading_days <= next_month_calendar_end]
        if exit_date_candidates.empty: continue
        exit_date = exit_date_candidates.max()

        if entry_date >= exit_date: continue
        
        # Calculate next month's adjusted Open-to-Close return
        # Ensure we only consider stocks present in both factor and data
        common_tickers_for_ic = factor.index.intersection(all_data['Close'].columns)
        
        if common_tickers_for_ic.empty: continue

        adj_factor_start = all_data['AdjFactor'].loc[entry_date, common_tickers_for_ic]
        adj_factor_end = all_data['AdjFactor'].loc[exit_date, common_tickers_for_ic]
        open_price = all_data['Open'].loc[entry_date, common_tickers_for_ic]
        close_price = all_data['Close'].loc[exit_date, common_tickers_for_ic]
        
        # Filter out NaNs for return calculation
        valid_for_ic_returns = (
            adj_factor_start.notna() & adj_factor_end.notna() &
            open_price.notna() & close_price.notna()
        )
        
        valid_ic_tickers = common_tickers_for_ic[valid_for_ic_returns.values]

        if len(valid_ic_tickers) < 2: # Need at least 2 for correlation
            continue

        adj_factor_start = adj_factor_start.loc[valid_ic_tickers]
        adj_factor_end = adj_factor_end.loc[valid_ic_tickers]
        open_price = open_price.loc[valid_ic_tickers]
        close_price = close_price.loc[valid_ic_tickers]
        
        start_val = open_price * adj_factor_start
        end_val = close_price * adj_factor_end
        
        returns = (end_val / start_val - 1)
        
        # Align factor and returns (again, after return calculation potentially introduced NaNs)
        final_common_for_ic = factor.loc[valid_ic_tickers].index.intersection(returns.index)

        if len(final_common_for_ic) > 1:
            aligned_factor = factor.loc[final_common_for_ic]
            aligned_returns = returns.loc[final_common_for_ic]
            
            ic_list.append(aligned_factor.corr(aligned_returns))
            rank_ic_list.append(aligned_factor.rank(method='average').corr(aligned_returns.rank(method='average')))
            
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
    - Vol20_performance.png (with Chinese title and improved date formatting)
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
                formatted_metrics[prd_name] = f"{value:.2%}" if isinstance(value, float) else value # Ensure it's a float before formatting as percent
            elif 'IC' in key and 'ICIR' not in key:
                 formatted_metrics[prd_name] = f"{value:.3f}" if isinstance(value, float) else value
            else:
                formatted_metrics[prd_name] = f"{value:.2f}" if isinstance(value, float) else value
    
    # Create a DataFrame with the correct index names for the CSV
    metrics_df = pd.DataFrame.from_dict(formatted_metrics, orient='index', columns=['Value'])
    metrics_df.index.name = 'Metric'
    metrics_df.to_csv(metrics_path, encoding='utf-8-sig') # Use utf-8-sig for Excel compatibility
    print(f"Saved performance metrics to {metrics_path}")

    # --- 3. Generate and Save Performance Plot ---
    plot_path = output_path / 'Vol20_performance.png' # Changed filename
    
    # Set Matplotlib to use a font that supports Chinese characters
    try:
        plt.rcParams['font.sans-serif'] = ['SimHei']
        plt.rcParams['axes.unicode_minus'] = False # To display negative signs correctly
    except Exception as e:
        print(f"Warning: Chinese font 'SimHei' not found. Plot title may not display correctly. Error: {e}")

    # Color palette from spec
    color_palette = {
        'G1': '#c00000', 'G2': '#ff0000', 'G3': '#ffc000', 'G4': '#ffff00', 
        'G5': '#95d74f', 'G6': '#00b54f', 'G7': '#37c3f7', 'G8': '#378dd1',
        'G9': '#37497f', 'G10': '#7936ac'
    }
    
    fig, ax1 = plt.subplots(figsize=(16, 9))

    # Plotting group NAVs on the left axis
    for group in color_palette:
        if group in nav_series.columns:
            ax1.plot(nav_series.index, nav_series[group], color=color_palette[group], label=group)
    
    ax1.set_xlabel('日期')
    ax1.set_ylabel('分组累计净值')
    ax1.legend(loc='upper left')
    ax1.grid(axis='y', linestyle='--', alpha=0.7)
    
    # Create a second y-axis for the Long-Short portfolio
    ax2 = ax1.twinx()
    if 'L-S' in nav_series.columns:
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

    # Set title as per PRD (changed to Vol20)
    plt.title('传统波动率因子 Vol20 的 10 分组及多空对冲净值走势', fontsize=16)
    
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

    print("Script execution started.")

    # 1. Load Data
    all_data = load_data(DATA_PATH)

    if not all_data:
        print("Failed to load data. Exiting.")
        return
    print("Data loaded successfully.")

    # 2. Calculate Raw Factor (Vol20)
    raw_vol20 = calculate_vol20(all_data)
    if raw_vol20 is None:
        print("Failed to calculate raw Vol20 factor. Exiting.")
        return
    print("Raw Vol20 factor calculated successfully.")

    # 3. Run Backtest
    nav_series, monthly_returns = run_backtest(raw_vol20, all_data)
    
    if nav_series is None or monthly_returns is None:
        print("\nBacktest failed to produce results.")
        return
    print("\nBacktest complete. Final NAV values:")
    print(nav_series.tail())

    # 4. Calculate Performance Metrics
    metrics = calculate_performance_metrics(nav_series, monthly_returns, raw_vol20, all_data)
    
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
