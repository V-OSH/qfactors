# QFactors - Quantitative Factor Analysis

Python programs for quantitative factor analysis and backtesting, developed during my internship.

## 📊 Project Overview

This project implements factor analysis and backtesting for A-share stock market, including:

- **Turn20 Factor**: 20-day average turnover rate
- **Vol20 Factor**: 20-day volatility
- **Factor Combination**: Analysis of Turn20 × Vol20 interaction

## 📁 Structure

```
QFactors/
├── turn20_backtest.py           # Turn20 factor backtest
├── vol20_backtest.py            # Vol20 factor backtest
├── Turn20+Vol20_Backtest.py     # Combined factor backtest
├── Turn20_div_Vol20_Backtest.py # Factor ratio analysis
├── Turn20_x_Vol20_annual_ret.py # Double-sorted portfolio
├── Vol20_x_Turn20_annual_ret.py # Double-sorted portfolio (reverse)
├── requirements.txt             # Python dependencies
└── LICENSE                      # MIT License
```

## 🔧 Requirements

- Python 3.12+
- pandas
- numpy
- statsmodels
- matplotlib
- pyarrow

Install dependencies:

```bash
pip install -r requirements.txt
```

## 📈 Methodology

### Factor Construction

1. **Data Loading**: Read Feather/Arrow format data
2. **Sample Selection**: Exclude ST, suspended, and newly listed stocks
3. **Winsorization**: 3-MAD method for market cap
4. **Market-Cap Neutralization**: Linear regression residuals
5. **Group Backtesting**: 10 equal-weight portfolios

### Evaluation Metrics

- **IC/RankIC**: Factor predictive power
- **ICIR**: Risk-adjusted IC
- **Annualized Return**: Portfolio performance
- **Sharpe Ratio**: Risk-adjusted return
- **Max Drawdown**: Risk measure

## 📊 Output

| File | Description |
|------|-------------|
| `metrics.csv` | IC, RankIC, Sharpe, Max Drawdown etc. |
| `cumulative_net_values.csv` | Monthly NAV for 10 groups + long-short |
| `Vol20_performance.png` | Cumulative return chart |
| `annualized_return_heatmap.png` | Double-sorted return heatmap |

## 🏃 Running Backtests

```bash
python turn20_backtest.py
python vol20_backtest.py
python Turn20+Vol20_Backtest.py
python Turn20_div_Vol20_Backtest.py
python Turn20_x_Vol20_annual_ret.py
python Vol20_x_Turn20_annual_ret.py
```

Results will be saved to `output/` directory.

## ⚠️ Disclaimer

This is a **learning project** for educational purposes only. Not suitable for real trading.

## 📄 License

MIT License - see [LICENSE](LICENSE) for details.

---

**Henry Wu | Quantitative Research Intern**
