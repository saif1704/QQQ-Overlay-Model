# Getting Started with QQQ Risk Overlay Model

## 🎯 Quick Start Guide

### Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

This will install:
- numpy, pandas (data manipulation)
- scikit-learn (machine learning)
- yfinance (market data)
- scipy (statistics)
- matplotlib, seaborn (visualization)

### Step 2: Verify Installation

```bash
python3 quick_start.py
```

This will:
- ✅ Check all packages are installed
- ✅ Test data fetching
- ✅ Test ML model
- ✅ Test IC trust mechanism
- ✅ Test strategy components
- ✅ Run mini backtest (2024 YTD)

### Step 3: Run Your First Backtest

```bash
python3 main.py
```

This will:
1. Initialize the complete strategy
2. Fetch QQQ data from 2015-present
3. Run full backtest with all components
4. Display performance metrics and statistics

Expected output:
```
========================================
QQQ RISK OVERLAY MODEL
========================================
Features:
  ✓ Online Machine Learning (Ridge Regression)
  ✓ IC Trust Mechanism (Overfitting Protection)
  ✓ Dynamic Volatility Targeting
  ✓ Regime Detection & Guards
  ✓ Comprehensive Backtesting
========================================

Fetching QQQ data...
Creating features...
Running backtest...

BACKTEST SUMMARY
Total Return:           XX.XX%
Sharpe Ratio:           X.XX
...
```

### Step 4: Explore Examples

```bash
python3 example.py
```

Choose from:
1. **Basic Backtest** - Simple backtest on recent data
2. **Custom Configuration** - Modify parameters
3. **Component Analysis** - Deep dive into each component
4. **Walk-Forward Testing** - Year-by-year analysis
5. **Parameter Sensitivity** - Test different settings
6. **Run All Examples** - Complete walkthrough

## 📚 Understanding the Components

### Configuration (config.py)

All parameters are in `config.py`. Key settings:

```python
# Volatility targeting
TARGET_VOL = 0.15  # 15% annual volatility target

# IC Trust
IC_THRESHOLD = 0.1  # Minimum IC to trust predictions

# Position limits
MAX_LEVERAGE = 1.5  # Maximum 1.5x leverage
```

Modify these to customize behavior.

### Main Strategy (main.py)

The `QQQOverlayStrategy` class orchestrates everything:

```python
from main import QQQOverlayStrategy

# Create strategy
strategy = QQQOverlayStrategy()

# Run backtest
results = strategy.run_backtest(
    start_date="2020-01-01",
    end_date="2024-12-01"
)

# View stats
strategy.print_strategy_stats()
```

### Custom Backtest

```python
import config
from main import QQQOverlayStrategy

# Customize parameters
config.TARGET_VOL = 0.20  # More aggressive
config.MAX_LEVERAGE = 2.0  # Higher leverage
config.IC_THRESHOLD = 0.05  # Lower threshold

# Run
strategy = QQQOverlayStrategy()
results = strategy.run_backtest("2023-01-01")
```

## 🔬 Component Deep Dive

### 1. Data Layer

```python
from src.data import MarketDataFetcher, FeatureEngine

# Fetch data
fetcher = MarketDataFetcher("QQQ")
data = fetcher.fetch_price_data("2020-01-01")

# Create features
features = FeatureEngine()
features_df = features.create_features(data)
```

### 2. Model Layer

```python
from src.models import OnlineRidgeModel, ICTrustMechanism

# Create model
model = OnlineRidgeModel(alpha=1.0, min_samples=60)

# Create IC trust
ic_trust = ICTrustMechanism(ic_threshold=0.1)

# Train incrementally
model.partial_fit(X_train, y_train)

# Get prediction
pred = model.predict(X_new)

# Update trust
trust = ic_trust.update(pred, actual)
```

### 3. Strategy Layer

```python
from src.strategy import VolatilityTargeting, RegimeDetector

# Volatility targeting
vol_target = VolatilityTargeting(target_vol=0.15)
vol_scale = vol_target.get_position_scale(returns)

# Regime detection
regime = RegimeDetector()
current_regime = regime.detect_regime(prices, returns)
```

### 4. Backtest Layer

```python
from src.backtest import Backtester, PerformanceAnalyzer

# Create backtester
backtester = Backtester(
    initial_capital=100000,
    transaction_cost=0.001
)

# Run backtest
results = backtester.run(data, strategy_function)

# Analyze performance
analyzer = PerformanceAnalyzer(results)
analyzer.print_report()
```

## 📊 Interpreting Results

### Key Metrics

**Returns**
- Total Return: Overall gain/loss
- Annualized Return: Yearly return rate
- Sharpe Ratio: Risk-adjusted return (>1 is good, >2 is excellent)

**Risk**
- Max Drawdown: Largest peak-to-trough decline
- Volatility: Annual return standard deviation
- VaR/CVaR: Tail risk measures

**Quality**
- Win Rate: % of profitable periods
- IC: Prediction-actual correlation
- Trust Score: Model confidence (0-1)

### Good Results Look Like:
- Sharpe > 1.0
- Max Drawdown < -20%
- Positive annualized return
- Win rate > 50%
- Stable IC > 0.1

### Warning Signs:
- Sharpe < 0
- Max drawdown > -30%
- Negative returns
- Low/negative IC
- High turnover

## 🎛️ Parameter Tuning

### Conservative Settings
```python
config.TARGET_VOL = 0.10  # Lower volatility
config.MAX_LEVERAGE = 1.0  # No leverage
config.IC_THRESHOLD = 0.15  # Higher trust requirement
```

### Aggressive Settings
```python
config.TARGET_VOL = 0.25  # Higher volatility
config.MAX_LEVERAGE = 2.0  # More leverage
config.IC_THRESHOLD = 0.05  # Lower trust requirement
```

### Recommended Starting Point
```python
config.TARGET_VOL = 0.15  # Moderate volatility
config.MAX_LEVERAGE = 1.5  # Some leverage
config.IC_THRESHOLD = 0.10  # Balanced trust
```

## 🐛 Troubleshooting

### "No module named 'yfinance'"
```bash
pip install yfinance
```

### "No data retrieved"
- Check internet connection
- Try different date range
- Verify ticker symbol (QQQ)

### "Model not fitted"
- Need min_samples (default 60) before predictions
- Check data has enough rows

### Poor Performance
- Adjust parameters in config.py
- Try different date ranges
- Check IC stats (should be positive)
- Verify data quality

## 📖 Next Steps

1. **Run baseline backtest** - See default performance
2. **Analyze components** - Use example 3
3. **Optimize parameters** - Use example 5
4. **Walk-forward test** - Use example 4
5. **Customize strategy** - Modify components
6. **Add features** - Extend FeatureEngine
7. **Try different models** - Replace OnlineRidge

## 🎓 Learning Path

### Beginner
1. Run `quick_start.py`
2. Run `main.py`
3. Read through results
4. Modify TARGET_VOL in config.py
5. Re-run and compare

### Intermediate
1. Run all examples in `example.py`
2. Understand each component
3. Modify parameters systematically
4. Analyze IC trust behavior
5. Study regime detection

### Advanced
1. Add new features in features.py
2. Implement alternative ML models
3. Create ensemble of strategies
4. Optimize via grid search
5. Add real-time capabilities

## 💡 Tips

- **Start simple**: Use default settings first
- **Understand first**: Run component analysis before full backtest
- **Test thoroughly**: Use walk-forward validation
- **Monitor IC**: Key indicator of model quality
- **Respect risk**: Never use real money without thorough testing

## 📞 Help

If you encounter issues:
1. Check this guide
2. Review PROJECT_SUMMARY.md
3. Read README.md
4. Examine example.py code
5. Check individual module docstrings

## ⚠️ Important Notes

- **Educational purposes only**
- **Not financial advice**
- **Past performance ≠ future results**
- **Test thoroughly before any real use**
- **Understand risks involved**

---

**Ready to start? Run:**
```bash
python3 quick_start.py
```

Good luck! 🚀
