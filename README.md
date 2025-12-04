# QQQ Risk Overlay Model

A sophisticated Python-based quantitative trading system implementing a QQQ risk overlay strategy. This project combines online machine learning, advanced risk management, and comprehensive backtesting to create a robust algorithmic trading framework.

## 🎯 Key Features

- **Online Machine Learning**: Incremental Ridge Regression that adapts to market conditions
- **IC Trust Mechanism**: Unique confidence scoring system to combat overfitting
- **Dynamic Volatility Targeting**: Adjusts position sizes to maintain target risk levels
- **Regime Detection**: Identifies market conditions and adapts strategy accordingly
- **Comprehensive Backtesting**: Full simulation with transaction costs and performance analytics

## 🏗️ Architecture

### Core Components

1. **Data Layer** (`src/data/`)
   - `market_data.py`: Fetches QQQ price data and technical indicators
   - `features.py`: Feature engineering with momentum, volatility, and trend indicators

2. **Model Layer** (`src/models/`)
   - `online_ridge.py`: Online learning Ridge Regression with incremental updates
   - `ic_trust.py`: Information Coefficient tracking for prediction quality assessment

3. **Strategy Layer** (`src/strategy/`)
   - `vol_targeting.py`: Dynamic volatility targeting for position sizing
   - `regime_detection.py`: Market regime identification and guards
   - `position_manager.py`: Final position calculation with all constraints

4. **Backtest Layer** (`src/backtest/`)
   - `backtester.py`: Full backtesting engine with realistic costs
   - `performance.py`: Comprehensive performance analysis and metrics

## 🚀 Quick Start

### Installation

```bash
# Install dependencies
pip install -r requirements.txt
```

### Basic Usage

```python
from main import QQQOverlayStrategy

# Create strategy instance
strategy = QQQOverlayStrategy()

# Run backtest
results = strategy.run_backtest(
    start_date="2020-01-01",
    end_date="2024-12-01"
)

# View statistics
strategy.print_strategy_stats()
```

### Run Main Script

```bash
python main.py
```

### Explore Examples

```bash
python example.py
```

## 📊 How It Works

### Signal Generation Pipeline

1. **Feature Creation**: Calculate technical indicators and market features
2. **ML Prediction**: Online Ridge model predicts future returns
3. **IC Trust Adjustment**: Scale prediction by confidence score
4. **Volatility Scaling**: Adjust for current volatility vs target
5. **Regime Adjustment**: Reduce exposure in adverse conditions
6. **Position Management**: Apply leverage and position limits

### IC Trust Mechanism

The IC (Information Coefficient) Trust mechanism is a unique innovation that:
- Calculates rolling Spearman correlation between predictions and actuals
- Builds trust when IC exceeds threshold, decays when below
- Scales position sizes by trust score (0-1)
- Prevents trading when model quality deteriorates

### Dynamic Volatility Targeting

Maintains consistent risk exposure by:
- Calculating realized volatility over rolling window
- Computing scale factor: `target_vol / realized_vol`
- Adjusting positions to achieve target volatility level
- Smoothing changes with adjustment factor

### Regime Guards

Protects capital during adverse conditions:
- **Bull**: Normal operation (100% signal)
- **Normal**: Standard operation (100% signal)
- **High Vol**: Reduced exposure (70% signal)
- **Bear**: Significantly reduced (50% signal)
- **Crisis**: Minimal exposure (20% signal)

## ⚙️ Configuration

Edit `config.py` to customize parameters:

```python
# Model settings
RIDGE_ALPHA = 1.0  # Regularization
ONLINE_LEARNING_RATE = 0.01

# IC Trust settings
IC_THRESHOLD = 0.1  # Minimum IC to trust
IC_DECAY = 0.95  # Trust decay factor

# Volatility targeting
TARGET_VOL = 0.15  # 15% annualized
VOL_LOOKBACK = 20  # Days

# Position limits
MAX_LEVERAGE = 1.5
MIN_POSITION = -0.5  # Max short
MAX_POSITION = 1.5   # Max long
```

## 📈 Performance Metrics

The system calculates comprehensive metrics:

- **Returns**: Total, annualized, excess vs benchmark
- **Risk-Adjusted**: Sharpe, Sortino, Calmar, Information Ratio
- **Drawdown**: Maximum, duration, current
- **Win Rate**: Percentage, profit factor, avg win/loss
- **Risk**: VaR, CVaR, volatility
- **Stability**: Equity curve R²

## 🔬 Example Use Cases

### 1. Basic Backtest
```python
strategy = QQQOverlayStrategy()
results = strategy.run_backtest()
```

### 2. Custom Configuration
```python
import config
config.TARGET_VOL = 0.20  # More aggressive
config.MAX_LEVERAGE = 2.0

strategy = QQQOverlayStrategy()
results = strategy.run_backtest()
```

### 3. Walk-Forward Analysis
```python
test_periods = [
    ("2020-01-01", "2020-12-31"),
    ("2021-01-01", "2021-12-31"),
    # ... more periods
]

for start, end in test_periods:
    strategy = QQQOverlayStrategy()
    results = strategy.run_backtest(start, end)
```

### 4. Parameter Optimization
```python
for target_vol in [0.10, 0.15, 0.20, 0.25]:
    config.TARGET_VOL = target_vol
    strategy = QQQOverlayStrategy()
    results = strategy.run_backtest()
    # Compare results...
```

## 📁 Project Structure

```
.
├── config.py                 # Configuration settings
├── main.py                   # Main strategy implementation
├── example.py                # Example usage scripts
├── requirements.txt          # Python dependencies
├── README.md                 # This file
└── src/
    ├── data/                 # Data fetching and features
    │   ├── market_data.py
    │   └── features.py
    ├── models/               # ML models
    │   ├── online_ridge.py
    │   └── ic_trust.py
    ├── strategy/             # Strategy components
    │   ├── vol_targeting.py
    │   ├── regime_detection.py
    │   └── position_manager.py
    └── backtest/             # Backtesting framework
        ├── backtester.py
        └── performance.py
```

## 🧪 Testing

Run examples to verify installation:

```bash
python example.py
```

Choose from:
1. Basic Backtest
2. Custom Configuration
3. Component Analysis
4. Walk-Forward Testing
5. Parameter Sensitivity
6. Run All Examples

## 📝 Notes

- **Data Source**: Uses yfinance for QQQ data (free)
- **Frequency**: Designed for daily rebalancing
- **Costs**: Includes transaction costs and slippage
- **Risk**: For educational purposes - not investment advice

## 🔮 Future Enhancements

Potential improvements:
- Options data integration for implied volatility
- Multi-asset overlay (SPY, IWM, etc.)
- Alternative ML models (XGBoost, neural networks)
- Real-time trading integration
- Portfolio optimization with multiple strategies
- Advanced regime detection (HMM, clustering)

## 📚 References

- **Ridge Regression**: Statistical learning for prediction
- **Information Coefficient**: Grinold & Kahn (Active Portfolio Management)
- **Volatility Targeting**: Risk parity and volatility control
- **Regime Detection**: Market state identification techniques

## ⚠️ Disclaimer

This project is for educational and research purposes only. Past performance does not guarantee future results. Always do your own research and consult with financial professionals before making investment decisions.

## 📧 Contact

For questions or contributions, please open an issue on GitHub.

---

**Built with Python** 🐍 | **Powered by Machine Learning** 🤖 | **Designed for Risk Management** 📊  
