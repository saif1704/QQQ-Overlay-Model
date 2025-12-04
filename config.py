"""
Configuration settings for QQQ Risk Overlay Model
"""

# Data settings
TICKER = "QQQ"
START_DATE = "2015-01-01"
LOOKBACK_WINDOW = 252  # 1 year of trading days

# Model settings
RIDGE_ALPHA = 1.0  # Ridge regression regularization parameter
ONLINE_LEARNING_RATE = 0.01  # Learning rate for online updates
MIN_TRAINING_SAMPLES = 60  # Minimum samples before making predictions

# IC Trust mechanism settings
IC_WINDOW = 20  # Rolling window for IC calculation
IC_THRESHOLD = 0.1  # Minimum IC to trust predictions
IC_DECAY = 0.95  # Decay factor for IC trust score

# Volatility targeting settings
TARGET_VOL = 0.15  # Target annualized volatility (15%)
VOL_LOOKBACK = 20  # Days to calculate realized volatility
VOL_ADJUSTMENT_FACTOR = 0.5  # How aggressively to adjust position size

# Regime detection settings
REGIME_LOOKBACK = 60  # Days to determine regime
BEAR_MARKET_THRESHOLD = -0.10  # -10% return threshold
HIGH_VOL_THRESHOLD = 0.25  # 25% annualized vol threshold
MAX_DRAWDOWN_THRESHOLD = -0.15  # -15% max drawdown to pause

# Position limits
MAX_LEVERAGE = 1.5  # Maximum leverage allowed
MIN_POSITION = -0.5  # Maximum short position (as fraction of capital)
MAX_POSITION = 1.5  # Maximum long position (as fraction of capital)

# Backtesting settings
INITIAL_CAPITAL = 100000
TRANSACTION_COST = 0.001  # 10 bps per trade
REBALANCE_FREQUENCY = 1  # Daily rebalancing
