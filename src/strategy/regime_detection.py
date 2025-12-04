"""
Regime Detection and Guards
Identifies market regimes and implements protective measures
"""

import numpy as np
import pandas as pd
from typing import Tuple, Optional
from enum import Enum


class MarketRegime(Enum):
    """Market regime types"""
    BULL = "bull"
    BEAR = "bear"
    HIGH_VOL = "high_vol"
    NORMAL = "normal"
    CRISIS = "crisis"


class RegimeDetector:
    """
    Detects market regimes and provides trading guards
    """
    
    def __init__(self,
                 lookback: int = 60,
                 bear_threshold: float = -0.10,
                 high_vol_threshold: float = 0.25,
                 max_drawdown_threshold: float = -0.15,
                 crisis_vol_threshold: float = 0.40):
        """
        Initialize regime detector
        
        Args:
            lookback: Days to look back for regime detection
            bear_threshold: Return threshold for bear market
            high_vol_threshold: Vol threshold for high volatility
            max_drawdown_threshold: Drawdown threshold to pause trading
            crisis_vol_threshold: Vol threshold for crisis mode
        """
        self.lookback = lookback
        self.bear_threshold = bear_threshold
        self.high_vol_threshold = high_vol_threshold
        self.max_drawdown_threshold = max_drawdown_threshold
        self.crisis_vol_threshold = crisis_vol_threshold
        
        # State
        self.current_regime = MarketRegime.NORMAL
        self.regime_history = []
        self.should_pause = False
        
    def detect_regime(self, 
                     prices: pd.Series,
                     returns: pd.Series) -> MarketRegime:
        """
        Detect current market regime
        
        Args:
            prices: Price series
            returns: Returns series
            
        Returns:
            Current market regime
        """
        if len(returns) < self.lookback:
            return MarketRegime.NORMAL
        
        # Calculate metrics
        recent_returns = returns.tail(self.lookback)
        recent_prices = prices.tail(self.lookback)
        
        cumulative_return = (recent_prices.iloc[-1] / recent_prices.iloc[0]) - 1
        realized_vol = recent_returns.std() * np.sqrt(252)
        
        # Detect regime
        if realized_vol > self.crisis_vol_threshold:
            regime = MarketRegime.CRISIS
        elif realized_vol > self.high_vol_threshold:
            regime = MarketRegime.HIGH_VOL
        elif cumulative_return < self.bear_threshold:
            regime = MarketRegime.BEAR
        elif cumulative_return > abs(self.bear_threshold):
            regime = MarketRegime.BULL
        else:
            regime = MarketRegime.NORMAL
        
        self.current_regime = regime
        self.regime_history.append(regime)
        
        return regime
    
    def check_drawdown(self, 
                      equity_curve: pd.Series) -> Tuple[float, bool]:
        """
        Check current drawdown and determine if should pause
        
        Args:
            equity_curve: Portfolio equity curve
            
        Returns:
            (current_drawdown, should_pause)
        """
        if len(equity_curve) < 2:
            return 0.0, False
        
        # Calculate running maximum
        running_max = equity_curve.expanding().max()
        
        # Calculate drawdown
        drawdown = (equity_curve - running_max) / running_max
        current_drawdown = drawdown.iloc[-1]
        
        # Check if should pause
        should_pause = current_drawdown < self.max_drawdown_threshold
        self.should_pause = should_pause
        
        return current_drawdown, should_pause
    
    def get_regime_adjustment(self, 
                             base_signal: float,
                             regime: Optional[MarketRegime] = None) -> float:
        """
        Adjust signal based on market regime
        
        Args:
            base_signal: Base trading signal
            regime: Market regime (uses current if None)
            
        Returns:
            Regime-adjusted signal
        """
        if regime is None:
            regime = self.current_regime
        
        # Adjustment factors by regime
        adjustments = {
            MarketRegime.BULL: 1.0,      # Normal trading
            MarketRegime.NORMAL: 1.0,    # Normal trading
            MarketRegime.HIGH_VOL: 0.7,  # Reduce position in high vol
            MarketRegime.BEAR: 0.5,      # Significantly reduce in bear
            MarketRegime.CRISIS: 0.2,    # Minimal exposure in crisis
        }
        
        adjustment = adjustments.get(regime, 1.0)
        
        # If should pause, zero out signal
        if self.should_pause:
            adjustment = 0.0
        
        return base_signal * adjustment
    
    def should_trade(self) -> bool:
        """
        Determine if trading should occur
        
        Returns:
            True if should trade
        """
        # Don't trade in crisis or if paused
        if self.current_regime == MarketRegime.CRISIS:
            return False
        
        if self.should_pause:
            return False
        
        return True
    
    def get_max_leverage(self, 
                        regime: Optional[MarketRegime] = None) -> float:
        """
        Get maximum leverage for current regime
        
        Args:
            regime: Market regime (uses current if None)
            
        Returns:
            Maximum leverage
        """
        if regime is None:
            regime = self.current_regime
        
        leverage_limits = {
            MarketRegime.BULL: 1.5,
            MarketRegime.NORMAL: 1.2,
            MarketRegime.HIGH_VOL: 1.0,
            MarketRegime.BEAR: 0.8,
            MarketRegime.CRISIS: 0.5,
        }
        
        return leverage_limits.get(regime, 1.0)
    
    def get_regime_stats(self) -> dict:
        """
        Get regime statistics
        
        Returns:
            Dictionary with regime metrics
        """
        if not self.regime_history:
            return {
                'current_regime': 'unknown',
                'should_pause': False,
                'regime_distribution': {}
            }
        
        # Count regime occurrences
        regime_counts = {}
        for regime in self.regime_history:
            regime_name = regime.value
            regime_counts[regime_name] = regime_counts.get(regime_name, 0) + 1
        
        # Calculate distribution
        total = len(self.regime_history)
        regime_dist = {k: v/total for k, v in regime_counts.items()}
        
        return {
            'current_regime': self.current_regime.value,
            'should_pause': self.should_pause,
            'regime_distribution': regime_dist,
            'n_observations': total
        }
    
    def reset(self):
        """Reset state"""
        self.current_regime = MarketRegime.NORMAL
        self.regime_history = []
        self.should_pause = False


class TrendFollowingRegime:
    """
    Simple trend-following regime detector based on moving averages
    """
    
    def __init__(self, 
                 fast_period: int = 20,
                 slow_period: int = 60):
        """
        Initialize trend following regime
        
        Args:
            fast_period: Fast MA period
            slow_period: Slow MA period
        """
        self.fast_period = fast_period
        self.slow_period = slow_period
        
    def detect_trend(self, prices: pd.Series) -> str:
        """
        Detect trend direction
        
        Args:
            prices: Price series
            
        Returns:
            'uptrend', 'downtrend', or 'neutral'
        """
        if len(prices) < self.slow_period:
            return 'neutral'
        
        fast_ma = prices.rolling(self.fast_period).mean()
        slow_ma = prices.rolling(self.slow_period).mean()
        
        if fast_ma.iloc[-1] > slow_ma.iloc[-1]:
            return 'uptrend'
        elif fast_ma.iloc[-1] < slow_ma.iloc[-1]:
            return 'downtrend'
        else:
            return 'neutral'
    
    def get_trend_strength(self, prices: pd.Series) -> float:
        """
        Calculate trend strength (0-1)
        
        Args:
            prices: Price series
            
        Returns:
            Trend strength
        """
        if len(prices) < self.slow_period:
            return 0.0
        
        fast_ma = prices.rolling(self.fast_period).mean().iloc[-1]
        slow_ma = prices.rolling(self.slow_period).mean().iloc[-1]
        
        # Strength is proportional to MA spread
        spread = abs(fast_ma - slow_ma) / slow_ma
        
        # Normalize to 0-1
        strength = min(spread / 0.1, 1.0)  # 10% spread = max strength
        
        return strength
