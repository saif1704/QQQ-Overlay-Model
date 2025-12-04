"""
Dynamic Volatility Targeting
Adjusts position sizes to target a specific volatility level
"""

import numpy as np
import pandas as pd
from typing import Optional


class VolatilityTargeting:
    """
    Dynamically adjusts position sizing to target specific volatility
    """
    
    def __init__(self,
                 target_vol: float = 0.15,
                 vol_lookback: int = 20,
                 adjustment_factor: float = 0.5,
                 min_scale: float = 0.1,
                 max_scale: float = 3.0):
        """
        Initialize volatility targeting
        
        Args:
            target_vol: Target annualized volatility (e.g., 0.15 for 15%)
            vol_lookback: Days to calculate realized volatility
            adjustment_factor: How aggressively to adjust (0-1)
            min_scale: Minimum position scale
            max_scale: Maximum position scale
        """
        self.target_vol = target_vol
        self.vol_lookback = vol_lookback
        self.adjustment_factor = adjustment_factor
        self.min_scale = min_scale
        self.max_scale = max_scale
        
        # State
        self.realized_vol_history = []
        self.position_scales_history = []
        
    def calculate_realized_vol(self, returns: pd.Series) -> float:
        """
        Calculate realized volatility from returns
        
        Args:
            returns: Series of returns
            
        Returns:
            Annualized realized volatility
        """
        if len(returns) < 2:
            return self.target_vol
        
        # Use recent returns
        recent_returns = returns.tail(self.vol_lookback)
        
        # Calculate standard deviation and annualize
        daily_vol = recent_returns.std()
        annual_vol = daily_vol * np.sqrt(252)
        
        # Handle edge cases
        if np.isnan(annual_vol) or annual_vol <= 0:
            return self.target_vol
        
        self.realized_vol_history.append(annual_vol)
        
        return annual_vol
    
    def get_position_scale(self, returns: pd.Series) -> float:
        """
        Get position scaling factor based on realized volatility
        
        Args:
            returns: Series of returns
            
        Returns:
            Position scale factor
        """
        realized_vol = self.calculate_realized_vol(returns)
        
        # Calculate raw scale: target_vol / realized_vol
        if realized_vol > 0:
            raw_scale = self.target_vol / realized_vol
        else:
            raw_scale = 1.0
        
        # Apply adjustment factor (smooth the scaling)
        # adjustment_factor = 1 means full scaling, 0 means no scaling
        adjusted_scale = 1.0 + self.adjustment_factor * (raw_scale - 1.0)
        
        # Clip to min/max
        final_scale = np.clip(adjusted_scale, self.min_scale, self.max_scale)
        
        self.position_scales_history.append(final_scale)
        
        return final_scale
    
    def get_volatility_adjusted_position(self,
                                        signal: float,
                                        returns: pd.Series,
                                        current_price: float = 1.0) -> float:
        """
        Get volatility-adjusted position
        
        Args:
            signal: Raw trading signal
            returns: Historical returns
            current_price: Current asset price
            
        Returns:
            Volatility-adjusted position size
        """
        scale = self.get_position_scale(returns)
        adjusted_signal = signal * scale
        
        return adjusted_signal
    
    def get_vol_stats(self) -> dict:
        """
        Get volatility statistics
        
        Returns:
            Dictionary with vol metrics
        """
        if not self.realized_vol_history:
            return {
                'target_vol': self.target_vol,
                'current_realized_vol': 0.0,
                'mean_realized_vol': 0.0,
                'mean_position_scale': 1.0
            }
        
        return {
            'target_vol': self.target_vol,
            'current_realized_vol': self.realized_vol_history[-1],
            'mean_realized_vol': np.mean(self.realized_vol_history),
            'std_realized_vol': np.std(self.realized_vol_history),
            'min_realized_vol': np.min(self.realized_vol_history),
            'max_realized_vol': np.max(self.realized_vol_history),
            'current_position_scale': (
                self.position_scales_history[-1] 
                if self.position_scales_history else 1.0
            ),
            'mean_position_scale': np.mean(self.position_scales_history),
        }
    
    def reset(self):
        """Reset state"""
        self.realized_vol_history = []
        self.position_scales_history = []


class AdaptiveVolatilityTargeting(VolatilityTargeting):
    """
    Enhanced volatility targeting that adapts target based on market conditions
    """
    
    def __init__(self, *args, base_target_vol: float = 0.15, **kwargs):
        super().__init__(*args, target_vol=base_target_vol, **kwargs)
        self.base_target_vol = base_target_vol
        self.adaptive_target_vol = base_target_vol
        
    def get_position_scale(self, returns: pd.Series, 
                          market_regime: Optional[str] = None) -> float:
        """
        Get position scale with adaptive target volatility
        
        Args:
            returns: Series of returns
            market_regime: Optional market regime ('bull', 'bear', 'high_vol', 'normal')
            
        Returns:
            Position scale factor
        """
        # Adapt target volatility based on regime
        if market_regime == 'bear' or market_regime == 'high_vol':
            # Reduce target vol in adverse conditions
            self.adaptive_target_vol = self.base_target_vol * 0.7
        elif market_regime == 'bull':
            # Can increase target vol slightly in good conditions
            self.adaptive_target_vol = self.base_target_vol * 1.1
        else:
            self.adaptive_target_vol = self.base_target_vol
        
        # Update target vol
        self.target_vol = self.adaptive_target_vol
        
        # Use parent method
        return super().get_position_scale(returns)


class RollingVolatilityForecaster:
    """
    Forecasts future volatility using EWMA and historical patterns
    """
    
    def __init__(self, 
                 span: int = 20,
                 min_periods: int = 10):
        """
        Initialize volatility forecaster
        
        Args:
            span: Span for EWMA
            min_periods: Minimum periods for calculation
        """
        self.span = span
        self.min_periods = min_periods
        
    def forecast_volatility(self, returns: pd.Series, 
                          horizon: int = 1) -> float:
        """
        Forecast future volatility
        
        Args:
            returns: Historical returns
            horizon: Forecast horizon in days
            
        Returns:
            Forecasted annualized volatility
        """
        if len(returns) < self.min_periods:
            return returns.std() * np.sqrt(252)
        
        # Calculate EWMA of squared returns (variance)
        squared_returns = returns ** 2
        ewma_variance = squared_returns.ewm(
            span=self.span, 
            min_periods=self.min_periods
        ).mean()
        
        # Get latest variance estimate
        current_variance = ewma_variance.iloc[-1]
        
        # Forecast (simple: assume persistence)
        # More sophisticated: GARCH model, but this is simpler
        forecast_variance = current_variance
        
        # Convert to volatility and annualize
        forecast_vol = np.sqrt(forecast_variance) * np.sqrt(252)
        
        return forecast_vol
