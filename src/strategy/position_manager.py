"""
Position Manager
Combines all signals and constraints to determine final positions
"""

import numpy as np
import pandas as pd
from typing import Optional


class PositionManager:
    """
    Manages position sizing with multiple constraints
    """
    
    def __init__(self,
                 max_leverage: float = 1.5,
                 min_position: float = -0.5,
                 max_position: float = 1.5):
        """
        Initialize position manager
        
        Args:
            max_leverage: Maximum leverage allowed
            min_position: Minimum position (max short)
            max_position: Maximum position (max long)
        """
        self.max_leverage = max_leverage
        self.min_position = min_position
        self.max_position = max_position
        
        # State
        self.current_position = 0.0
        self.position_history = []
        self.target_position_history = []
        
    def calculate_position(self,
                          ml_signal: float,
                          ic_trust: float,
                          vol_scale: float,
                          regime_adjustment: float,
                          max_regime_leverage: float) -> float:
        """
        Calculate final position combining all signals and constraints
        
        Args:
            ml_signal: Raw ML prediction signal
            ic_trust: IC trust score (0-1)
            vol_scale: Volatility scaling factor
            regime_adjustment: Regime adjustment factor (0-1)
            max_regime_leverage: Max leverage for current regime
            
        Returns:
            Final position size
        """
        # Step 1: Trust-adjusted signal
        trusted_signal = ml_signal * ic_trust
        
        # Step 2: Volatility-scaled signal
        vol_adjusted = trusted_signal * vol_scale
        
        # Step 3: Regime-adjusted signal
        regime_adjusted = vol_adjusted * regime_adjustment
        
        # Step 4: Apply leverage limits
        effective_max_leverage = min(self.max_leverage, max_regime_leverage)
        
        # Step 5: Clip to position limits
        final_position = np.clip(
            regime_adjusted,
            max(self.min_position, -effective_max_leverage),
            min(self.max_position, effective_max_leverage)
        )
        
        # Store history
        self.target_position_history.append(regime_adjusted)
        self.position_history.append(final_position)
        self.current_position = final_position
        
        return final_position
    
    def apply_position_limits(self, position: float) -> float:
        """
        Apply position limits
        
        Args:
            position: Desired position
            
        Returns:
            Limited position
        """
        return np.clip(position, self.min_position, self.max_position)
    
    def get_position_change(self) -> float:
        """
        Get change in position from previous
        
        Returns:
            Position change
        """
        if len(self.position_history) < 2:
            return 0.0
        
        return self.position_history[-1] - self.position_history[-2]
    
    def get_turnover(self, window: int = 20) -> float:
        """
        Calculate average turnover
        
        Args:
            window: Lookback window
            
        Returns:
            Average absolute position change
        """
        if len(self.position_history) < 2:
            return 0.0
        
        positions = np.array(self.position_history[-window:])
        changes = np.abs(np.diff(positions))
        
        return np.mean(changes)
    
    def get_stats(self) -> dict:
        """
        Get position statistics
        
        Returns:
            Dictionary with position metrics
        """
        if not self.position_history:
            return {
                'current_position': 0.0,
                'mean_position': 0.0,
                'position_turnover': 0.0
            }
        
        positions = np.array(self.position_history)
        
        return {
            'current_position': self.current_position,
            'mean_position': np.mean(positions),
            'std_position': np.std(positions),
            'min_position': np.min(positions),
            'max_position': np.max(positions),
            'mean_abs_position': np.mean(np.abs(positions)),
            'position_turnover': self.get_turnover(),
            'n_observations': len(positions)
        }
    
    def reset(self):
        """Reset state"""
        self.current_position = 0.0
        self.position_history = []
        self.target_position_history = []
