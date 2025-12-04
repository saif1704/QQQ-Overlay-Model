"""
Main QQQ Risk Overlay Strategy
Combines all components into a complete trading system
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional
import warnings
warnings.filterwarnings('ignore')

# Import configuration
import config

# Import components
from src.data import MarketDataFetcher, FeatureEngine
from src.models import OnlineRidgeModel, ICTrustMechanism
from src.strategy import VolatilityTargeting, RegimeDetector, PositionManager
from src.backtest import Backtester, PerformanceAnalyzer


class QQQOverlayStrategy:
    """
    Complete QQQ Risk Overlay Strategy
    
    Integrates:
    - Online ML (Ridge Regression)
    - IC Trust mechanism
    - Dynamic volatility targeting
    - Regime guards
    - Position management
    """
    
    def __init__(self):
        """Initialize strategy components"""
        print("Initializing QQQ Risk Overlay Strategy...")
        
        # Data components
        self.data_fetcher = MarketDataFetcher(ticker=config.TICKER)
        self.feature_engine = FeatureEngine()
        
        # Model components
        self.model = OnlineRidgeModel(
            alpha=config.RIDGE_ALPHA,
            learning_rate=config.ONLINE_LEARNING_RATE,
            min_samples=config.MIN_TRAINING_SAMPLES
        )
        
        self.ic_trust = ICTrustMechanism(
            ic_window=config.IC_WINDOW,
            ic_threshold=config.IC_THRESHOLD,
            ic_decay=config.IC_DECAY
        )
        
        # Strategy components
        self.vol_targeting = VolatilityTargeting(
            target_vol=config.TARGET_VOL,
            vol_lookback=config.VOL_LOOKBACK,
            adjustment_factor=config.VOL_ADJUSTMENT_FACTOR
        )
        
        self.regime_detector = RegimeDetector(
            lookback=config.REGIME_LOOKBACK,
            bear_threshold=config.BEAR_MARKET_THRESHOLD,
            high_vol_threshold=config.HIGH_VOL_THRESHOLD,
            max_drawdown_threshold=config.MAX_DRAWDOWN_THRESHOLD
        )
        
        self.position_manager = PositionManager(
            max_leverage=config.MAX_LEVERAGE,
            min_position=config.MIN_POSITION,
            max_position=config.MAX_POSITION
        )
        
        # State
        self.data = None
        self.features_df = None
        
        print("Strategy initialized successfully!")
        
    def fetch_data(self, start_date: str = None, end_date: str = None):
        """Fetch and prepare market data"""
        if start_date is None:
            start_date = config.START_DATE
            
        print(f"\nFetching data from {start_date}...")
        
        # Fetch price data
        self.data = self.data_fetcher.fetch_price_data(start_date, end_date)
        
        # Add technical indicators
        self.data = self.data_fetcher.calculate_technical_indicators(self.data)
        
        # Create features
        print("Creating features...")
        self.features_df = self.feature_engine.create_features(self.data)
        
        # Create target (next day return)
        target = self.feature_engine.create_target(self.data, forward_period=1)
        self.features_df['target'] = target
        
        print(f"Data prepared: {len(self.data)} rows, {len(self.feature_engine.feature_names)} features")
        
        return self.data
        
    def generate_signal(self, idx: int, data: pd.DataFrame) -> float:
        """
        Generate trading signal for given index
        
        Args:
            idx: Current index in dataframe
            data: Full dataframe
            
        Returns:
            Position size (-1 to 1)
        """
        # Need minimum data to start
        if idx < config.MIN_TRAINING_SAMPLES:
            return 0.0
        
        try:
            # Get features for prediction
            X_current = self.feature_engine.get_feature_matrix(
                data.iloc[:idx+1]
            ).iloc[-1:].values
            
            # Get previous actual return for IC update
            if idx > 0 and 'target' in data.columns:
                prev_actual = data.iloc[idx-1]['target']
                if len(self.model.predictions_history) > 0:
                    prev_prediction = self.model.predictions_history[-1]
                    # Update IC trust
                    if not np.isnan(prev_actual) and not np.isnan(prev_prediction):
                        self.ic_trust.update(prev_prediction, prev_actual)
            
            # Train model incrementally
            if idx >= config.MIN_TRAINING_SAMPLES + 1:
                X_train = self.feature_engine.get_feature_matrix(
                    data.iloc[idx-1:idx]
                ).values
                y_train = data.iloc[idx-1:idx]['target'].values
                
                # Only train if target is valid
                if not np.isnan(y_train[0]):
                    self.model.partial_fit(X_train, y_train)
            
            # Make prediction
            prediction = self.model.predict(X_current)[0]
            
            # Get current state
            prices = data.iloc[:idx+1]['close']
            returns = data.iloc[:idx+1]['returns']
            
            # Detect regime
            regime = self.regime_detector.detect_regime(prices, returns)
            
            # Check drawdown (using mock equity for now)
            if self.position_manager.position_history:
                mock_equity = pd.Series(
                    [config.INITIAL_CAPITAL * (1 + r) 
                     for r in self.position_manager.position_history]
                )
                _, should_pause = self.regime_detector.check_drawdown(mock_equity)
            
            # Get IC trust score
            trust_score = self.ic_trust.get_position_scale()
            
            # Get volatility scale
            vol_scale = self.vol_targeting.get_position_scale(returns)
            
            # Get regime adjustment
            regime_adjustment = self.regime_detector.get_regime_adjustment(1.0, regime)
            max_regime_leverage = self.regime_detector.get_max_leverage(regime)
            
            # Calculate final position
            position = self.position_manager.calculate_position(
                ml_signal=prediction,
                ic_trust=trust_score,
                vol_scale=vol_scale,
                regime_adjustment=regime_adjustment,
                max_regime_leverage=max_regime_leverage
            )
            
            return position
            
        except Exception as e:
            print(f"Error generating signal at index {idx}: {e}")
            return 0.0
    
    def run_backtest(self, start_date: str = None, end_date: str = None) -> pd.DataFrame:
        """
        Run complete backtest
        
        Args:
            start_date: Start date for backtest
            end_date: End date for backtest
            
        Returns:
            DataFrame with backtest results
        """
        # Fetch data if not already done
        if self.data is None:
            self.fetch_data(start_date, end_date)
        
        # Prepare data with features
        backtest_data = self.features_df.copy()
        
        # Create backtester
        backtester = Backtester(
            initial_capital=config.INITIAL_CAPITAL,
            transaction_cost=config.TRANSACTION_COST,
            slippage=0.0005
        )
        
        # Run backtest
        print("\nRunning backtest...")
        results = backtester.run(
            data=backtest_data,
            strategy_func=self.generate_signal,
            rebalance_frequency=config.REBALANCE_FREQUENCY
        )
        
        # Print summary
        backtester.print_summary()
        
        # Performance analysis
        print("\nAnalyzing performance...")
        analyzer = PerformanceAnalyzer(results)
        analyzer.print_report()
        
        return results
    
    def get_strategy_stats(self) -> Dict:
        """Get statistics from all components"""
        stats = {
            'model': self.model.get_stats(),
            'ic_trust': self.ic_trust.get_ic_stats(),
            'volatility': self.vol_targeting.get_vol_stats(),
            'regime': self.regime_detector.get_regime_stats(),
            'position': self.position_manager.get_stats()
        }
        return stats
    
    def print_strategy_stats(self):
        """Print comprehensive strategy statistics"""
        stats = self.get_strategy_stats()
        
        print("\n" + "="*70)
        print("STRATEGY COMPONENT STATISTICS")
        print("="*70)
        
        print("\n--- Model Stats ---")
        for key, value in stats['model'].items():
            print(f"{key:.<40} {value}")
        
        print("\n--- IC Trust Stats ---")
        for key, value in stats['ic_trust'].items():
            print(f"{key:.<40} {value:.4f}")
        
        print("\n--- Volatility Targeting Stats ---")
        for key, value in stats['volatility'].items():
            print(f"{key:.<40} {value:.4f}")
        
        print("\n--- Regime Detection Stats ---")
        for key, value in stats['regime'].items():
            if isinstance(value, dict):
                print(f"{key}:")
                for k, v in value.items():
                    print(f"  {k:.<36} {v:.4f}")
            else:
                print(f"{key:.<40} {value}")
        
        print("\n--- Position Management Stats ---")
        for key, value in stats['position'].items():
            print(f"{key:.<40} {value:.4f}")
        
        print("="*70 + "\n")


def main():
    """Main execution function"""
    print("="*70)
    print("QQQ RISK OVERLAY MODEL")
    print("="*70)
    print("\nFeatures:")
    print("  ✓ Online Machine Learning (Ridge Regression)")
    print("  ✓ IC Trust Mechanism (Overfitting Protection)")
    print("  ✓ Dynamic Volatility Targeting")
    print("  ✓ Regime Detection & Guards")
    print("  ✓ Comprehensive Backtesting")
    print("="*70)
    
    # Initialize strategy
    strategy = QQQOverlayStrategy()
    
    # Run backtest
    results = strategy.run_backtest()
    
    # Print component stats
    strategy.print_strategy_stats()
    
    print("\nBacktest complete! Results saved to 'results' variable.")
    
    return strategy, results


if __name__ == "__main__":
    strategy, results = main()
