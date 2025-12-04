"""
Example usage of QQQ Risk Overlay Strategy
Demonstrates different ways to use the system
"""

import pandas as pd
import numpy as np
from main import QQQOverlayStrategy
import config


def example_basic_backtest():
    """Basic backtest example"""
    print("="*70)
    print("EXAMPLE 1: Basic Backtest")
    print("="*70)
    
    # Create strategy
    strategy = QQQOverlayStrategy()
    
    # Run backtest with default settings
    results = strategy.run_backtest(
        start_date="2020-01-01",
        end_date="2024-12-01"
    )
    
    # Get statistics
    strategy.print_strategy_stats()
    
    return strategy, results


def example_custom_config():
    """Example with custom configuration"""
    print("="*70)
    print("EXAMPLE 2: Custom Configuration")
    print("="*70)
    
    # Modify config temporarily
    original_target_vol = config.TARGET_VOL
    original_ic_threshold = config.IC_THRESHOLD
    
    try:
        # More aggressive settings
        config.TARGET_VOL = 0.20  # 20% target vol
        config.IC_THRESHOLD = 0.05  # Lower IC threshold
        config.MAX_LEVERAGE = 2.0  # Higher leverage
        
        print("Custom settings:")
        print(f"  Target Vol: {config.TARGET_VOL}")
        print(f"  IC Threshold: {config.IC_THRESHOLD}")
        print(f"  Max Leverage: {config.MAX_LEVERAGE}")
        print()
        
        # Create and run strategy
        strategy = QQQOverlayStrategy()
        results = strategy.run_backtest(start_date="2020-01-01")
        
        return strategy, results
        
    finally:
        # Restore original config
        config.TARGET_VOL = original_target_vol
        config.IC_THRESHOLD = original_ic_threshold


def example_component_analysis():
    """Example analyzing individual components"""
    print("="*70)
    print("EXAMPLE 3: Component Analysis")
    print("="*70)
    
    strategy = QQQOverlayStrategy()
    strategy.fetch_data(start_date="2023-01-01")
    
    # Analyze data
    print("\n--- Data Summary ---")
    print(f"Total rows: {len(strategy.data)}")
    print(f"Date range: {strategy.data.index[0]} to {strategy.data.index[-1]}")
    print(f"Features created: {len(strategy.feature_engine.feature_names)}")
    
    # Check recent data
    print("\nRecent prices:")
    print(strategy.data[['close', 'returns']].tail())
    
    # Analyze feature importance
    print("\n--- Testing Model ---")
    
    # Train model on some data
    X = strategy.feature_engine.get_feature_matrix(strategy.features_df)
    y = strategy.features_df['target']
    
    # Remove NaN rows
    valid_mask = ~(X.isna().any(axis=1) | y.isna())
    X_clean = X[valid_mask]
    y_clean = y[valid_mask]
    
    if len(X_clean) > config.MIN_TRAINING_SAMPLES:
        # Train on first 100 samples
        strategy.model.partial_fit(
            X_clean.iloc[:100].values,
            y_clean.iloc[:100].values
        )
        
        print(f"Model trained on {strategy.model.n_samples_seen} samples")
        print(f"Model fitted: {strategy.model.is_fitted}")
        print(f"Coefficient stability: {strategy.model.get_coefficient_stability():.4f}")
    
    # Test IC mechanism
    print("\n--- Testing IC Trust Mechanism ---")
    for i in range(50):
        # Simulate predictions and actuals
        pred = np.random.randn() * 0.01
        actual = pred + np.random.randn() * 0.005  # Add noise
        trust = strategy.ic_trust.update(pred, actual)
    
    ic_stats = strategy.ic_trust.get_ic_stats()
    print(f"Current IC: {ic_stats['current_ic']:.4f}")
    print(f"Mean IC: {ic_stats['mean_ic']:.4f}")
    print(f"Current Trust: {ic_stats['current_trust']:.4f}")
    print(f"Directional Accuracy: {ic_stats['directional_accuracy']:.2%}")
    
    # Test regime detection
    print("\n--- Testing Regime Detection ---")
    prices = strategy.data['close']
    returns = strategy.data['returns']
    
    regime = strategy.regime_detector.detect_regime(prices, returns)
    print(f"Current Regime: {regime.value}")
    print(f"Should Trade: {strategy.regime_detector.should_trade()}")
    print(f"Max Leverage: {strategy.regime_detector.get_max_leverage():.2f}")
    
    # Test volatility targeting
    print("\n--- Testing Volatility Targeting ---")
    vol_scale = strategy.vol_targeting.get_position_scale(returns)
    vol_stats = strategy.vol_targeting.get_vol_stats()
    print(f"Current Vol Scale: {vol_scale:.4f}")
    print(f"Realized Vol: {vol_stats['current_realized_vol']:.2%}")
    print(f"Target Vol: {vol_stats['target_vol']:.2%}")
    
    return strategy


def example_walk_forward():
    """Example of walk-forward testing"""
    print("="*70)
    print("EXAMPLE 4: Walk-Forward Testing")
    print("="*70)
    
    # Define test periods
    test_periods = [
        ("2020-01-01", "2020-12-31", "2020"),
        ("2021-01-01", "2021-12-31", "2021"),
        ("2022-01-01", "2022-12-31", "2022"),
        ("2023-01-01", "2023-12-31", "2023"),
    ]
    
    results_summary = []
    
    for start, end, year in test_periods:
        print(f"\n--- Testing {year} ---")
        
        strategy = QQQOverlayStrategy()
        results = strategy.run_backtest(start_date=start, end_date=end)
        
        # Store key metrics
        final_capital = results['capital'].iloc[-1]
        total_return = (final_capital / config.INITIAL_CAPITAL) - 1
        
        results_summary.append({
            'year': year,
            'total_return': total_return,
            'final_capital': final_capital
        })
    
    # Print summary
    print("\n" + "="*70)
    print("WALK-FORWARD RESULTS SUMMARY")
    print("="*70)
    print(f"{'Year':<10} {'Return':<15} {'Final Capital':<20}")
    print("-"*70)
    for r in results_summary:
        print(f"{r['year']:<10} {r['total_return']:>13.2%} ${r['final_capital']:>18,.2f}")
    print("="*70)
    
    return results_summary


def example_optimization():
    """Example of parameter optimization"""
    print("="*70)
    print("EXAMPLE 5: Parameter Sensitivity Analysis")
    print("="*70)
    
    # Test different target volatilities
    target_vols = [0.10, 0.15, 0.20, 0.25]
    
    original_target_vol = config.TARGET_VOL
    results_summary = []
    
    try:
        for target_vol in target_vols:
            print(f"\n--- Testing Target Vol: {target_vol:.0%} ---")
            
            config.TARGET_VOL = target_vol
            
            strategy = QQQOverlayStrategy()
            results = strategy.run_backtest(
                start_date="2023-01-01",
                end_date="2023-12-31"
            )
            
            final_capital = results['capital'].iloc[-1]
            total_return = (final_capital / config.INITIAL_CAPITAL) - 1
            returns = results['portfolio_return']
            sharpe = returns.mean() / returns.std() * np.sqrt(252) if returns.std() > 0 else 0
            
            results_summary.append({
                'target_vol': target_vol,
                'total_return': total_return,
                'sharpe': sharpe
            })
    
    finally:
        config.TARGET_VOL = original_target_vol
    
    # Print comparison
    print("\n" + "="*70)
    print("PARAMETER SENSITIVITY RESULTS")
    print("="*70)
    print(f"{'Target Vol':<15} {'Return':<15} {'Sharpe Ratio':<15}")
    print("-"*70)
    for r in results_summary:
        print(f"{r['target_vol']:<15.0%} {r['total_return']:>13.2%} {r['sharpe']:>15.2f}")
    print("="*70)
    
    return results_summary


if __name__ == "__main__":
    print("\n" + "="*70)
    print("QQQ RISK OVERLAY - EXAMPLES")
    print("="*70)
    print("\nChoose an example to run:")
    print("  1. Basic Backtest")
    print("  2. Custom Configuration")
    print("  3. Component Analysis")
    print("  4. Walk-Forward Testing")
    print("  5. Parameter Sensitivity")
    print("  6. Run All Examples")
    print()
    
    choice = input("Enter choice (1-6): ").strip()
    
    if choice == "1":
        example_basic_backtest()
    elif choice == "2":
        example_custom_config()
    elif choice == "3":
        example_component_analysis()
    elif choice == "4":
        example_walk_forward()
    elif choice == "5":
        example_optimization()
    elif choice == "6":
        print("\nRunning all examples...\n")
        example_basic_backtest()
        input("\nPress Enter to continue...")
        example_custom_config()
        input("\nPress Enter to continue...")
        example_component_analysis()
        input("\nPress Enter to continue...")
        example_walk_forward()
        input("\nPress Enter to continue...")
        example_optimization()
    else:
        print("Invalid choice. Running basic example...")
        example_basic_backtest()
