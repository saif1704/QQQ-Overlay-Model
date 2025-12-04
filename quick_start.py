"""
Quick Start Script
Run this to verify installation and see basic functionality
"""

import sys
import warnings
warnings.filterwarnings('ignore')

def check_imports():
    """Check if all required packages are installed"""
    print("Checking package installations...")
    
    required_packages = [
        ('numpy', 'numpy'),
        ('pandas', 'pandas'),
        ('sklearn', 'scikit-learn'),
        ('yfinance', 'yfinance'),
        ('scipy', 'scipy'),
        ('matplotlib', 'matplotlib'),
    ]
    
    missing_packages = []
    
    for import_name, package_name in required_packages:
        try:
            __import__(import_name)
            print(f"  ✓ {package_name}")
        except ImportError:
            print(f"  ✗ {package_name} - MISSING")
            missing_packages.append(package_name)
    
    if missing_packages:
        print(f"\n❌ Missing packages: {', '.join(missing_packages)}")
        print("\nInstall them with:")
        print("  pip install -r requirements.txt")
        return False
    else:
        print("\n✅ All required packages installed!")
        return True


def test_data_fetch():
    """Test data fetching functionality"""
    print("\n" + "="*70)
    print("Testing Data Fetch...")
    print("="*70)
    
    try:
        from src.data import MarketDataFetcher
        
        fetcher = MarketDataFetcher("QQQ")
        data = fetcher.fetch_price_data("2024-01-01", "2024-01-31")
        
        print(f"✅ Successfully fetched {len(data)} days of QQQ data")
        print(f"   Date range: {data.index[0]} to {data.index[-1]}")
        print(f"   Columns: {', '.join(data.columns[:5])}...")
        
        return True
    except Exception as e:
        print(f"❌ Data fetch failed: {e}")
        return False


def test_model():
    """Test model functionality"""
    print("\n" + "="*70)
    print("Testing Online Ridge Model...")
    print("="*70)
    
    try:
        import numpy as np
        from src.models import OnlineRidgeModel
        
        model = OnlineRidgeModel(alpha=1.0, min_samples=10)
        
        # Generate synthetic data
        X = np.random.randn(50, 10)
        y = np.random.randn(50)
        
        # Train model
        model.partial_fit(X, y)
        
        # Make prediction
        prediction = model.predict(X[0])
        
        print(f"✅ Model trained on {model.n_samples_seen} samples")
        print(f"   Fitted: {model.is_fitted}")
        print(f"   Sample prediction: {prediction[0]:.6f}")
        
        return True
    except Exception as e:
        print(f"❌ Model test failed: {e}")
        return False


def test_ic_trust():
    """Test IC trust mechanism"""
    print("\n" + "="*70)
    print("Testing IC Trust Mechanism...")
    print("="*70)
    
    try:
        import numpy as np
        from src.models import ICTrustMechanism
        
        ic_trust = ICTrustMechanism(ic_window=10, ic_threshold=0.1)
        
        # Simulate predictions and actuals
        for i in range(20):
            pred = np.random.randn() * 0.01
            actual = pred + np.random.randn() * 0.005
            trust = ic_trust.update(pred, actual)
        
        stats = ic_trust.get_ic_stats()
        
        print(f"✅ IC Trust mechanism working")
        print(f"   Current IC: {stats['current_ic']:.4f}")
        print(f"   Current Trust: {stats['current_trust']:.4f}")
        print(f"   Observations: {stats['n_observations']}")
        
        return True
    except Exception as e:
        print(f"❌ IC Trust test failed: {e}")
        return False


def test_strategy_components():
    """Test strategy components"""
    print("\n" + "="*70)
    print("Testing Strategy Components...")
    print("="*70)
    
    try:
        import pandas as pd
        import numpy as np
        from src.strategy import VolatilityTargeting, RegimeDetector, PositionManager
        
        # Generate synthetic data
        returns = pd.Series(np.random.randn(100) * 0.01)
        prices = pd.Series(100 * np.exp(returns.cumsum()))
        
        # Test volatility targeting
        vol_targeting = VolatilityTargeting(target_vol=0.15)
        vol_scale = vol_targeting.get_position_scale(returns)
        
        # Test regime detector
        regime_detector = RegimeDetector()
        regime = regime_detector.detect_regime(prices, returns)
        
        # Test position manager
        position_manager = PositionManager()
        position = position_manager.calculate_position(
            ml_signal=0.5,
            ic_trust=0.7,
            vol_scale=vol_scale,
            regime_adjustment=0.8,
            max_regime_leverage=1.5
        )
        
        print(f"✅ Strategy components working")
        print(f"   Vol Scale: {vol_scale:.4f}")
        print(f"   Regime: {regime.value}")
        print(f"   Position: {position:.4f}")
        
        return True
    except Exception as e:
        print(f"❌ Strategy test failed: {e}")
        return False


def run_mini_backtest():
    """Run a quick mini backtest"""
    print("\n" + "="*70)
    print("Running Mini Backtest (2024 YTD)...")
    print("="*70)
    
    try:
        from main import QQQOverlayStrategy
        
        strategy = QQQOverlayStrategy()
        results = strategy.run_backtest(
            start_date="2024-01-01",
            end_date="2024-11-30"
        )
        
        print("\n✅ Mini backtest completed successfully!")
        
        return True
    except Exception as e:
        print(f"❌ Mini backtest failed: {e}")
        print("\nThis might be due to data availability or internet connection.")
        return False


def main():
    """Run all quick start tests"""
    print("\n" + "="*70)
    print("QQQ RISK OVERLAY MODEL - QUICK START")
    print("="*70)
    
    tests = [
        ("Package Check", check_imports),
        ("Data Fetch", test_data_fetch),
        ("Model Test", test_model),
        ("IC Trust Test", test_ic_trust),
        ("Strategy Components", test_strategy_components),
        ("Mini Backtest", run_mini_backtest),
    ]
    
    results = []
    
    for test_name, test_func in tests:
        try:
            success = test_func()
            results.append((test_name, success))
        except Exception as e:
            print(f"\n❌ {test_name} failed with error: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "="*70)
    print("QUICK START SUMMARY")
    print("="*70)
    
    for test_name, success in results:
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"{test_name:.<50} {status}")
    
    passed = sum(1 for _, success in results if success)
    total = len(results)
    
    print("="*70)
    print(f"\nTests Passed: {passed}/{total}")
    
    if passed == total:
        print("\n🎉 All tests passed! System is ready to use.")
        print("\nNext steps:")
        print("  1. Run full backtest: python main.py")
        print("  2. Try examples: python example.py")
        print("  3. Customize config: edit config.py")
    else:
        print("\n⚠️  Some tests failed. Please check the errors above.")
        print("   Most common issues:")
        print("   - Missing packages: run 'pip install -r requirements.txt'")
        print("   - Internet connection for data fetching")
    
    print()


if __name__ == "__main__":
    main()
