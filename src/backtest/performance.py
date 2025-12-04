"""
Performance Analysis Tools
"""

import numpy as np
import pandas as pd
from typing import Optional, Dict
import warnings
warnings.filterwarnings('ignore')


class PerformanceAnalyzer:
    """
    Analyzes strategy performance with advanced metrics
    """
    
    def __init__(self, results_df: pd.DataFrame):
        """
        Initialize performance analyzer
        
        Args:
            results_df: DataFrame with backtest results
        """
        self.results = results_df
        self.returns = results_df['portfolio_return'] if 'portfolio_return' in results_df.columns else None
        self.equity = results_df['capital'] if 'capital' in results_df.columns else None
        
    def calculate_sharpe_ratio(self, 
                              risk_free_rate: float = 0.0,
                              periods_per_year: int = 252) -> float:
        """Calculate Sharpe ratio"""
        if self.returns is None or len(self.returns) < 2:
            return 0.0
        
        excess_returns = self.returns - (risk_free_rate / periods_per_year)
        
        if excess_returns.std() == 0:
            return 0.0
        
        sharpe = np.sqrt(periods_per_year) * (excess_returns.mean() / excess_returns.std())
        return sharpe
    
    def calculate_sortino_ratio(self,
                                risk_free_rate: float = 0.0,
                                periods_per_year: int = 252) -> float:
        """Calculate Sortino ratio (uses downside deviation)"""
        if self.returns is None or len(self.returns) < 2:
            return 0.0
        
        excess_returns = self.returns - (risk_free_rate / periods_per_year)
        downside_returns = excess_returns[excess_returns < 0]
        
        if len(downside_returns) == 0 or downside_returns.std() == 0:
            return 0.0
        
        sortino = np.sqrt(periods_per_year) * (excess_returns.mean() / downside_returns.std())
        return sortino
    
    def calculate_max_drawdown(self) -> Dict[str, float]:
        """Calculate maximum drawdown and related metrics"""
        if self.equity is None or len(self.equity) < 2:
            return {'max_drawdown': 0.0, 'max_drawdown_duration': 0}
        
        running_max = self.equity.expanding().max()
        drawdown = (self.equity - running_max) / running_max
        
        max_dd = drawdown.min()
        
        # Calculate drawdown duration
        dd_duration = 0
        current_dd_duration = 0
        for dd in drawdown:
            if dd < 0:
                current_dd_duration += 1
                dd_duration = max(dd_duration, current_dd_duration)
            else:
                current_dd_duration = 0
        
        return {
            'max_drawdown': max_dd,
            'max_drawdown_duration': dd_duration,
            'current_drawdown': drawdown.iloc[-1]
        }
    
    def calculate_calmar_ratio(self, periods_per_year: int = 252) -> float:
        """Calculate Calmar ratio (return / max drawdown)"""
        if self.returns is None or len(self.returns) < 2:
            return 0.0
        
        annual_return = self.returns.mean() * periods_per_year
        max_dd_info = self.calculate_max_drawdown()
        max_dd = abs(max_dd_info['max_drawdown'])
        
        if max_dd == 0:
            return 0.0
        
        return annual_return / max_dd
    
    def calculate_information_ratio(self, 
                                   benchmark_returns: pd.Series,
                                   periods_per_year: int = 252) -> float:
        """Calculate information ratio vs benchmark"""
        if self.returns is None or len(self.returns) < 2:
            return 0.0
        
        # Align returns
        active_returns = self.returns - benchmark_returns
        
        if active_returns.std() == 0:
            return 0.0
        
        ir = np.sqrt(periods_per_year) * (active_returns.mean() / active_returns.std())
        return ir
    
    def calculate_var(self, confidence: float = 0.95) -> float:
        """Calculate Value at Risk"""
        if self.returns is None or len(self.returns) < 2:
            return 0.0
        
        return np.percentile(self.returns, (1 - confidence) * 100)
    
    def calculate_cvar(self, confidence: float = 0.95) -> float:
        """Calculate Conditional Value at Risk (Expected Shortfall)"""
        if self.returns is None or len(self.returns) < 2:
            return 0.0
        
        var = self.calculate_var(confidence)
        cvar = self.returns[self.returns <= var].mean()
        
        return cvar
    
    def calculate_win_rate(self) -> Dict[str, float]:
        """Calculate win rate metrics"""
        if self.returns is None or len(self.returns) < 2:
            return {'win_rate': 0.0, 'avg_win': 0.0, 'avg_loss': 0.0}
        
        wins = self.returns[self.returns > 0]
        losses = self.returns[self.returns < 0]
        
        win_rate = len(wins) / len(self.returns) if len(self.returns) > 0 else 0.0
        avg_win = wins.mean() if len(wins) > 0 else 0.0
        avg_loss = losses.mean() if len(losses) > 0 else 0.0
        
        # Profit factor
        total_wins = wins.sum()
        total_losses = abs(losses.sum())
        profit_factor = total_wins / total_losses if total_losses != 0 else 0.0
        
        return {
            'win_rate': win_rate,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'profit_factor': profit_factor
        }
    
    def calculate_stability(self) -> float:
        """Calculate equity curve stability (R-squared of linear regression)"""
        if self.equity is None or len(self.equity) < 2:
            return 0.0
        
        x = np.arange(len(self.equity))
        y = self.equity.values
        
        # Linear regression
        coeffs = np.polyfit(x, y, 1)
        y_pred = np.polyval(coeffs, x)
        
        # R-squared
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        
        if ss_tot == 0:
            return 0.0
        
        r_squared = 1 - (ss_res / ss_tot)
        return r_squared
    
    def generate_report(self, benchmark_returns: Optional[pd.Series] = None) -> Dict:
        """
        Generate comprehensive performance report
        
        Args:
            benchmark_returns: Optional benchmark returns for comparison
            
        Returns:
            Dictionary with all performance metrics
        """
        report = {}
        
        # Basic metrics
        if self.returns is not None and len(self.returns) > 0:
            report['total_return'] = (self.equity.iloc[-1] / self.equity.iloc[0]) - 1
            report['annualized_return'] = self.returns.mean() * 252
            report['annualized_volatility'] = self.returns.std() * np.sqrt(252)
        
        # Risk-adjusted metrics
        report['sharpe_ratio'] = self.calculate_sharpe_ratio()
        report['sortino_ratio'] = self.calculate_sortino_ratio()
        report['calmar_ratio'] = self.calculate_calmar_ratio()
        
        # Drawdown metrics
        dd_metrics = self.calculate_max_drawdown()
        report.update(dd_metrics)
        
        # Win rate metrics
        win_metrics = self.calculate_win_rate()
        report.update(win_metrics)
        
        # Risk metrics
        report['var_95'] = self.calculate_var(0.95)
        report['cvar_95'] = self.calculate_cvar(0.95)
        
        # Stability
        report['equity_stability'] = self.calculate_stability()
        
        # Benchmark comparison
        if benchmark_returns is not None:
            report['information_ratio'] = self.calculate_information_ratio(benchmark_returns)
            
            # Benchmark metrics
            benchmark_total_return = (1 + benchmark_returns).prod() - 1
            report['excess_return'] = report['total_return'] - benchmark_total_return
        
        return report
    
    def print_report(self, benchmark_returns: Optional[pd.Series] = None):
        """Print formatted performance report"""
        report = self.generate_report(benchmark_returns)
        
        print("\n" + "="*70)
        print("PERFORMANCE ANALYSIS REPORT")
        print("="*70)
        
        print("\n--- Return Metrics ---")
        print(f"Total Return:              {report.get('total_return', 0)*100:>10.2f}%")
        print(f"Annualized Return:         {report.get('annualized_return', 0)*100:>10.2f}%")
        print(f"Annualized Volatility:     {report.get('annualized_volatility', 0)*100:>10.2f}%")
        
        if 'excess_return' in report:
            print(f"Excess Return vs Benchmark: {report['excess_return']*100:>10.2f}%")
        
        print("\n--- Risk-Adjusted Metrics ---")
        print(f"Sharpe Ratio:              {report.get('sharpe_ratio', 0):>10.2f}")
        print(f"Sortino Ratio:             {report.get('sortino_ratio', 0):>10.2f}")
        print(f"Calmar Ratio:              {report.get('calmar_ratio', 0):>10.2f}")
        
        if 'information_ratio' in report:
            print(f"Information Ratio:         {report['information_ratio']:>10.2f}")
        
        print("\n--- Drawdown Metrics ---")
        print(f"Maximum Drawdown:          {report.get('max_drawdown', 0)*100:>10.2f}%")
        print(f"Max DD Duration:           {report.get('max_drawdown_duration', 0):>10.0f} days")
        print(f"Current Drawdown:          {report.get('current_drawdown', 0)*100:>10.2f}%")
        
        print("\n--- Win/Loss Metrics ---")
        print(f"Win Rate:                  {report.get('win_rate', 0)*100:>10.2f}%")
        print(f"Average Win:               {report.get('avg_win', 0)*100:>10.2f}%")
        print(f"Average Loss:              {report.get('avg_loss', 0)*100:>10.2f}%")
        print(f"Profit Factor:             {report.get('profit_factor', 0):>10.2f}")
        
        print("\n--- Risk Metrics ---")
        print(f"Value at Risk (95%):       {report.get('var_95', 0)*100:>10.2f}%")
        print(f"CVaR / ES (95%):           {report.get('cvar_95', 0)*100:>10.2f}%")
        
        print("\n--- Stability ---")
        print(f"Equity Curve R²:           {report.get('equity_stability', 0):>10.2f}")
        
        print("="*70 + "\n")
    
    def plot_results(self):
        """Plot performance results"""
        try:
            import matplotlib.pyplot as plt
            
            fig, axes = plt.subplots(3, 1, figsize=(14, 10))
            
            # Equity curve
            axes[0].plot(self.equity.index, self.equity.values, 
                        label='Strategy', linewidth=2)
            axes[0].set_title('Equity Curve', fontsize=14, fontweight='bold')
            axes[0].set_ylabel('Capital ($)')
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)
            
            # Drawdown
            running_max = self.equity.expanding().max()
            drawdown = (self.equity - running_max) / running_max * 100
            axes[1].fill_between(drawdown.index, drawdown.values, 0, 
                                alpha=0.3, color='red', label='Drawdown')
            axes[1].set_title('Drawdown', fontsize=14, fontweight='bold')
            axes[1].set_ylabel('Drawdown (%)')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
            
            # Returns distribution
            axes[2].hist(self.returns.dropna() * 100, bins=50, 
                        alpha=0.7, edgecolor='black')
            axes[2].axvline(0, color='red', linestyle='--', linewidth=2)
            axes[2].set_title('Returns Distribution', fontsize=14, fontweight='bold')
            axes[2].set_xlabel('Return (%)')
            axes[2].set_ylabel('Frequency')
            axes[2].grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
            
        except ImportError:
            print("Matplotlib not available for plotting")
