"""
Backtesting Engine
Simulates trading strategy with realistic assumptions
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, Callable
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


class Backtester:
    """
    Backtesting engine for the QQQ overlay strategy
    """
    
    def __init__(self,
                 initial_capital: float = 100000,
                 transaction_cost: float = 0.001,
                 slippage: float = 0.0005):
        """
        Initialize backtester
        
        Args:
            initial_capital: Starting capital
            transaction_cost: Transaction cost as fraction (e.g., 0.001 = 10 bps)
            slippage: Slippage as fraction
        """
        self.initial_capital = initial_capital
        self.transaction_cost = transaction_cost
        self.slippage = slippage
        
        # Results storage
        self.equity_curve = []
        self.positions = []
        self.returns = []
        self.trades = []
        self.daily_logs = []
        
    def run(self,
            data: pd.DataFrame,
            strategy_func: Callable,
            rebalance_frequency: int = 1) -> pd.DataFrame:
        """
        Run backtest
        
        Args:
            data: DataFrame with price data and features
            strategy_func: Function that returns position size given row
            rebalance_frequency: Days between rebalancing (1 = daily)
            
        Returns:
            DataFrame with backtest results
        """
        print(f"Starting backtest with {len(data)} periods...")
        print(f"Initial capital: ${self.initial_capital:,.2f}")
        
        # Initialize
        capital = self.initial_capital
        position = 0.0
        prev_position = 0.0
        
        self.equity_curve = [capital]
        self.positions = [position]
        self.returns = [0.0]
        self.trades = []
        
        # Run through each period
        for i in range(1, len(data)):
            row = data.iloc[i]
            prev_row = data.iloc[i-1]
            
            # Get market return
            if 'returns' in data.columns:
                market_return = row['returns']
            else:
                market_return = (row['close'] - prev_row['close']) / prev_row['close']
            
            # Calculate portfolio return (before rebalancing)
            portfolio_return = position * market_return
            
            # Update capital
            capital = capital * (1 + portfolio_return)
            
            # Rebalancing
            if i % rebalance_frequency == 0:
                # Get target position from strategy
                try:
                    target_position = strategy_func(i, data)
                except Exception as e:
                    print(f"Error in strategy at index {i}: {e}")
                    target_position = 0.0
                
                # Calculate trade
                position_change = target_position - position
                
                # Apply transaction costs
                if abs(position_change) > 0.001:  # Only for meaningful trades
                    trade_cost = (
                        abs(position_change) * capital * 
                        (self.transaction_cost + self.slippage)
                    )
                    capital -= trade_cost
                    
                    # Log trade
                    self.trades.append({
                        'date': data.index[i] if isinstance(data.index, pd.DatetimeIndex) else i,
                        'from_position': position,
                        'to_position': target_position,
                        'position_change': position_change,
                        'cost': trade_cost,
                        'capital': capital
                    })
                
                prev_position = position
                position = target_position
            
            # Store results
            self.equity_curve.append(capital)
            self.positions.append(position)
            self.returns.append(portfolio_return)
            
            # Log daily stats
            self.daily_logs.append({
                'date': data.index[i] if isinstance(data.index, pd.DatetimeIndex) else i,
                'capital': capital,
                'position': position,
                'market_return': market_return,
                'portfolio_return': portfolio_return,
                'close': row['close']
            })
            
            # Progress update
            if i % 100 == 0:
                print(f"Progress: {i}/{len(data)} ({i/len(data)*100:.1f}%) - "
                      f"Capital: ${capital:,.2f}")
        
        print(f"\nBacktest complete!")
        print(f"Final capital: ${capital:,.2f}")
        print(f"Total return: {(capital/self.initial_capital - 1)*100:.2f}%")
        print(f"Number of trades: {len(self.trades)}")
        
        # Create results DataFrame
        results_df = pd.DataFrame(self.daily_logs)
        if isinstance(data.index, pd.DatetimeIndex):
            results_df.set_index('date', inplace=True)
        
        return results_df
    
    def get_equity_curve(self) -> pd.Series:
        """Get equity curve as Series"""
        return pd.Series(self.equity_curve)
    
    def get_positions(self) -> pd.Series:
        """Get position history as Series"""
        return pd.Series(self.positions)
    
    def get_returns(self) -> pd.Series:
        """Get returns as Series"""
        return pd.Series(self.returns)
    
    def get_trades_df(self) -> pd.DataFrame:
        """Get trades as DataFrame"""
        return pd.DataFrame(self.trades)
    
    def calculate_metrics(self) -> Dict[str, float]:
        """
        Calculate performance metrics
        
        Returns:
            Dictionary with performance metrics
        """
        equity = np.array(self.equity_curve)
        returns = np.array(self.returns)
        
        if len(equity) < 2:
            return {}
        
        # Total return
        total_return = (equity[-1] / equity[0]) - 1
        
        # Annualized return (assuming daily data)
        n_periods = len(equity) - 1
        n_years = n_periods / 252
        if n_years > 0:
            annualized_return = (1 + total_return) ** (1 / n_years) - 1
        else:
            annualized_return = 0.0
        
        # Volatility
        returns_std = np.std(returns[1:])  # Skip first zero
        annualized_vol = returns_std * np.sqrt(252)
        
        # Sharpe ratio (assuming 0% risk-free rate)
        if annualized_vol > 0:
            sharpe_ratio = annualized_return / annualized_vol
        else:
            sharpe_ratio = 0.0
        
        # Maximum drawdown
        running_max = np.maximum.accumulate(equity)
        drawdown = (equity - running_max) / running_max
        max_drawdown = np.min(drawdown)
        
        # Calmar ratio
        if max_drawdown < 0:
            calmar_ratio = annualized_return / abs(max_drawdown)
        else:
            calmar_ratio = 0.0
        
        # Win rate
        positive_returns = returns[1:] > 0
        win_rate = np.mean(positive_returns) if len(positive_returns) > 0 else 0.0
        
        # Average trade cost
        if self.trades:
            avg_trade_cost = np.mean([t['cost'] for t in self.trades])
            total_trade_cost = np.sum([t['cost'] for t in self.trades])
        else:
            avg_trade_cost = 0.0
            total_trade_cost = 0.0
        
        return {
            'total_return': total_return,
            'annualized_return': annualized_return,
            'annualized_volatility': annualized_vol,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'calmar_ratio': calmar_ratio,
            'win_rate': win_rate,
            'n_trades': len(self.trades),
            'avg_trade_cost': avg_trade_cost,
            'total_trade_cost': total_trade_cost,
            'final_capital': equity[-1]
        }
    
    def print_summary(self):
        """Print backtest summary"""
        metrics = self.calculate_metrics()
        
        print("\n" + "="*60)
        print("BACKTEST SUMMARY")
        print("="*60)
        print(f"Initial Capital:        ${self.initial_capital:,.2f}")
        print(f"Final Capital:          ${metrics['final_capital']:,.2f}")
        print(f"Total Return:           {metrics['total_return']*100:.2f}%")
        print(f"Annualized Return:      {metrics['annualized_return']*100:.2f}%")
        print(f"Annualized Volatility:  {metrics['annualized_volatility']*100:.2f}%")
        print(f"Sharpe Ratio:           {metrics['sharpe_ratio']:.2f}")
        print(f"Maximum Drawdown:       {metrics['max_drawdown']*100:.2f}%")
        print(f"Calmar Ratio:           {metrics['calmar_ratio']:.2f}")
        print(f"Win Rate:               {metrics['win_rate']*100:.2f}%")
        print(f"Number of Trades:       {metrics['n_trades']}")
        print(f"Total Transaction Cost: ${metrics['total_trade_cost']:,.2f}")
        print("="*60)
