#!/usr/bin/env python3
"""
Analyze how international ETFs performed during US market drawdowns.
Includes cross-sectional dispersion and correlation concentration metrics.
Designed for Jupyter Notebook - displays plots inline.

To use in Jupyter Notebook, copy and paste this code or run:
    %run analyze_drawdowns_jupyter.py
"""

import requests
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import zipfile
import io
import os
import numpy as np
from datetime import datetime, timedelta

# Configure matplotlib for inline display
plt.rcParams['figure.figsize'] = (14, 8)
plt.rcParams['font.size'] = 10
# Uncomment the line below if running in Jupyter Notebook:
# %matplotlib inline

# API Configuration
API_BASE_URL = "https://firstratedata.com/api"
USER_ID = "q25wo1alJkaM--WwN6tpzA"

# ETFs to analyze - US benchmark + international
ETFS_TO_ANALYZE = {
    # US Benchmarks
    'SPY': 'US S&P 500',
    'QQQ': 'US Nasdaq 100',
    
    # Regional
    'EFA': 'Developed ex-US',
    'EEM': 'Emerging Markets',
    'VGK': 'Europe',
    
    # Major Countries
    'EWJ': 'Japan',
    'FXI': 'China',
    'EWZ': 'Brazil',
    'EWG': 'Germany',
    'EWU': 'UK',
    'EWC': 'Canada',
    'EWA': 'Australia',
    'EWY': 'South Korea',
    'EWT': 'Taiwan',
    'INDA': 'India',
    'EWH': 'Hong Kong',
    'EWL': 'Switzerland',
    'EWW': 'Mexico',
    'EWQ': 'France',
    'EWP': 'Spain',
    'EWI': 'Italy',
    'EIS': 'Israel',
    'EZA': 'South Africa',
    'THD': 'Thailand',
    'EWS': 'Singapore',
    'EWM': 'Malaysia',
    'TUR': 'Turkey',
    'EPOL': 'Poland',
    'ECH': 'Chile',
}


def download_etf_data(target_tickers, period='full', timeframe='1day'):
    """Download ETF data from the API."""
    url = f"{API_BASE_URL}/data_file"
    
    print(f"Downloading ETF data...")
    
    # Group tickers by first letter
    ticker_ranges = set()
    for ticker in target_tickers:
        if ticker:
            ticker_ranges.add(ticker[0].upper())
    
    print(f"Downloading {len(ticker_ranges)} ticker ranges: {sorted(ticker_ranges)}")
    
    all_zip_contents = []
    for letter in sorted(ticker_ranges):
        params = {
            'type': 'etf',
            'period': period,
            'timeframe': timeframe,
            'ticker_range': letter,
            'userid': USER_ID
        }
        
        print(f"  Range '{letter}'...", end=' ', flush=True)
        response = requests.get(url, params=params, allow_redirects=True)
        response.raise_for_status()
        
        if len(response.content) > 100:
            all_zip_contents.append(response.content)
            print(f"{len(response.content) / (1024*1024):.2f} MB")
        else:
            print("skipped")
    
    return all_zip_contents


def parse_zip_data(zip_contents, target_tickers):
    """Parse zip archives and extract CSV data."""
    all_data = {}
    
    for zip_content in zip_contents:
        if len(zip_content) < 100:
            continue
            
        try:
            with zipfile.ZipFile(io.BytesIO(zip_content)) as zf:
                for filename in zf.namelist():
                    if filename.endswith('.txt') or filename.endswith('.csv'):
                        basename = os.path.basename(filename)
                        ticker = basename.split('_')[0]
                        
                        if ticker not in target_tickers:
                            continue
                        
                        with zf.open(filename) as f:
                            try:
                                df = pd.read_csv(f, header=None, 
                                                names=['DateTime', 'Open', 'High', 'Low', 'Close', 'Volume'])
                                df['DateTime'] = pd.to_datetime(df['DateTime'])
                                df.set_index('DateTime', inplace=True)
                                all_data[ticker] = df
                            except Exception as e:
                                print(f"Error parsing {filename}: {e}")
        except zipfile.BadZipFile:
            continue
    
    print(f"Parsed {len(all_data)} ETFs")
    return all_data


def build_returns_dataframe(all_data):
    """Build a DataFrame of daily returns for all ETFs."""
    # Extract close prices
    prices = {}
    for ticker, df in all_data.items():
        prices[ticker] = df['Close']
    
    # Combine into single DataFrame
    prices_df = pd.DataFrame(prices)
    
    # Calculate daily returns
    returns_df = prices_df.pct_change().dropna()
    
    return prices_df, returns_df


def compute_cross_sectional_dispersion(returns_df, window=21):
    """
    Compute cross-sectional dispersion (std of returns across ETFs).
    This measures how much returns vary across different markets at each point in time.
    High dispersion = markets moving independently
    Low dispersion = markets moving together
    """
    # Daily cross-sectional standard deviation
    daily_dispersion = returns_df.std(axis=1)
    
    # Rolling average for smoothing
    rolling_dispersion = daily_dispersion.rolling(window=window).mean()
    
    return daily_dispersion, rolling_dispersion


def compute_correlation_concentration(returns_df, window=63):
    """
    Track correlation concentration using top eigenvalue share.
    High concentration = one dominant factor driving all markets (high correlation)
    Low concentration = markets driven by diverse factors (low correlation)
    
    Returns rolling eigenvalue ratio (top eigenvalue / sum of all eigenvalues)
    """
    eigenvalue_ratios = []
    dates = []
    
    # Use rolling window
    for i in range(window, len(returns_df)):
        window_returns = returns_df.iloc[i-window:i]
        
        # Drop columns with missing data in this window
        window_returns = window_returns.dropna(axis=1)
        
        if len(window_returns.columns) < 3:
            continue
        
        try:
            # Compute correlation matrix
            corr_matrix = window_returns.corr()
            
            # Compute eigenvalues
            eigenvalues = np.linalg.eigvalsh(corr_matrix)
            eigenvalues = np.sort(eigenvalues)[::-1]  # Sort descending
            
            # Top eigenvalue share
            top_eigenvalue_share = eigenvalues[0] / np.sum(eigenvalues)
            
            eigenvalue_ratios.append(top_eigenvalue_share)
            dates.append(returns_df.index[i])
        except:
            continue
    
    return pd.Series(eigenvalue_ratios, index=dates)


def find_drawdown_periods(prices, threshold=-0.15):
    """Find periods where the price dropped more than threshold from peak."""
    drawdowns = []
    
    running_max = prices.expanding().max()
    drawdown = (prices - running_max) / running_max
    
    in_drawdown = False
    peak_date = None
    trough_date = None
    max_dd = 0
    
    for date, dd in drawdown.items():
        if not in_drawdown and dd < threshold:
            in_drawdown = True
            peak_idx = running_max[:date].idxmax()
            peak_date = peak_idx
            trough_date = date
            max_dd = dd
        elif in_drawdown:
            if dd < max_dd:
                trough_date = date
                max_dd = dd
            elif dd > -0.05:
                drawdowns.append({
                    'peak_date': peak_date,
                    'trough_date': trough_date,
                    'drawdown_pct': max_dd * 100,
                    'recovery_date': date
                })
                in_drawdown = False
                peak_date = None
                trough_date = None
                max_dd = 0
    
    if in_drawdown and peak_date is not None:
        drawdowns.append({
            'peak_date': peak_date,
            'trough_date': trough_date,
            'drawdown_pct': max_dd * 100,
            'recovery_date': None
        })
    
    return drawdowns


def calculate_period_return(df, start_date, end_date):
    """Calculate return for a specific period."""
    try:
        mask = (df.index >= start_date) & (df.index <= end_date)
        period_prices = df.loc[mask, 'Close']
        
        if len(period_prices) < 2:
            return None
        
        return (period_prices.iloc[-1] / period_prices.iloc[0] - 1) * 100
    except:
        return None


def analyze_drawdown_periods(all_data, spy_drawdowns):
    """Analyze how each ETF performed during SPY drawdown periods."""
    results = []
    
    for dd in spy_drawdowns:
        peak = dd['peak_date']
        trough = dd['trough_date']
        
        period_results = {
            'Period': f"{peak.strftime('%Y-%m')} to {trough.strftime('%Y-%m')}",
            'Peak Date': peak,
            'Trough Date': trough,
            'Duration (days)': (trough - peak).days,
        }
        
        for ticker, name in ETFS_TO_ANALYZE.items():
            if ticker in all_data:
                ret = calculate_period_return(all_data[ticker], peak, trough)
                period_results[f'{name} ({ticker})'] = ret
        
        results.append(period_results)
    
    return results


def plot_dispersion_analysis(returns_df, spy_prices, spy_drawdowns):
    """Plot cross-sectional dispersion with drawdown periods highlighted."""
    daily_disp, rolling_disp = compute_cross_sectional_dispersion(returns_df)
    
    fig, axes = plt.subplots(2, 1, figsize=(16, 10), sharex=True)
    
    # Plot 1: SPY price with drawdowns
    ax1 = axes[0]
    ax1.plot(spy_prices.index, spy_prices.values, 'b-', linewidth=1.5, label='SPY')
    ax1.set_ylabel('SPY Price', fontsize=11)
    ax1.set_title('SPY Price with Drawdown Periods Highlighted', fontsize=12, fontweight='bold')
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.3)
    
    # Highlight drawdown periods
    for dd in spy_drawdowns:
        ax1.axvspan(dd['peak_date'], dd['trough_date'], alpha=0.3, color='red')
    
    # Plot 2: Cross-sectional dispersion
    ax2 = axes[1]
    ax2.plot(daily_disp.index, daily_disp.values * 100, 'gray', alpha=0.3, linewidth=0.5, label='Daily')
    ax2.plot(rolling_disp.index, rolling_disp.values * 100, 'b-', linewidth=1.5, label='21-day Rolling Avg')
    ax2.set_ylabel('Cross-Sectional Dispersion (%)', fontsize=11)
    ax2.set_xlabel('Date', fontsize=11)
    ax2.set_title('Cross-Sectional Return Dispersion (Std Dev of Returns Across ETFs)', fontsize=12, fontweight='bold')
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)
    
    # Highlight drawdown periods
    for dd in spy_drawdowns:
        ax2.axvspan(dd['peak_date'], dd['trough_date'], alpha=0.3, color='red')
    
    plt.tight_layout()
    plt.savefig('plots/cross_sectional_dispersion.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    return daily_disp, rolling_disp


def plot_correlation_concentration(returns_df, spy_prices, spy_drawdowns):
    """Plot correlation concentration (top eigenvalue share) over time."""
    eigen_ratio = compute_correlation_concentration(returns_df, window=63)
    
    fig, axes = plt.subplots(2, 1, figsize=(16, 10), sharex=True)
    
    # Plot 1: SPY price with drawdowns
    ax1 = axes[0]
    ax1.plot(spy_prices.index, spy_prices.values, 'b-', linewidth=1.5, label='SPY')
    ax1.set_ylabel('SPY Price', fontsize=11)
    ax1.set_title('SPY Price with Drawdown Periods Highlighted', fontsize=12, fontweight='bold')
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.3)
    
    for dd in spy_drawdowns:
        ax1.axvspan(dd['peak_date'], dd['trough_date'], alpha=0.3, color='red')
    
    # Plot 2: Correlation concentration
    ax2 = axes[1]
    ax2.plot(eigen_ratio.index, eigen_ratio.values * 100, 'purple', linewidth=1.5)
    ax2.axhline(y=eigen_ratio.mean() * 100, color='gray', linestyle='--', alpha=0.7, 
                label=f'Mean: {eigen_ratio.mean()*100:.1f}%')
    ax2.set_ylabel('Top Eigenvalue Share (%)', fontsize=11)
    ax2.set_xlabel('Date', fontsize=11)
    ax2.set_title('Correlation Concentration (Top Eigenvalue / Sum of Eigenvalues)\nHigher = Markets More Correlated', 
                 fontsize=12, fontweight='bold')
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)
    
    for dd in spy_drawdowns:
        ax2.axvspan(dd['peak_date'], dd['trough_date'], alpha=0.3, color='red')
    
    plt.tight_layout()
    plt.savefig('plots/correlation_concentration.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    return eigen_ratio


def plot_dispersion_vs_concentration(returns_df, spy_drawdowns):
    """Plot dispersion vs concentration together to see relationship."""
    daily_disp, rolling_disp = compute_cross_sectional_dispersion(returns_df)
    eigen_ratio = compute_correlation_concentration(returns_df, window=63)
    
    # Align the series
    common_dates = rolling_disp.dropna().index.intersection(eigen_ratio.index)
    disp_aligned = rolling_disp.loc[common_dates]
    eigen_aligned = eigen_ratio.loc[common_dates]
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Plot 1: Time series of both
    ax1 = axes[0, 0]
    ax1.plot(disp_aligned.index, disp_aligned.values * 100, 'b-', linewidth=1.5, label='Dispersion')
    ax1.set_ylabel('Dispersion (%)', color='blue', fontsize=11)
    ax1.tick_params(axis='y', labelcolor='blue')
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.3)
    
    ax1b = ax1.twinx()
    ax1b.plot(eigen_aligned.index, eigen_aligned.values * 100, 'purple', linewidth=1.5, label='Concentration')
    ax1b.set_ylabel('Concentration (%)', color='purple', fontsize=11)
    ax1b.tick_params(axis='y', labelcolor='purple')
    ax1b.legend(loc='upper right')
    
    ax1.set_title('Dispersion vs Correlation Concentration Over Time', fontsize=12, fontweight='bold')
    
    for dd in spy_drawdowns:
        ax1.axvspan(dd['peak_date'], dd['trough_date'], alpha=0.2, color='red')
    
    # Plot 2: Scatter plot
    ax2 = axes[0, 1]
    ax2.scatter(disp_aligned.values * 100, eigen_aligned.values * 100, alpha=0.3, s=10)
    ax2.set_xlabel('Cross-Sectional Dispersion (%)', fontsize=11)
    ax2.set_ylabel('Correlation Concentration (%)', fontsize=11)
    ax2.set_title('Dispersion vs Concentration Scatter', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    # Add correlation coefficient
    corr = np.corrcoef(disp_aligned.values, eigen_aligned.values)[0, 1]
    ax2.text(0.05, 0.95, f'Correlation: {corr:.3f}', transform=ax2.transAxes, 
             fontsize=11, verticalalignment='top', 
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # Plot 3: Dispersion during drawdowns vs normal
    ax3 = axes[1, 0]
    
    # Classify each date as drawdown or not
    is_drawdown = pd.Series(False, index=disp_aligned.index)
    for dd in spy_drawdowns:
        mask = (disp_aligned.index >= dd['peak_date']) & (disp_aligned.index <= dd['trough_date'])
        is_drawdown[mask] = True
    
    drawdown_disp = disp_aligned[is_drawdown].values * 100
    normal_disp = disp_aligned[~is_drawdown].values * 100
    
    ax3.hist(normal_disp, bins=50, alpha=0.7, label=f'Normal (mean: {normal_disp.mean():.2f}%)', density=True)
    ax3.hist(drawdown_disp, bins=30, alpha=0.7, label=f'Drawdown (mean: {drawdown_disp.mean():.2f}%)', density=True)
    ax3.set_xlabel('Cross-Sectional Dispersion (%)', fontsize=11)
    ax3.set_ylabel('Density', fontsize=11)
    ax3.set_title('Dispersion Distribution: Normal vs Drawdown Periods', fontsize=12, fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Concentration during drawdowns vs normal
    ax4 = axes[1, 1]
    
    is_drawdown_eigen = pd.Series(False, index=eigen_aligned.index)
    for dd in spy_drawdowns:
        mask = (eigen_aligned.index >= dd['peak_date']) & (eigen_aligned.index <= dd['trough_date'])
        is_drawdown_eigen[mask] = True
    
    drawdown_conc = eigen_aligned[is_drawdown_eigen].values * 100
    normal_conc = eigen_aligned[~is_drawdown_eigen].values * 100
    
    ax4.hist(normal_conc, bins=50, alpha=0.7, label=f'Normal (mean: {normal_conc.mean():.2f}%)', density=True)
    ax4.hist(drawdown_conc, bins=30, alpha=0.7, label=f'Drawdown (mean: {drawdown_conc.mean():.2f}%)', density=True)
    ax4.set_xlabel('Correlation Concentration (%)', fontsize=11)
    ax4.set_ylabel('Density', fontsize=11)
    ax4.set_title('Concentration Distribution: Normal vs Drawdown Periods', fontsize=12, fontweight='bold')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('plots/dispersion_concentration_analysis.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # Print statistics
    print("\n" + "=" * 70)
    print("DISPERSION & CONCENTRATION STATISTICS")
    print("=" * 70)
    print(f"\nCross-Sectional Dispersion:")
    print(f"  Normal periods mean:   {normal_disp.mean():.3f}%")
    print(f"  Drawdown periods mean: {drawdown_disp.mean():.3f}%")
    print(f"  Ratio (Drawdown/Normal): {drawdown_disp.mean()/normal_disp.mean():.2f}x")
    
    print(f"\nCorrelation Concentration:")
    print(f"  Normal periods mean:   {normal_conc.mean():.1f}%")
    print(f"  Drawdown periods mean: {drawdown_conc.mean():.1f}%")
    print(f"  Ratio (Drawdown/Normal): {drawdown_conc.mean()/normal_conc.mean():.2f}x")
    
    print(f"\nCorrelation between Dispersion and Concentration: {corr:.3f}")


def plot_drawdown_comparison(all_data, drawdown_info):
    """Plot comparison of ETF performance during a specific drawdown."""
    peak = drawdown_info['peak_date']
    trough = drawdown_info['trough_date']
    
    start_view = peak - timedelta(days=30)
    end_view = trough + timedelta(days=60)
    
    fig, ax = plt.subplots(figsize=(16, 10))
    
    returns_at_trough = {}
    
    for ticker, name in ETFS_TO_ANALYZE.items():
        if ticker in all_data:
            df = all_data[ticker]
            mask = (df.index >= start_view) & (df.index <= end_view)
            prices = df.loc[mask, 'Close']
            
            if len(prices) > 10:
                peak_mask = df.index <= peak
                if peak_mask.any():
                    peak_prices = df.loc[peak_mask, 'Close']
                    if len(peak_prices) > 0:
                        peak_price = peak_prices.iloc[-1]
                        normalized = (prices / peak_price) * 100
                        
                        trough_mask = df.index <= trough
                        if trough_mask.any():
                            trough_prices = df.loc[trough_mask, 'Close']
                            if len(trough_prices) > 0:
                                trough_price = trough_prices.iloc[-1]
                                ret = (trough_price / peak_price - 1) * 100
                                returns_at_trough[f'{name} ({ticker})'] = ret
                        
                        if ticker in ['SPY', 'QQQ']:
                            ax.plot(normalized.index, normalized.values, label=f'{name} ({ticker})', 
                                   linewidth=3, alpha=0.9)
                        else:
                            ax.plot(normalized.index, normalized.values, label=f'{name} ({ticker})', 
                                   linewidth=1.5, alpha=0.7)
    
    ax.axvline(x=peak, color='green', linestyle='--', alpha=0.7, label='Peak')
    ax.axvline(x=trough, color='red', linestyle='--', alpha=0.7, label='Trough')
    ax.axhline(y=100, color='gray', linestyle='--', alpha=0.5)
    
    period_name = f"{peak.strftime('%b %Y')} to {trough.strftime('%b %Y')}"
    spy_dd = returns_at_trough.get('US S&P 500 (SPY)', 0)
    
    ax.set_title(f'Market Drawdown: {period_name}\nSPY Drawdown: {spy_dd:.1f}%', 
                fontsize=14, fontweight='bold')
    ax.set_xlabel('Date', fontsize=11)
    ax.set_ylabel('Normalized Price (Peak = 100)', fontsize=11)
    ax.legend(loc='lower left', fontsize=8, ncol=3)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    safe_name = f"drawdown_{peak.strftime('%Y%m')}_{trough.strftime('%Y%m')}"
    plt.savefig(f'plots/{safe_name}.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    return returns_at_trough


def create_summary_heatmap(all_results):
    """Create a heatmap showing performance across all drawdown periods."""
    data = {}
    periods = []
    
    for result in all_results:
        period = result['Period']
        periods.append(period)
        
        for key, value in result.items():
            if key not in ['Period', 'Peak Date', 'Trough Date', 'Duration (days)'] and value is not None:
                if key not in data:
                    data[key] = {}
                data[key][period] = value
    
    df = pd.DataFrame(data).T
    
    df['Average'] = df.mean(axis=1)
    df = df.sort_values('Average', ascending=False)
    df = df.drop('Average', axis=1)
    
    fig, ax = plt.subplots(figsize=(14, 12))
    
    sns.heatmap(df, annot=True, fmt='.1f', cmap='RdYlGn', center=0,
                ax=ax, cbar_kws={'label': 'Return %'},
                annot_kws={'size': 9})
    
    ax.set_title('International ETF Performance During US Market Drawdowns (>15%)\n(Return % during peak-to-trough)', 
                fontsize=14, fontweight='bold')
    ax.set_xlabel('Drawdown Period', fontsize=11)
    ax.set_ylabel('ETF', fontsize=11)
    
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig('plots/drawdown_heatmap.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    return df


def create_relative_performance_chart(all_results):
    """Create chart showing performance relative to SPY during drawdowns."""
    relative_data = {}
    periods = []
    
    for result in all_results:
        period = result['Period']
        periods.append(period)
        
        spy_return = result.get('US S&P 500 (SPY)')
        if spy_return is None:
            continue
            
        for key, value in result.items():
            if key not in ['Period', 'Peak Date', 'Trough Date', 'Duration (days)', 'US S&P 500 (SPY)'] and value is not None:
                if key not in relative_data:
                    relative_data[key] = {}
                relative_data[key][period] = value - spy_return
    
    df = pd.DataFrame(relative_data).T
    
    df['Avg Relative'] = df.mean(axis=1)
    df = df.sort_values('Avg Relative', ascending=False)
    
    fig, ax = plt.subplots(figsize=(12, 10))
    
    colors = ['green' if x > 0 else 'red' for x in df['Avg Relative']]
    bars = ax.barh(df.index, df['Avg Relative'], color=colors, alpha=0.7)
    
    ax.axvline(x=0, color='black', linewidth=1)
    ax.set_xlabel('Average Relative Performance vs SPY (%)', fontsize=11)
    ax.set_ylabel('ETF', fontsize=11)
    ax.set_title('Average Relative Performance During US Drawdowns (>15%)\n(Positive = Outperformed SPY, Negative = Underperformed)', 
                fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')
    
    for bar, val in zip(bars, df['Avg Relative']):
        ax.text(val + 0.5 if val >= 0 else val - 0.5, bar.get_y() + bar.get_height()/2,
                f'{val:.1f}%', va='center', ha='left' if val >= 0 else 'right', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('plots/relative_performance_drawdowns.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    return df


def print_detailed_analysis(all_results, spy_drawdowns):
    """Print detailed analysis of each drawdown period."""
    print("\n" + "=" * 80)
    print("DETAILED DRAWDOWN ANALYSIS")
    print("=" * 80)
    
    for i, (result, dd_info) in enumerate(zip(all_results, spy_drawdowns)):
        print(f"\n{'─' * 80}")
        print(f"DRAWDOWN {i+1}: {result['Period']}")
        print(f"Duration: {result['Duration (days)']} days")
        print(f"SPY Peak-to-Trough: {result.get('US S&P 500 (SPY)', 'N/A'):.1f}%")
        print(f"{'─' * 80}")
        
        returns = {k: v for k, v in result.items() 
                   if k not in ['Period', 'Peak Date', 'Trough Date', 'Duration (days)'] and v is not None}
        sorted_returns = sorted(returns.items(), key=lambda x: x[1], reverse=True)
        
        print("\nBest Performers (least decline):")
        for name, ret in sorted_returns[:5]:
            print(f"  {name}: {ret:+.1f}%")
        
        print("\nWorst Performers (most decline):")
        for name, ret in sorted_returns[-5:]:
            print(f"  {name}: {ret:+.1f}%")


# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    # Create output directory
    os.makedirs('plots', exist_ok=True)
    
    print("=" * 80)
    print("US Market Drawdown Analysis")
    print("With Cross-Sectional Dispersion & Correlation Concentration")
    print("=" * 80)
    
    # Download data
    target_tickers = set(ETFS_TO_ANALYZE.keys())
    zip_contents = download_etf_data(target_tickers)
    
    print("\n" + "=" * 80)
    all_data = parse_zip_data(zip_contents, target_tickers)
    
    # Build returns DataFrame
    print("\nBuilding returns DataFrame...")
    prices_df, returns_df = build_returns_dataframe(all_data)
    print(f"Returns DataFrame shape: {returns_df.shape}")
    
    # Find SPY drawdown periods
    print("\n" + "=" * 80)
    print("Finding US market drawdown periods (>15% decline)...")
    
    spy_prices = all_data['SPY']['Close']
    spy_drawdowns = find_drawdown_periods(spy_prices, threshold=-0.15)
    
    print(f"\nFound {len(spy_drawdowns)} major drawdown periods:")
    for dd in spy_drawdowns:
        print(f"  {dd['peak_date'].strftime('%Y-%m-%d')} to {dd['trough_date'].strftime('%Y-%m-%d')}: "
              f"{dd['drawdown_pct']:.1f}%")
    
    # Analyze performance during each drawdown
    print("\n" + "=" * 80)
    print("Analyzing international ETF performance during drawdowns...")
    all_results = analyze_drawdown_periods(all_data, spy_drawdowns)
    
    # =============================================================================
    # VISUALIZATIONS
    # =============================================================================
    
    print("\n" + "=" * 80)
    print("Creating visualizations...")
    print("=" * 80)
    
    # 1. Cross-sectional dispersion
    print("\n1. Cross-Sectional Dispersion Analysis")
    daily_disp, rolling_disp = plot_dispersion_analysis(returns_df, spy_prices, spy_drawdowns)
    
    # 2. Correlation concentration
    print("\n2. Correlation Concentration Analysis")
    eigen_ratio = plot_correlation_concentration(returns_df, spy_prices, spy_drawdowns)
    
    # 3. Combined dispersion & concentration analysis
    print("\n3. Combined Dispersion & Concentration Analysis")
    plot_dispersion_vs_concentration(returns_df, spy_drawdowns)
    
    # 4. Heatmap
    print("\n4. Drawdown Performance Heatmap")
    df_heatmap = create_summary_heatmap(all_results)
    
    # 5. Relative performance
    print("\n5. Relative Performance Chart")
    df_relative = create_relative_performance_chart(all_results)
    
    # 6. Individual drawdown charts
    print("\n6. Individual Drawdown Period Charts")
    for dd in spy_drawdowns:
        plot_drawdown_comparison(all_data, dd)
    
    # Print detailed analysis
    print_detailed_analysis(all_results, spy_drawdowns)
    
    # Save data
    results_df = pd.DataFrame(all_results)
    results_df.to_csv('plots/drawdown_analysis.csv', index=False)
    
    # Save dispersion and concentration data
    metrics_df = pd.DataFrame({
        'Dispersion_Daily': daily_disp,
        'Dispersion_Rolling21': rolling_disp,
    })
    metrics_df = metrics_df.join(eigen_ratio.rename('Correlation_Concentration'), how='outer')
    metrics_df.to_csv('plots/dispersion_concentration_data.csv')
    
    print("\n" + "=" * 80)
    print("Analysis complete!")
    print("\nGenerated files:")
    print("  - cross_sectional_dispersion.png")
    print("  - correlation_concentration.png")
    print("  - dispersion_concentration_analysis.png")
    print("  - drawdown_heatmap.png")
    print("  - relative_performance_drawdowns.png")
    print("  - Individual drawdown charts")
    print("  - drawdown_analysis.csv")
    print("  - dispersion_concentration_data.csv")
    print("=" * 80)
