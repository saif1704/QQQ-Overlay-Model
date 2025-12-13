#!/usr/bin/env python3
"""
Analyze how international ETFs performed during US market drawdowns.
Identifies periods where US indices fell >15% and compares international performance.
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


def find_drawdown_periods(prices, threshold=-0.15):
    """
    Find periods where the price dropped more than threshold from peak.
    Returns list of (peak_date, trough_date, drawdown_pct) tuples.
    """
    drawdowns = []
    
    # Calculate running maximum
    running_max = prices.expanding().max()
    drawdown = (prices - running_max) / running_max
    
    # Find drawdown periods
    in_drawdown = False
    peak_date = None
    trough_date = None
    max_dd = 0
    
    for date, dd in drawdown.items():
        if not in_drawdown and dd < threshold:
            # Start of drawdown period
            in_drawdown = True
            # Find the peak date (where running max was set)
            peak_idx = running_max[:date].idxmax()
            peak_date = peak_idx
            trough_date = date
            max_dd = dd
        elif in_drawdown:
            if dd < max_dd:
                # New trough
                trough_date = date
                max_dd = dd
            elif dd > -0.05:  # Recovery (within 5% of peak)
                # End of drawdown period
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
    
    # Handle ongoing drawdown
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
        # Get prices within the date range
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


def plot_drawdown_comparison(all_data, drawdown_info, output_dir='plots'):
    """Plot comparison of ETF performance during a specific drawdown."""
    os.makedirs(output_dir, exist_ok=True)
    
    peak = drawdown_info['peak_date']
    trough = drawdown_info['trough_date']
    
    # Extend view a bit before and after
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
                # Get price at peak for normalization
                peak_mask = df.index <= peak
                if peak_mask.any():
                    peak_prices = df.loc[peak_mask, 'Close']
                    if len(peak_prices) > 0:
                        peak_price = peak_prices.iloc[-1]
                        normalized = (prices / peak_price) * 100
                        
                        # Calculate return at trough
                        trough_mask = df.index <= trough
                        if trough_mask.any():
                            trough_prices = df.loc[trough_mask, 'Close']
                            if len(trough_prices) > 0:
                                trough_price = trough_prices.iloc[-1]
                                ret = (trough_price / peak_price - 1) * 100
                                returns_at_trough[f'{name} ({ticker})'] = ret
                        
                        # Highlight US vs international
                        if ticker in ['SPY', 'QQQ']:
                            ax.plot(normalized.index, normalized.values, label=f'{name} ({ticker})', 
                                   linewidth=3, alpha=0.9)
                        else:
                            ax.plot(normalized.index, normalized.values, label=f'{name} ({ticker})', 
                                   linewidth=1.5, alpha=0.7)
    
    # Add vertical lines for peak and trough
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
    filepath = os.path.join(output_dir, f'{safe_name}.png')
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    print(f"Saved: {filepath}")
    plt.close()
    
    return returns_at_trough


def create_summary_heatmap(all_results, output_dir='plots'):
    """Create a heatmap showing performance across all drawdown periods."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Build DataFrame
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
    
    # Sort by average performance
    df['Average'] = df.mean(axis=1)
    df = df.sort_values('Average', ascending=False)
    df = df.drop('Average', axis=1)
    
    # Create heatmap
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
    
    filepath = os.path.join(output_dir, 'drawdown_heatmap.png')
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    print(f"\nSaved: {filepath}")
    plt.close()
    
    return df


def create_relative_performance_chart(all_results, output_dir='plots'):
    """Create chart showing performance relative to SPY during drawdowns."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Calculate relative performance (ETF return - SPY return)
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
                relative_data[key][period] = value - spy_return  # Relative to SPY
    
    df = pd.DataFrame(relative_data).T
    
    # Calculate average relative performance
    df['Avg Relative'] = df.mean(axis=1)
    df = df.sort_values('Avg Relative', ascending=False)
    
    # Plot bar chart of average relative performance
    fig, ax = plt.subplots(figsize=(12, 10))
    
    colors = ['green' if x > 0 else 'red' for x in df['Avg Relative']]
    bars = ax.barh(df.index, df['Avg Relative'], color=colors, alpha=0.7)
    
    ax.axvline(x=0, color='black', linewidth=1)
    ax.set_xlabel('Average Relative Performance vs SPY (%)', fontsize=11)
    ax.set_ylabel('ETF', fontsize=11)
    ax.set_title('Average Relative Performance During US Drawdowns (>15%)\n(Positive = Outperformed SPY, Negative = Underperformed)', 
                fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')
    
    # Add value labels
    for bar, val in zip(bars, df['Avg Relative']):
        ax.text(val + 0.5 if val >= 0 else val - 0.5, bar.get_y() + bar.get_height()/2,
                f'{val:.1f}%', va='center', ha='left' if val >= 0 else 'right', fontsize=9)
    
    plt.tight_layout()
    
    filepath = os.path.join(output_dir, 'relative_performance_drawdowns.png')
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    print(f"Saved: {filepath}")
    plt.close()
    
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
        
        # Sort by return
        returns = {k: v for k, v in result.items() 
                   if k not in ['Period', 'Peak Date', 'Trough Date', 'Duration (days)'] and v is not None}
        sorted_returns = sorted(returns.items(), key=lambda x: x[1], reverse=True)
        
        print("\nBest Performers (least decline):")
        for name, ret in sorted_returns[:5]:
            print(f"  {name}: {ret:+.1f}%")
        
        print("\nWorst Performers (most decline):")
        for name, ret in sorted_returns[-5:]:
            print(f"  {name}: {ret:+.1f}%")


def main():
    """Main function."""
    print("=" * 80)
    print("US Market Drawdown Analysis")
    print("Analyzing International ETF Performance During US Bear Markets")
    print("=" * 80)
    
    # Download data
    target_tickers = set(ETFS_TO_ANALYZE.keys())
    zip_contents = download_etf_data(target_tickers)
    
    print("\n" + "=" * 80)
    all_data = parse_zip_data(zip_contents, target_tickers)
    
    # Find SPY drawdown periods
    print("\n" + "=" * 80)
    print("Finding US market drawdown periods (>15% decline)...")
    
    if 'SPY' not in all_data:
        print("ERROR: SPY data not found!")
        return
    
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
    
    # Create visualizations
    print("\n" + "=" * 80)
    print("Creating visualizations...")
    
    # Plot each drawdown period
    for dd in spy_drawdowns:
        plot_drawdown_comparison(all_data, dd)
    
    # Create summary heatmap
    df_heatmap = create_summary_heatmap(all_results)
    
    # Create relative performance chart
    df_relative = create_relative_performance_chart(all_results)
    
    # Print detailed analysis
    print_detailed_analysis(all_results, spy_drawdowns)
    
    # Save results to CSV
    results_df = pd.DataFrame(all_results)
    results_df.to_csv('plots/drawdown_analysis.csv', index=False)
    print("\nSaved: plots/drawdown_analysis.csv")
    
    print("\n" + "=" * 80)
    print("Analysis complete! Check the 'plots' directory for:")
    print("  - Individual drawdown period charts")
    print("  - drawdown_heatmap.png (performance across all periods)")
    print("  - relative_performance_drawdowns.png (vs SPY comparison)")
    print("  - drawdown_analysis.csv (raw data)")
    print("=" * 80)


if __name__ == "__main__":
    main()
