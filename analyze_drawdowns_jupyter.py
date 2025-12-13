#!/usr/bin/env python3
"""
Analyze international ETFs during US market drawdowns.
Includes cross-sectional dispersion and correlation concentration.

FOR JUPYTER NOTEBOOK: Copy/paste this code or run:
    %run analyze_drawdowns_jupyter.py
    
Make sure to run: %matplotlib inline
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

# =============================================================================
# CONFIGURATION
# =============================================================================

plt.rcParams['figure.figsize'] = (14, 8)
plt.rcParams['font.size'] = 10
sns.set_style("whitegrid")

API_BASE_URL = "https://firstratedata.com/api"
USER_ID = "q25wo1alJkaM--WwN6tpzA"

ETFS_TO_ANALYZE = {
    'SPY': 'US S&P 500', 'QQQ': 'US Nasdaq 100',
    'EFA': 'Developed ex-US', 'EEM': 'Emerging Markets', 'VGK': 'Europe',
    'EWJ': 'Japan', 'FXI': 'China', 'EWZ': 'Brazil', 'EWG': 'Germany',
    'EWU': 'UK', 'EWC': 'Canada', 'EWA': 'Australia', 'EWY': 'South Korea',
    'EWT': 'Taiwan', 'INDA': 'India', 'EWH': 'Hong Kong', 'EWL': 'Switzerland',
    'EWW': 'Mexico', 'EWQ': 'France', 'EWP': 'Spain', 'EWI': 'Italy',
    'EIS': 'Israel', 'EZA': 'South Africa', 'THD': 'Thailand',
    'EWS': 'Singapore', 'EWM': 'Malaysia', 'TUR': 'Turkey',
    'EPOL': 'Poland', 'ECH': 'Chile',
}

# =============================================================================
# DATA FUNCTIONS
# =============================================================================

def download_etf_data(target_tickers, period='full', timeframe='1day'):
    """Download ETF data from the API."""
    url = f"{API_BASE_URL}/data_file"
    ticker_ranges = set(t[0].upper() for t in target_tickers if t)
    
    print(f"Downloading {len(ticker_ranges)} ticker ranges...")
    all_zip_contents = []
    
    for letter in sorted(ticker_ranges):
        params = {'type': 'etf', 'period': period, 'timeframe': timeframe,
                  'ticker_range': letter, 'userid': USER_ID}
        response = requests.get(url, params=params, allow_redirects=True)
        if len(response.content) > 100:
            all_zip_contents.append(response.content)
            print(f"  {letter}: {len(response.content)/(1024*1024):.1f} MB")
    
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
                    ticker = os.path.basename(filename).split('_')[0]
                    if ticker not in target_tickers:
                        continue
                    with zf.open(filename) as f:
                        df = pd.read_csv(f, header=None,
                                        names=['DateTime', 'Open', 'High', 'Low', 'Close', 'Volume'])
                        df['DateTime'] = pd.to_datetime(df['DateTime'])
                        df.set_index('DateTime', inplace=True)
                        all_data[ticker] = df
        except:
            continue
    print(f"Parsed {len(all_data)} ETFs")
    return all_data


def build_returns_dataframe(all_data):
    """Build DataFrame of daily returns."""
    prices = {ticker: df['Close'] for ticker, df in all_data.items()}
    prices_df = pd.DataFrame(prices)
    returns_df = prices_df.pct_change().dropna()
    return prices_df, returns_df


def find_drawdown_periods(prices, threshold=-0.15):
    """Find periods where price dropped more than threshold from peak."""
    drawdowns = []
    running_max = prices.expanding().max()
    drawdown = (prices - running_max) / running_max
    
    in_drawdown = False
    peak_date = trough_date = None
    max_dd = 0
    
    for date, dd in drawdown.items():
        if not in_drawdown and dd < threshold:
            in_drawdown = True
            peak_date = running_max[:date].idxmax()
            trough_date = date
            max_dd = dd
        elif in_drawdown:
            if dd < max_dd:
                trough_date = date
                max_dd = dd
            elif dd > -0.05:
                drawdowns.append({'peak_date': peak_date, 'trough_date': trough_date,
                                 'drawdown_pct': max_dd * 100})
                in_drawdown = False
                peak_date = trough_date = None
                max_dd = 0
    
    if in_drawdown and peak_date:
        drawdowns.append({'peak_date': peak_date, 'trough_date': trough_date,
                         'drawdown_pct': max_dd * 100})
    return drawdowns


def compute_cross_sectional_dispersion(returns_df, window=21):
    """Compute cross-sectional dispersion (std of returns across ETFs)."""
    daily = returns_df.std(axis=1)
    rolling = daily.rolling(window=window).mean()
    return daily, rolling


def compute_correlation_concentration(returns_df, window=63):
    """Compute correlation concentration (top eigenvalue share)."""
    ratios, dates = [], []
    for i in range(window, len(returns_df)):
        window_ret = returns_df.iloc[i-window:i].dropna(axis=1)
        if len(window_ret.columns) < 3:
            continue
        try:
            corr = window_ret.corr()
            eig = np.sort(np.linalg.eigvalsh(corr))[::-1]
            ratios.append(eig[0] / np.sum(eig))
            dates.append(returns_df.index[i])
        except:
            continue
    return pd.Series(ratios, index=dates)


def calculate_period_return(df, start, end):
    """Calculate return for a specific period."""
    try:
        prices = df.loc[(df.index >= start) & (df.index <= end), 'Close']
        if len(prices) < 2:
            return None
        return (prices.iloc[-1] / prices.iloc[0] - 1) * 100
    except:
        return None


# =============================================================================
# ANALYSIS FUNCTIONS WITH PLOTS AND STATS
# =============================================================================

def analyze_dispersion(returns_df, spy_prices, spy_drawdowns):
    """1. Cross-Sectional Dispersion Analysis"""
    daily_disp, rolling_disp = compute_cross_sectional_dispersion(returns_df)
    
    # ===== STATISTICS =====
    print("\n" + "="*80)
    print("📊 1. CROSS-SECTIONAL DISPERSION ANALYSIS")
    print("="*80)
    print("\nMeasures: Std dev of returns ACROSS all ETFs at each point in time")
    print("High = Markets moving independently | Low = Markets moving together\n")
    
    stats = pd.DataFrame({
        'Statistic': ['Mean', 'Median', 'Std Dev', 'Min', 'Max', '25th %ile', '75th %ile', '95th %ile'],
        'Value (%)': [daily_disp.mean()*100, daily_disp.median()*100, daily_disp.std()*100,
                      daily_disp.min()*100, daily_disp.max()*100, daily_disp.quantile(0.25)*100,
                      daily_disp.quantile(0.75)*100, daily_disp.quantile(0.95)*100]
    })
    stats['Value (%)'] = stats['Value (%)'].round(3)
    print("OVERALL STATISTICS:")
    print(stats.to_string(index=False))
    
    # By drawdown period
    print("\n\nDISPERSION BY DRAWDOWN PERIOD:")
    print("-"*70)
    period_stats = []
    normal_mean = daily_disp.mean()
    for dd in spy_drawdowns:
        mask = (daily_disp.index >= dd['peak_date']) & (daily_disp.index <= dd['trough_date'])
        if mask.sum() > 0:
            period_disp = daily_disp[mask]
            period_stats.append({
                'Period': f"{dd['peak_date'].strftime('%Y-%m')} to {dd['trough_date'].strftime('%Y-%m')}",
                'Mean (%)': round(period_disp.mean()*100, 3),
                'Max (%)': round(period_disp.max()*100, 3),
                'vs Normal': f"{period_disp.mean()/normal_mean:.2f}x"
            })
    print(pd.DataFrame(period_stats).to_string(index=False))
    
    # ===== PLOT =====
    fig, axes = plt.subplots(2, 1, figsize=(16, 10), sharex=True)
    
    axes[0].plot(spy_prices.index, spy_prices.values, 'b-', lw=1.5)
    axes[0].set_ylabel('SPY Price')
    axes[0].set_title('SPY Price with Drawdown Periods (Red Shading)')
    for dd in spy_drawdowns:
        axes[0].axvspan(dd['peak_date'], dd['trough_date'], alpha=0.3, color='red')
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(daily_disp.index, daily_disp.values*100, 'gray', alpha=0.3, lw=0.5, label='Daily')
    axes[1].plot(rolling_disp.index, rolling_disp.values*100, 'b-', lw=1.5, label='21-day Rolling')
    axes[1].set_ylabel('Dispersion (%)')
    axes[1].set_xlabel('Date')
    axes[1].set_title('Cross-Sectional Return Dispersion')
    axes[1].legend()
    for dd in spy_drawdowns:
        axes[1].axvspan(dd['peak_date'], dd['trough_date'], alpha=0.3, color='red')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('plots/1_dispersion.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    return daily_disp, rolling_disp


def analyze_correlation_concentration(returns_df, spy_prices, spy_drawdowns):
    """2. Correlation Concentration Analysis"""
    eigen_ratio = compute_correlation_concentration(returns_df)
    
    # ===== STATISTICS =====
    print("\n" + "="*80)
    print("📊 2. CORRELATION CONCENTRATION ANALYSIS (Top Eigenvalue Share)")
    print("="*80)
    print("\nMeasures: % of variance explained by the dominant factor")
    print("High = One factor drives all markets | Low = Diverse independent factors\n")
    
    stats = pd.DataFrame({
        'Statistic': ['Mean', 'Median', 'Std Dev', 'Min', 'Max', '25th %ile', '75th %ile', '95th %ile'],
        'Value (%)': [eigen_ratio.mean()*100, eigen_ratio.median()*100, eigen_ratio.std()*100,
                      eigen_ratio.min()*100, eigen_ratio.max()*100, eigen_ratio.quantile(0.25)*100,
                      eigen_ratio.quantile(0.75)*100, eigen_ratio.quantile(0.95)*100]
    })
    stats['Value (%)'] = stats['Value (%)'].round(1)
    print("OVERALL STATISTICS:")
    print(stats.to_string(index=False))
    
    # By drawdown period
    print("\n\nCONCENTRATION BY DRAWDOWN PERIOD:")
    print("-"*70)
    period_stats = []
    normal_mean = eigen_ratio.mean()
    for dd in spy_drawdowns:
        mask = (eigen_ratio.index >= dd['peak_date']) & (eigen_ratio.index <= dd['trough_date'])
        if mask.sum() > 0:
            period_conc = eigen_ratio[mask]
            period_stats.append({
                'Period': f"{dd['peak_date'].strftime('%Y-%m')} to {dd['trough_date'].strftime('%Y-%m')}",
                'Mean (%)': round(period_conc.mean()*100, 1),
                'Max (%)': round(period_conc.max()*100, 1),
                'vs Normal': f"{period_conc.mean()/normal_mean:.2f}x"
            })
    print(pd.DataFrame(period_stats).to_string(index=False))
    
    # ===== PLOT =====
    fig, axes = plt.subplots(2, 1, figsize=(16, 10), sharex=True)
    
    axes[0].plot(spy_prices.index, spy_prices.values, 'b-', lw=1.5)
    axes[0].set_ylabel('SPY Price')
    axes[0].set_title('SPY Price with Drawdown Periods')
    for dd in spy_drawdowns:
        axes[0].axvspan(dd['peak_date'], dd['trough_date'], alpha=0.3, color='red')
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(eigen_ratio.index, eigen_ratio.values*100, 'purple', lw=1.5)
    axes[1].axhline(y=eigen_ratio.mean()*100, color='gray', ls='--', label=f'Mean: {eigen_ratio.mean()*100:.1f}%')
    axes[1].set_ylabel('Top Eigenvalue Share (%)')
    axes[1].set_xlabel('Date')
    axes[1].set_title('Correlation Concentration (Higher = More Correlated)')
    axes[1].legend()
    for dd in spy_drawdowns:
        axes[1].axvspan(dd['peak_date'], dd['trough_date'], alpha=0.3, color='red')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('plots/2_correlation_concentration.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    return eigen_ratio


def analyze_combined_dispersion_concentration(returns_df, spy_drawdowns):
    """3. Combined Dispersion & Concentration Analysis"""
    daily_disp, rolling_disp = compute_cross_sectional_dispersion(returns_df)
    eigen_ratio = compute_correlation_concentration(returns_df)
    
    # Align series
    common = rolling_disp.dropna().index.intersection(eigen_ratio.index)
    disp = rolling_disp.loc[common]
    conc = eigen_ratio.loc[common]
    
    # Classify drawdown vs normal
    is_dd = pd.Series(False, index=disp.index)
    for dd in spy_drawdowns:
        is_dd[(disp.index >= dd['peak_date']) & (disp.index <= dd['trough_date'])] = True
    
    disp_dd = disp[is_dd].values * 100
    disp_normal = disp[~is_dd].values * 100
    conc_dd = conc[is_dd].values * 100
    conc_normal = conc[~is_dd].values * 100
    corr = np.corrcoef(disp.values, conc.values)[0, 1]
    
    # ===== STATISTICS =====
    print("\n" + "="*80)
    print("📊 3. COMBINED DISPERSION & CONCENTRATION ANALYSIS")
    print("="*80)
    
    print("\nCROSS-SECTIONAL DISPERSION:")
    print("-"*50)
    disp_stats = pd.DataFrame({
        'Metric': ['Normal Mean', 'Normal Std', 'Drawdown Mean', 'Drawdown Std', 'Ratio (DD/Normal)'],
        'Value': [f"{disp_normal.mean():.3f}%", f"{disp_normal.std():.3f}%",
                  f"{disp_dd.mean():.3f}%", f"{disp_dd.std():.3f}%",
                  f"{disp_dd.mean()/disp_normal.mean():.2f}x"]
    })
    print(disp_stats.to_string(index=False))
    
    print("\n\nCORRELATION CONCENTRATION:")
    print("-"*50)
    conc_stats = pd.DataFrame({
        'Metric': ['Normal Mean', 'Normal Std', 'Drawdown Mean', 'Drawdown Std', 'Ratio (DD/Normal)'],
        'Value': [f"{conc_normal.mean():.1f}%", f"{conc_normal.std():.1f}%",
                  f"{conc_dd.mean():.1f}%", f"{conc_dd.std():.1f}%",
                  f"{conc_dd.mean()/conc_normal.mean():.2f}x"]
    })
    print(conc_stats.to_string(index=False))
    
    print(f"\n\nCORRELATION BETWEEN DISPERSION & CONCENTRATION: {corr:.3f}")
    print(f"Interpretation: {'Weak' if abs(corr)<0.3 else 'Moderate' if abs(corr)<0.6 else 'Strong'} "
          f"{'positive' if corr>0 else 'negative'} relationship")
    
    print("\n" + "-"*50)
    print("KEY INSIGHT:")
    print("-"*50)
    if disp_dd.mean() > disp_normal.mean() and conc_dd.mean() > conc_normal.mean():
        print("During drawdowns:")
        print("  • Concentration INCREASES → Markets become more correlated")
        print("  • Dispersion INCREASES → But some countries fall harder than others")
        print("  • Implication: Diversification helps, but less than in normal times")
    
    # ===== PLOT =====
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Time series
    ax1 = axes[0, 0]
    ax1.plot(disp.index, disp.values*100, 'b-', lw=1.5, label='Dispersion')
    ax1.set_ylabel('Dispersion (%)', color='blue')
    ax1b = ax1.twinx()
    ax1b.plot(conc.index, conc.values*100, 'purple', lw=1.5, label='Concentration')
    ax1b.set_ylabel('Concentration (%)', color='purple')
    ax1.set_title('Dispersion vs Concentration Over Time')
    for dd in spy_drawdowns:
        ax1.axvspan(dd['peak_date'], dd['trough_date'], alpha=0.2, color='red')
    ax1.legend(loc='upper left')
    ax1b.legend(loc='upper right')
    
    # Scatter
    ax2 = axes[0, 1]
    ax2.scatter(disp.values*100, conc.values*100, alpha=0.3, s=10)
    ax2.set_xlabel('Dispersion (%)')
    ax2.set_ylabel('Concentration (%)')
    ax2.set_title(f'Scatter Plot (Correlation: {corr:.3f})')
    
    # Dispersion histogram
    ax3 = axes[1, 0]
    ax3.hist(disp_normal, bins=50, alpha=0.7, label=f'Normal ({disp_normal.mean():.2f}%)', density=True)
    ax3.hist(disp_dd, bins=30, alpha=0.7, label=f'Drawdown ({disp_dd.mean():.2f}%)', density=True)
    ax3.set_xlabel('Dispersion (%)')
    ax3.set_title('Dispersion: Normal vs Drawdown')
    ax3.legend()
    
    # Concentration histogram
    ax4 = axes[1, 1]
    ax4.hist(conc_normal, bins=50, alpha=0.7, label=f'Normal ({conc_normal.mean():.1f}%)', density=True)
    ax4.hist(conc_dd, bins=30, alpha=0.7, label=f'Drawdown ({conc_dd.mean():.1f}%)', density=True)
    ax4.set_xlabel('Concentration (%)')
    ax4.set_title('Concentration: Normal vs Drawdown')
    ax4.legend()
    
    plt.tight_layout()
    plt.savefig('plots/3_combined_analysis.png', dpi=150, bbox_inches='tight')
    plt.show()


def analyze_drawdown_heatmap(all_data, spy_drawdowns):
    """4. Drawdown Performance Heatmap"""
    # Calculate returns for each ETF in each drawdown
    results = []
    for dd in spy_drawdowns:
        row = {'Period': f"{dd['peak_date'].strftime('%Y-%m')} to {dd['trough_date'].strftime('%Y-%m')}"}
        for ticker, name in ETFS_TO_ANALYZE.items():
            if ticker in all_data:
                ret = calculate_period_return(all_data[ticker], dd['peak_date'], dd['trough_date'])
                row[f'{name} ({ticker})'] = ret
        results.append(row)
    
    # Build DataFrame
    df = pd.DataFrame(results).set_index('Period').T
    df['Average'] = df.mean(axis=1)
    df_sorted = df.sort_values('Average', ascending=False)
    df_display = df_sorted.drop('Average', axis=1)
    
    # ===== STATISTICS =====
    print("\n" + "="*80)
    print("📊 4. DRAWDOWN PERFORMANCE HEATMAP")
    print("="*80)
    
    print("\nAVERAGE RETURN ACROSS ALL DRAWDOWNS (Sorted Best to Worst):")
    print("-"*60)
    avg_df = df_sorted[['Average']].copy()
    avg_df.columns = ['Avg Return (%)']
    avg_df['Avg Return (%)'] = avg_df['Avg Return (%)'].round(1)
    print(avg_df.to_string())
    
    # Consistency analysis
    spy_returns = df_display.loc['US S&P 500 (SPY)']
    print("\n\nCONSISTENCY: How Often Each ETF Beat SPY:")
    print("-"*60)
    consistency = []
    for etf in df_display.index:
        if etf != 'US S&P 500 (SPY)':
            beat_count = (df_display.loc[etf] > spy_returns).sum()
            consistency.append({'ETF': etf, 'Times Beat SPY': beat_count, 
                               'Out of': len(spy_returns), 'Rate': f"{beat_count/len(spy_returns)*100:.0f}%"})
    cons_df = pd.DataFrame(consistency).sort_values('Times Beat SPY', ascending=False)
    print(cons_df.to_string(index=False))
    
    # Best/worst in each period
    print("\n\nBEST & WORST PERFORMER IN EACH DRAWDOWN:")
    print("-"*60)
    for col in df_display.columns:
        best = df_display[col].idxmax()
        worst = df_display[col].idxmin()
        print(f"{col}:")
        print(f"  Best:  {best} ({df_display.loc[best, col]:+.1f}%)")
        print(f"  Worst: {worst} ({df_display.loc[worst, col]:+.1f}%)")
    
    # ===== PLOT =====
    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(df_display, annot=True, fmt='.1f', cmap='RdYlGn', center=0,
                ax=ax, cbar_kws={'label': 'Return %'}, annot_kws={'size': 9})
    ax.set_title('ETF Performance During US Drawdowns (>15%)\nReturn % Peak-to-Trough', fontsize=14)
    ax.set_xlabel('Drawdown Period')
    ax.set_ylabel('ETF')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig('plots/4_heatmap.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    return df_sorted


def analyze_relative_performance(all_data, spy_drawdowns):
    """5. Relative Performance Chart"""
    # Calculate relative performance vs SPY
    rel_data = {}
    for dd in spy_drawdowns:
        period = f"{dd['peak_date'].strftime('%Y-%m')} to {dd['trough_date'].strftime('%Y-%m')}"
        spy_ret = calculate_period_return(all_data['SPY'], dd['peak_date'], dd['trough_date'])
        
        for ticker, name in ETFS_TO_ANALYZE.items():
            if ticker in all_data and ticker != 'SPY':
                ret = calculate_period_return(all_data[ticker], dd['peak_date'], dd['trough_date'])
                if ret is not None and spy_ret is not None:
                    key = f'{name} ({ticker})'
                    if key not in rel_data:
                        rel_data[key] = {}
                    rel_data[key][period] = ret - spy_ret
    
    df = pd.DataFrame(rel_data).T
    df['Avg Relative'] = df.mean(axis=1)
    df = df.sort_values('Avg Relative', ascending=False)
    
    # ===== STATISTICS =====
    print("\n" + "="*80)
    print("📊 5. RELATIVE PERFORMANCE vs SPY")
    print("="*80)
    print("\nPositive = Outperformed SPY (fell less) | Negative = Underperformed SPY (fell more)\n")
    
    print("AVERAGE RELATIVE PERFORMANCE (Sorted):")
    print("-"*70)
    rel_df = df[['Avg Relative']].copy()
    rel_df.columns = ['Avg vs SPY (%)']
    rel_df['Interpretation'] = rel_df['Avg vs SPY (%)'].apply(
        lambda x: 'STRONG DIVERSIFIER' if x > 5 else 'Mild Diversifier' if x > 0 
                  else 'No Benefit' if x > -5 else 'AMPLIFIER')
    rel_df['Avg vs SPY (%)'] = rel_df['Avg vs SPY (%)'].round(1)
    print(rel_df.to_string())
    
    # Summary stats
    print("\n\nSUMMARY:")
    print("-"*50)
    diversifiers = df[df['Avg Relative'] > 0]
    amplifiers = df[df['Avg Relative'] < 0]
    print(f"# ETFs that outperformed SPY on average: {len(diversifiers)}")
    print(f"# ETFs that underperformed SPY on average: {len(amplifiers)}")
    print(f"\nBest Diversifier: {df['Avg Relative'].idxmax()} ({df['Avg Relative'].max():+.1f}%)")
    print(f"Worst Performer:  {df['Avg Relative'].idxmin()} ({df['Avg Relative'].min():+.1f}%)")
    
    # Period-by-period breakdown
    print("\n\nRELATIVE PERFORMANCE BY PERIOD:")
    print("-"*70)
    for col in df.columns[:-1]:  # Exclude 'Avg Relative'
        print(f"\n{col}:")
        period_df = df[[col]].sort_values(col, ascending=False)
        print(f"  Best:  {period_df.index[0]} ({period_df.iloc[0, 0]:+.1f}%)")
        print(f"  Worst: {period_df.index[-1]} ({period_df.iloc[-1, 0]:+.1f}%)")
        print(f"  # Beat SPY: {(period_df[col] > 0).sum()}/{len(period_df)}")
    
    # ===== PLOT =====
    fig, ax = plt.subplots(figsize=(12, 10))
    colors = ['green' if x > 0 else 'red' for x in df['Avg Relative']]
    bars = ax.barh(df.index, df['Avg Relative'], color=colors, alpha=0.7)
    ax.axvline(x=0, color='black', lw=1)
    ax.set_xlabel('Avg Relative Performance vs SPY (%)')
    ax.set_title('Average Relative Performance During Drawdowns\n(Green = Outperformed SPY, Red = Underperformed)')
    
    for bar, val in zip(bars, df['Avg Relative']):
        ax.text(val + (0.5 if val >= 0 else -0.5), bar.get_y() + bar.get_height()/2,
                f'{val:.1f}%', va='center', ha='left' if val >= 0 else 'right', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('plots/5_relative_performance.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    return df


def analyze_individual_drawdowns(all_data, spy_drawdowns):
    """6. Individual Drawdown Period Analysis"""
    
    print("\n" + "="*80)
    print("📊 6. INDIVIDUAL DRAWDOWN PERIOD ANALYSIS")
    print("="*80)
    
    for i, dd in enumerate(spy_drawdowns, 1):
        peak = dd['peak_date']
        trough = dd['trough_date']
        duration = (trough - peak).days
        period_name = f"{peak.strftime('%b %Y')} to {trough.strftime('%b %Y')}"
        
        # Calculate returns
        returns = {}
        for ticker, name in ETFS_TO_ANALYZE.items():
            if ticker in all_data:
                ret = calculate_period_return(all_data[ticker], peak, trough)
                if ret is not None:
                    returns[f'{name} ({ticker})'] = ret
        
        spy_ret = returns.get('US S&P 500 (SPY)', 0)
        sorted_ret = sorted(returns.items(), key=lambda x: x[1], reverse=True)
        
        # ===== STATISTICS =====
        print(f"\n{'='*80}")
        print(f"DRAWDOWN {i}: {period_name}")
        print(f"{'='*80}")
        print(f"Peak Date:   {peak.strftime('%Y-%m-%d')}")
        print(f"Trough Date: {trough.strftime('%Y-%m-%d')}")
        print(f"Duration:    {duration} days")
        print(f"SPY Decline: {spy_ret:.1f}%")
        
        print(f"\n{'─'*70}")
        print("ALL RETURNS (Sorted Best to Worst):")
        print(f"{'─'*70}")
        print(f"{'ETF':<35} {'Return':>10} {'vs SPY':>10}")
        print(f"{'─'*70}")
        
        for name, ret in sorted_ret:
            vs_spy = ret - spy_ret
            marker = "▲" if vs_spy > 0 else "▼"
            print(f"{name:<35} {ret:>+9.1f}% {vs_spy:>+9.1f}% {marker}")
        
        ret_values = list(returns.values())
        beat_spy = sum(1 for r in ret_values if r > spy_ret)
        
        print(f"\n{'─'*70}")
        print("SUMMARY STATISTICS:")
        print(f"{'─'*70}")
        print(f"  Average return:     {np.mean(ret_values):.1f}%")
        print(f"  Median return:      {np.median(ret_values):.1f}%")
        print(f"  Std dev:            {np.std(ret_values):.1f}%")
        print(f"  Best performer:     {sorted_ret[0][0]} ({sorted_ret[0][1]:+.1f}%)")
        print(f"  Worst performer:    {sorted_ret[-1][0]} ({sorted_ret[-1][1]:+.1f}%)")
        print(f"  # Beat SPY:         {beat_spy}/{len(ret_values)}")
        print(f"  Spread (Best-Worst): {sorted_ret[0][1] - sorted_ret[-1][1]:.1f}%")
        
        # ===== PLOT =====
        fig, ax = plt.subplots(figsize=(16, 10))
        
        start_view = peak - timedelta(days=30)
        end_view = trough + timedelta(days=60)
        
        for ticker, name in ETFS_TO_ANALYZE.items():
            if ticker in all_data:
                df = all_data[ticker]
                mask = (df.index >= start_view) & (df.index <= end_view)
                prices = df.loc[mask, 'Close']
                
                if len(prices) > 10:
                    peak_prices = df.loc[df.index <= peak, 'Close']
                    if len(peak_prices) > 0:
                        peak_price = peak_prices.iloc[-1]
                        normalized = (prices / peak_price) * 100
                        
                        lw = 3 if ticker in ['SPY', 'QQQ'] else 1.5
                        alpha = 0.9 if ticker in ['SPY', 'QQQ'] else 0.7
                        ax.plot(normalized.index, normalized.values, 
                               label=f'{name} ({ticker})', lw=lw, alpha=alpha)
        
        ax.axvline(x=peak, color='green', ls='--', alpha=0.7, label='Peak')
        ax.axvline(x=trough, color='red', ls='--', alpha=0.7, label='Trough')
        ax.axhline(y=100, color='gray', ls='--', alpha=0.5)
        ax.set_title(f'Drawdown {i}: {period_name} (SPY: {spy_ret:.1f}%)', fontsize=14)
        ax.set_xlabel('Date')
        ax.set_ylabel('Normalized Price (Peak = 100)')
        ax.legend(loc='lower left', fontsize=8, ncol=3)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'plots/6_drawdown_{i}_{peak.strftime("%Y%m")}.png', dpi=150, bbox_inches='tight')
        plt.show()


def print_overall_summary(all_data, spy_drawdowns):
    """Print overall summary statistics"""
    print("\n" + "="*80)
    print("📊 OVERALL SUMMARY & KEY TAKEAWAYS")
    print("="*80)
    
    # Calculate average performance across all drawdowns
    all_returns = {}
    for ticker, name in ETFS_TO_ANALYZE.items():
        if ticker in all_data:
            rets = []
            for dd in spy_drawdowns:
                ret = calculate_period_return(all_data[ticker], dd['peak_date'], dd['trough_date'])
                if ret is not None:
                    rets.append(ret)
            if rets:
                all_returns[f'{name} ({ticker})'] = {
                    'avg': np.mean(rets),
                    'min': np.min(rets),
                    'max': np.max(rets),
                    'std': np.std(rets)
                }
    
    spy_avg = all_returns.get('US S&P 500 (SPY)', {}).get('avg', -30)
    
    print("\nTOP 5 DIVERSIFIERS (Best avg relative to SPY):")
    print("-"*60)
    sorted_by_rel = sorted(all_returns.items(), key=lambda x: x[1]['avg'] - spy_avg, reverse=True)
    for name, stats in sorted_by_rel[:5]:
        rel = stats['avg'] - spy_avg
        print(f"  {name}: {stats['avg']:+.1f}% (vs SPY: {rel:+.1f}%)")
    
    print("\nBOTTOM 5 PERFORMERS (Worst avg relative to SPY):")
    print("-"*60)
    for name, stats in sorted_by_rel[-5:]:
        rel = stats['avg'] - spy_avg
        print(f"  {name}: {stats['avg']:+.1f}% (vs SPY: {rel:+.1f}%)")
    
    print("\nMOST VOLATILE DURING DRAWDOWNS (Highest Std Dev):")
    print("-"*60)
    sorted_by_std = sorted(all_returns.items(), key=lambda x: x[1]['std'], reverse=True)
    for name, stats in sorted_by_std[:5]:
        print(f"  {name}: Std={stats['std']:.1f}%, Range=[{stats['min']:+.1f}%, {stats['max']:+.1f}%]")
    
    print("\nMOST CONSISTENT (Lowest Std Dev):")
    print("-"*60)
    for name, stats in sorted_by_std[-5:]:
        print(f"  {name}: Std={stats['std']:.1f}%, Range=[{stats['min']:+.1f}%, {stats['max']:+.1f}%]")


# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    os.makedirs('plots', exist_ok=True)
    
    print("="*80)
    print("INTERNATIONAL ETF DRAWDOWN ANALYSIS")
    print("="*80)
    
    # Download and parse data
    target_tickers = set(ETFS_TO_ANALYZE.keys())
    zip_contents = download_etf_data(target_tickers)
    all_data = parse_zip_data(zip_contents, target_tickers)
    
    prices_df, returns_df = build_returns_dataframe(all_data)
    print(f"\nData: {returns_df.shape[0]} days, {returns_df.shape[1]} ETFs")
    print(f"Range: {returns_df.index.min().strftime('%Y-%m-%d')} to {returns_df.index.max().strftime('%Y-%m-%d')}")
    
    # Find drawdowns
    spy_prices = all_data['SPY']['Close']
    spy_drawdowns = find_drawdown_periods(spy_prices, threshold=-0.15)
    
    print(f"\nFound {len(spy_drawdowns)} major drawdowns (>15%):")
    for i, dd in enumerate(spy_drawdowns, 1):
        print(f"  {i}. {dd['peak_date'].strftime('%Y-%m-%d')} to {dd['trough_date'].strftime('%Y-%m-%d')}: {dd['drawdown_pct']:.1f}%")
    
    # Run all analyses
    daily_disp, rolling_disp = analyze_dispersion(returns_df, spy_prices, spy_drawdowns)
    eigen_ratio = analyze_correlation_concentration(returns_df, spy_prices, spy_drawdowns)
    analyze_combined_dispersion_concentration(returns_df, spy_drawdowns)
    heatmap_df = analyze_drawdown_heatmap(all_data, spy_drawdowns)
    relative_df = analyze_relative_performance(all_data, spy_drawdowns)
    analyze_individual_drawdowns(all_data, spy_drawdowns)
    print_overall_summary(all_data, spy_drawdowns)
    
    # Save data
    heatmap_df.to_csv('plots/drawdown_returns.csv')
    relative_df.to_csv('plots/relative_performance.csv')
    
    metrics = pd.DataFrame({'Dispersion': daily_disp, 'Dispersion_Rolling': rolling_disp})
    metrics = metrics.join(eigen_ratio.rename('Concentration'), how='outer')
    metrics.to_csv('plots/dispersion_concentration.csv')
    
    print("\n" + "="*80)
    print("COMPLETE! Files saved to plots/")
    print("="*80)
