#!/usr/bin/env python3
"""
Script to fetch international ETF data from FirstRate Data API and plot equity curves
for different countries using country-specific ETFs as benchmarks.
"""

import requests
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import zipfile
import io
import os
from datetime import datetime

# API Configuration
API_BASE_URL = "https://firstratedata.com/api"
USER_ID = "q25wo1alJkaM--WwN6tpzA"

# International ETFs organized by country/region
INTERNATIONAL_ETFS = {
    # Major Regional Benchmarks
    'Global': {
        'VT': 'Vanguard Total World Stock',
        'ACWI': 'iShares MSCI All Country World',
    },
    'Developed Markets (ex-US)': {
        'EFA': 'iShares MSCI EAFE',
        'VEA': 'Vanguard Developed Markets',
        'SPDW': 'SPDR Portfolio World ex-US',
    },
    'Emerging Markets': {
        'EEM': 'iShares MSCI Emerging Markets',
        'VWO': 'Vanguard Emerging Markets',
        'IEMG': 'iShares Core MSCI EM',
        'SPEM': 'SPDR Portfolio Emerging Markets',
    },
    'Europe': {
        'VGK': 'Vanguard European',
        'DFE': 'WisdomTree Europe SmallCap Dividend',
    },
    'International ex-US': {
        'VXUS': 'Vanguard Total International Stock',
        'VEU': 'Vanguard FTSE All-World ex-US',
        'ACWX': 'iShares MSCI ACWI ex-US',
    },
    
    # European Countries
    'Germany': {
        'EWG': 'iShares MSCI Germany',
    },
    'France': {
        'EWQ': 'iShares MSCI France',
    },
    'United Kingdom': {
        'EWU': 'iShares MSCI United Kingdom',
    },
    'Switzerland': {
        'EWL': 'iShares MSCI Switzerland',
    },
    'Spain': {
        'EWP': 'iShares MSCI Spain',
    },
    'Italy': {
        'EWI': 'iShares MSCI Italy',
    },
    'Netherlands': {
        'EWN': 'iShares MSCI Netherlands',
    },
    'Sweden': {
        'EWD': 'iShares MSCI Sweden',
    },
    'Belgium': {
        'EWK': 'iShares MSCI Belgium',
    },
    'Austria': {
        'EWO': 'iShares MSCI Austria',
    },
    'Denmark': {
        'EDEN': 'iShares MSCI Denmark',
    },
    'Finland': {
        'EFNL': 'iShares MSCI Finland',
    },
    'Norway': {
        'ENOR': 'iShares MSCI Norway',
        'NORW': 'Global X MSCI Norway',
    },
    'Ireland': {
        'EIRL': 'iShares MSCI Ireland',
    },
    'Poland': {
        'EPOL': 'iShares MSCI Poland',
    },
    'Greece': {
        'GREK': 'Global X MSCI Greece',
    },
    'Turkey': {
        'TUR': 'iShares MSCI Turkey',
    },
    
    # Asia Pacific
    'Japan': {
        'EWJ': 'iShares MSCI Japan',
        'BBJP': 'JP Morgan BetaBuilders Japan',
        'FLJP': 'Franklin FTSE Japan',
    },
    'China': {
        'FXI': 'iShares China Large-Cap',
        'MCHI': 'iShares MSCI China',
        'GXC': 'SPDR S&P China',
        'ASHR': 'Xtrackers CSI 300 China A-Shares',
        'CNYA': 'iShares MSCI China A',
        'FLCH': 'Franklin FTSE China',
    },
    'Hong Kong': {
        'EWH': 'iShares MSCI Hong Kong',
    },
    'South Korea': {
        'EWY': 'iShares MSCI South Korea',
    },
    'Taiwan': {
        'EWT': 'iShares MSCI Taiwan',
    },
    'India': {
        'INDA': 'iShares MSCI India',
        'PIN': 'Invesco India',
    },
    'Singapore': {
        'EWS': 'iShares MSCI Singapore',
    },
    'Malaysia': {
        'EWM': 'iShares MSCI Malaysia',
    },
    'Thailand': {
        'THD': 'iShares MSCI Thailand',
    },
    'Indonesia': {
        'EIDO': 'iShares MSCI Indonesia',
        'IDX': 'VanEck Indonesia',
    },
    'Philippines': {
        'EPHE': 'iShares MSCI Philippines',
    },
    'Vietnam': {
        'VNM': 'VanEck Vietnam',
    },
    'Australia': {
        'EWA': 'iShares MSCI Australia',
    },
    'Asia ex-Japan': {
        'AAXJ': 'iShares MSCI All Country Asia ex-Japan',
        'FLAX': 'Franklin FTSE Asia ex-Japan',
    },
    
    # Americas
    'Canada': {
        'EWC': 'iShares MSCI Canada',
        'BBCA': 'JP Morgan BetaBuilders Canada',
    },
    'Brazil': {
        'EWZ': 'iShares MSCI Brazil',
        'BRF': 'VanEck Brazil Small-Cap',
    },
    'Mexico': {
        'EWW': 'iShares MSCI Mexico',
    },
    'Chile': {
        'ECH': 'iShares MSCI Chile',
    },
    'Peru': {
        'EPU': 'iShares MSCI Peru',
    },
    'Latin America': {
        'ILF': 'iShares Latin America 40',
    },
    'Argentina': {
        'ARGT': 'Global X MSCI Argentina',
    },
    
    # Middle East & Africa
    'Israel': {
        'EIS': 'iShares MSCI Israel',
    },
    'Saudi Arabia': {
        'KSA': 'iShares MSCI Saudi Arabia',
    },
    'UAE': {
        'UAE': 'iShares MSCI UAE',
    },
    'Qatar': {
        'QAT': 'iShares MSCI Qatar',
    },
    'South Africa': {
        'EZA': 'iShares MSCI South Africa',
    },
    'Africa': {
        'AFK': 'VanEck Africa',
    },
}

# Create flat mapping of ticker to country
TICKER_TO_COUNTRY = {}
for country, etfs in INTERNATIONAL_ETFS.items():
    for ticker in etfs.keys():
        TICKER_TO_COUNTRY[ticker] = country

# Primary ETF for each country (for summary chart)
PRIMARY_ETFS = {
    # Regions
    'Global': 'VT',
    'Developed Markets (ex-US)': 'EFA',
    'Emerging Markets': 'EEM',
    'Europe': 'VGK',
    'International ex-US': 'VXUS',
    'Asia ex-Japan': 'AAXJ',
    'Latin America': 'ILF',
    'Africa': 'AFK',
    
    # Europe
    'Germany': 'EWG',
    'France': 'EWQ',
    'United Kingdom': 'EWU',
    'Switzerland': 'EWL',
    'Spain': 'EWP',
    'Italy': 'EWI',
    'Netherlands': 'EWN',
    'Sweden': 'EWD',
    'Belgium': 'EWK',
    'Austria': 'EWO',
    'Denmark': 'EDEN',
    'Finland': 'EFNL',
    'Norway': 'ENOR',
    'Ireland': 'EIRL',
    'Poland': 'EPOL',
    'Greece': 'GREK',
    'Turkey': 'TUR',
    
    # Asia Pacific
    'Japan': 'EWJ',
    'China': 'FXI',
    'Hong Kong': 'EWH',
    'South Korea': 'EWY',
    'Taiwan': 'EWT',
    'India': 'INDA',
    'Singapore': 'EWS',
    'Malaysia': 'EWM',
    'Thailand': 'THD',
    'Indonesia': 'EIDO',
    'Philippines': 'EPHE',
    'Vietnam': 'VNM',
    'Australia': 'EWA',
    
    # Americas
    'Canada': 'EWC',
    'Brazil': 'EWZ',
    'Mexico': 'EWW',
    'Chile': 'ECH',
    'Peru': 'EPU',
    'Argentina': 'ARGT',
    
    # Middle East & Africa
    'Israel': 'EIS',
    'Saudi Arabia': 'KSA',
    'UAE': 'UAE',
    'Qatar': 'QAT',
    'South Africa': 'EZA',
}


def get_ticker_listing():
    """Fetch the ticker listing for ETFs from the API."""
    url = f"{API_BASE_URL}/ticker_listing"
    params = {
        'type': 'etf',
        'userid': USER_ID
    }
    
    print("Fetching ETF ticker listing...")
    response = requests.get(url, params=params)
    response.raise_for_status()
    
    # Parse CSV response
    lines = response.text.strip().split('\n')
    tickers = {}
    for line in lines[1:]:  # Skip header
        if line.strip():
            parts = line.split(',')
            if len(parts) >= 4:
                tickers[parts[0].strip()] = {
                    'name': parts[1].strip(),
                    'start_date': parts[2].strip(),
                    'end_date': parts[3].strip()
                }
    
    return tickers


def download_etf_data(period='full', timeframe='1day', target_tickers=None):
    """Download ETF data from the API."""
    url = f"{API_BASE_URL}/data_file"
    
    print(f"Downloading ETF data (period={period}, timeframe={timeframe})...")
    
    if period == 'full' and target_tickers:
        # For full period, we need to download by ticker range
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
            
            print(f"  Downloading range '{letter}'...", end=' ', flush=True)
            response = requests.get(url, params=params, allow_redirects=True)
            response.raise_for_status()
            
            if len(response.content) > 100:  # Valid zip file
                all_zip_contents.append(response.content)
                print(f"{len(response.content) / (1024*1024):.2f} MB")
            else:
                print("skipped (no data)")
        
        return all_zip_contents
    else:
        # For other periods, single download
        params = {
            'type': 'etf',
            'period': period,
            'timeframe': timeframe,
            'userid': USER_ID
        }
        
        print("This may take a few minutes...")
        response = requests.get(url, params=params, allow_redirects=True)
        response.raise_for_status()
        
        return [response.content]


def parse_zip_data(zip_contents, target_tickers=None):
    """Parse zip archives and extract CSV data into DataFrames."""
    all_data = {}
    total_files = 0
    
    # Handle both single content and list of contents
    if not isinstance(zip_contents, list):
        zip_contents = [zip_contents]
    
    for zip_content in zip_contents:
        if len(zip_content) < 100:
            continue
            
        try:
            with zipfile.ZipFile(io.BytesIO(zip_content)) as zf:
                file_list = zf.namelist()
                total_files += len(file_list)
                
                for filename in file_list:
                    if filename.endswith('.txt') or filename.endswith('.csv'):
                        # Extract ticker from filename (e.g., "EWJ_full_1day_UNADJUSTED.txt" -> "EWJ")
                        basename = os.path.basename(filename)
                        ticker = basename.split('_')[0]
                        
                        # Only parse target tickers if specified
                        if target_tickers and ticker not in target_tickers:
                            continue
                        
                        with zf.open(filename) as f:
                            try:
                                # Read CSV data
                                df = pd.read_csv(f, header=None, 
                                                names=['DateTime', 'Open', 'High', 'Low', 'Close', 'Volume'])
                                
                                # Parse datetime
                                df['DateTime'] = pd.to_datetime(df['DateTime'])
                                df.set_index('DateTime', inplace=True)
                                
                                all_data[ticker] = df
                                
                            except Exception as e:
                                print(f"Error parsing {filename}: {e}")
        except zipfile.BadZipFile:
            continue
    
    print(f"Found {total_files} files in archives")
    print(f"Successfully parsed {len(all_data)} target ETF datasets")
    return all_data


def calculate_normalized_equity(df, start_date=None):
    """Calculate normalized equity curve (starting at 100)."""
    if df is None or df.empty:
        return None
    
    prices = df['Close'].dropna()
    
    if start_date:
        prices = prices[prices.index >= start_date]
    
    if len(prices) < 2:
        return None
    
    # Normalize to start at 100
    normalized = (prices / prices.iloc[0]) * 100
    return normalized


def plot_by_region(all_data, output_dir='plots'):
    """Plot equity curves grouped by region."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Set up plotting style
    sns.set_style("whitegrid")
    plt.rcParams['figure.figsize'] = (14, 8)
    plt.rcParams['font.size'] = 10
    
    # Define regions and their countries
    regions = {
        'Europe': ['Germany', 'France', 'United Kingdom', 'Switzerland', 'Spain', 'Italy', 
                   'Netherlands', 'Sweden', 'Belgium', 'Austria', 'Denmark', 'Finland',
                   'Norway', 'Ireland', 'Poland', 'Greece', 'Turkey'],
        'Asia Pacific': ['Japan', 'China', 'Hong Kong', 'South Korea', 'Taiwan', 'India',
                        'Singapore', 'Malaysia', 'Thailand', 'Indonesia', 'Philippines',
                        'Vietnam', 'Australia'],
        'Americas': ['Canada', 'Brazil', 'Mexico', 'Chile', 'Peru', 'Argentina'],
        'Middle East & Africa': ['Israel', 'Saudi Arabia', 'UAE', 'Qatar', 'South Africa'],
    }
    
    # Plot each region
    for region_name, countries in regions.items():
        fig, ax = plt.subplots(figsize=(16, 10))
        
        plotted = 0
        for country in countries:
            if country in PRIMARY_ETFS:
                ticker = PRIMARY_ETFS[country]
                if ticker in all_data:
                    equity = calculate_normalized_equity(all_data[ticker])
                    if equity is not None and len(equity) > 10:
                        ax.plot(equity.index, equity.values, label=f'{country} ({ticker})', 
                               alpha=0.8, linewidth=1.5)
                        plotted += 1
        
        if plotted > 0:
            ax.set_title(f'{region_name} - Country ETF Equity Curves (Normalized to 100)', 
                        fontsize=14, fontweight='bold')
            ax.set_xlabel('Date', fontsize=11)
            ax.set_ylabel('Normalized Price (Start = 100)', fontsize=11)
            ax.legend(loc='upper left', fontsize=9, ncol=2)
            ax.grid(True, alpha=0.3)
            ax.axhline(y=100, color='gray', linestyle='--', alpha=0.5)
            
            plt.tight_layout()
            safe_name = region_name.replace(' ', '_').replace('&', 'and')
            filepath = os.path.join(output_dir, f'{safe_name}_countries.png')
            plt.savefig(filepath, dpi=150, bbox_inches='tight')
            print(f"Saved: {filepath}")
        
        plt.close()


def plot_major_indices_comparison(all_data, output_dir='plots'):
    """Plot major regional benchmarks comparison."""
    os.makedirs(output_dir, exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(16, 10))
    
    # Major regional ETFs to compare
    major_etfs = [
        ('VT', 'Global (VT)'),
        ('EFA', 'Developed ex-US (EFA)'),
        ('EEM', 'Emerging Markets (EEM)'),
        ('VGK', 'Europe (VGK)'),
        ('EWJ', 'Japan (EWJ)'),
        ('FXI', 'China (FXI)'),
        ('INDA', 'India (INDA)'),
        ('EWZ', 'Brazil (EWZ)'),
        ('EWC', 'Canada (EWC)'),
        ('EWU', 'UK (EWU)'),
        ('EWG', 'Germany (EWG)'),
        ('EWY', 'South Korea (EWY)'),
        ('EWT', 'Taiwan (EWT)'),
        ('EWA', 'Australia (EWA)'),
    ]
    
    # Find common start date (where all have data)
    start_dates = []
    for ticker, _ in major_etfs:
        if ticker in all_data:
            start_dates.append(all_data[ticker].index.min())
    
    if start_dates:
        common_start = max(start_dates)
        print(f"Common start date for major indices: {common_start}")
    else:
        common_start = None
    
    for ticker, label in major_etfs:
        if ticker in all_data:
            equity = calculate_normalized_equity(all_data[ticker], start_date=common_start)
            if equity is not None and len(equity) > 10:
                ax.plot(equity.index, equity.values, label=label, alpha=0.85, linewidth=2)
    
    ax.set_title('Global Markets Comparison - Major ETFs (Normalized to 100)', 
                fontsize=16, fontweight='bold')
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Normalized Price (Start = 100)', fontsize=12)
    ax.legend(loc='upper left', fontsize=10, ncol=2)
    ax.grid(True, alpha=0.3)
    ax.axhline(y=100, color='gray', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    filepath = os.path.join(output_dir, 'global_markets_comparison.png')
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    print(f"\nSaved: {filepath}")
    plt.close()


def plot_all_countries(all_data, output_dir='plots'):
    """Create a comprehensive plot with all country ETFs."""
    os.makedirs(output_dir, exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(20, 12))
    
    # Use primary ETF for each country
    countries_plotted = []
    
    for country, ticker in PRIMARY_ETFS.items():
        # Skip regional benchmarks for this plot
        if country in ['Global', 'Developed Markets (ex-US)', 'Emerging Markets', 
                       'Europe', 'International ex-US', 'Asia ex-Japan', 
                       'Latin America', 'Africa']:
            continue
            
        if ticker in all_data:
            equity = calculate_normalized_equity(all_data[ticker])
            if equity is not None and len(equity) > 100:  # At least 100 data points
                ax.plot(equity.index, equity.values, label=f'{country} ({ticker})', 
                       alpha=0.7, linewidth=1.2)
                countries_plotted.append(country)
    
    ax.set_title(f'All Country ETFs - Equity Curves (Normalized to 100)\n{len(countries_plotted)} Countries', 
                fontsize=16, fontweight='bold')
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Normalized Price (Start = 100)', fontsize=12)
    ax.legend(loc='upper left', fontsize=8, ncol=3)
    ax.grid(True, alpha=0.3)
    ax.axhline(y=100, color='gray', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    filepath = os.path.join(output_dir, 'all_countries_equity.png')
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    print(f"Saved: {filepath}")
    plt.close()
    
    return countries_plotted


def plot_performance_table(all_data, output_dir='plots'):
    """Create a performance summary table."""
    os.makedirs(output_dir, exist_ok=True)
    
    performance_data = []
    
    for country, ticker in PRIMARY_ETFS.items():
        if ticker in all_data:
            df = all_data[ticker]
            if df is not None and len(df) > 252:  # At least 1 year of data
                prices = df['Close'].dropna()
                
                # Calculate returns
                total_return = (prices.iloc[-1] / prices.iloc[0] - 1) * 100
                
                # Calculate annualized return
                years = (prices.index[-1] - prices.index[0]).days / 365.25
                annualized_return = ((prices.iloc[-1] / prices.iloc[0]) ** (1/years) - 1) * 100 if years > 0 else 0
                
                # Calculate YTD return (if we have 2024 data)
                ytd_prices = prices[prices.index >= '2024-01-01']
                ytd_return = (ytd_prices.iloc[-1] / ytd_prices.iloc[0] - 1) * 100 if len(ytd_prices) > 1 else None
                
                # 1-year return
                one_year_ago = prices.index[-1] - pd.Timedelta(days=365)
                yr1_prices = prices[prices.index >= one_year_ago]
                yr1_return = (yr1_prices.iloc[-1] / yr1_prices.iloc[0] - 1) * 100 if len(yr1_prices) > 1 else None
                
                performance_data.append({
                    'Country/Region': country,
                    'Ticker': ticker,
                    'Start Date': prices.index[0].strftime('%Y-%m-%d'),
                    'Total Return %': round(total_return, 1),
                    'Ann. Return %': round(annualized_return, 1),
                    '1Y Return %': round(yr1_return, 1) if yr1_return else 'N/A',
                    'YTD Return %': round(ytd_return, 1) if ytd_return else 'N/A',
                })
    
    # Create DataFrame and sort by annualized return
    perf_df = pd.DataFrame(performance_data)
    perf_df = perf_df.sort_values('Ann. Return %', ascending=False)
    
    # Save to CSV
    csv_path = os.path.join(output_dir, 'performance_summary.csv')
    perf_df.to_csv(csv_path, index=False)
    print(f"\nSaved performance summary: {csv_path}")
    
    # Print top and bottom performers
    print("\n" + "=" * 70)
    print("TOP 10 PERFORMERS (by Annualized Return)")
    print("=" * 70)
    print(perf_df.head(10).to_string(index=False))
    
    print("\n" + "=" * 70)
    print("BOTTOM 10 PERFORMERS (by Annualized Return)")
    print("=" * 70)
    print(perf_df.tail(10).to_string(index=False))
    
    return perf_df


def main():
    """Main function to download data and create plots."""
    print("=" * 70)
    print("International ETF Equity Plotter")
    print("Using Country-Specific ETFs as Benchmarks")
    print("=" * 70)
    
    # Get all target tickers
    target_tickers = set(TICKER_TO_COUNTRY.keys())
    print(f"\nTargeting {len(target_tickers)} international ETFs")
    
    # Get ticker listing to verify availability
    available_tickers = get_ticker_listing()
    available_targets = target_tickers.intersection(available_tickers.keys())
    print(f"Found {len(available_targets)} of {len(target_tickers)} target ETFs available")
    
    # Download historical data
    print("\n" + "=" * 70)
    zip_contents = download_etf_data(period='full', timeframe='1day', target_tickers=available_targets)
    total_size = sum(len(z) for z in zip_contents) / (1024*1024)
    print(f"Total downloaded: {total_size:.2f} MB of data")
    
    # Parse the data (only target tickers to save memory)
    print("\n" + "=" * 70)
    all_data = parse_zip_data(zip_contents, target_tickers=available_targets)
    
    # Create plots
    print("\n" + "=" * 70)
    print("Creating equity plots...")
    
    # Plot major indices comparison
    plot_major_indices_comparison(all_data)
    
    # Plot by region
    plot_by_region(all_data)
    
    # Plot all countries
    countries = plot_all_countries(all_data)
    
    # Performance summary
    perf_df = plot_performance_table(all_data)
    
    print("\n" + "=" * 70)
    print(f"Done! Plotted {len(countries)} country ETFs.")
    print("Check the 'plots' directory for output files:")
    print("  - global_markets_comparison.png (major regional ETFs)")
    print("  - Europe_countries.png")
    print("  - Asia_Pacific_countries.png")
    print("  - Americas_countries.png")
    print("  - Middle_East_and_Africa_countries.png")
    print("  - all_countries_equity.png")
    print("  - performance_summary.csv")
    print("=" * 70)


if __name__ == "__main__":
    main()
