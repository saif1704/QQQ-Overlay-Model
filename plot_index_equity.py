#!/usr/bin/env python3
"""
Script to fetch index data from FirstRate Data API and plot equity curves
for indices from different countries.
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

# Country/Region mapping for available indices based on actual FirstRate Data tickers
INDEX_COUNTRY_MAP = {
    # Netherlands
    'AEX': 'Netherlands',
    
    # United Kingdom
    'ASX': 'United Kingdom',  # FTSE All Share
    'UKX': 'United Kingdom',  # FTSE 100
    
    # Germany
    'DAX': 'Germany',
    
    # S&P 500 and related indices
    'SPX': 'United States - S&P 500',
    'OEX': 'United States - S&P 500',  # S&P 100
    'SGX': 'United States - S&P 500',  # S&P 500 Growth
    'SVX': 'United States - S&P 500',  # S&P 500 Value
    'SPXPG': 'United States - S&P 500',  # S&P 500 Pure Growth
    'SPXPV': 'United States - S&P 500',  # S&P 500 Pure Value
    'XSP': 'United States - S&P 500',  # Mini S&P 500
    'XSR': 'United States - S&P 500',  # S&P 500 Settlement Reduced
    'SET': 'United States - S&P 500',  # S&P 500 Settlement Index
    'SP500LVOL': 'United States - S&P 500',  # S&P 500 Low Volatility
    'SPTMI': 'United States - S&P 500',  # S&P Total Market
    
    # S&P Mid Cap & Small Cap
    'MID': 'United States - S&P MidCap',
    'MIDG': 'United States - S&P MidCap',
    'MIDV': 'United States - S&P MidCap',
    'SPMPG': 'United States - S&P MidCap',
    'SPMPV': 'United States - S&P MidCap',
    'SP600': 'United States - S&P SmallCap',
    'SMLG': 'United States - S&P SmallCap',
    'SPSPG': 'United States - S&P SmallCap',
    'SPSPV': 'United States - S&P SmallCap',
    'SPSV': 'United States - S&P SmallCap',
    
    # Dow Jones
    'DJI': 'United States - Dow Jones',
    'DJX': 'United States - Dow Jones',
    'DXL': 'United States - Dow Jones',
    'DJTTR': 'United States - Dow Jones',  # DJ Transportation
    'DJINET': 'United States - Dow Jones',  # DJ Internet
    'DJR': 'United States - Dow Jones',  # DJ Equity REIT
    'DUX': 'United States - Dow Jones',  # DJ Utility
    'UTIL': 'United States - Dow Jones',  # DJ Utilities
    'DWCF': 'United States - Dow Jones',  # DJ Total US Stock Market
    'DWCPF': 'United States - Dow Jones',  # DJ US Completion
    'DWLG': 'United States - Dow Jones',  # DJ Large-Cap Growth
    'DWLV': 'United States - Dow Jones',  # DJ Large-Cap Value
    'REIT': 'United States - Dow Jones',  # DJ Equity REIT
    
    # Nasdaq
    'NDX': 'United States - Nasdaq',  # Nasdaq 100
    'COMP': 'United States - Nasdaq',  # Nasdaq Composite
    'NQX': 'United States - Nasdaq',  # Nasdaq 100 Reduced Value
    'XNDX': 'United States - Nasdaq',  # Nasdaq 100 Total Return
    
    # Russell
    'RUT': 'United States - Russell',  # Russell 2000
    'RUA': 'United States - Russell',  # Russell 3000
    'RUI': 'United States - Russell',  # Russell 1000
    'MRUT': 'United States - Russell',  # Mini Russell 2000
    'RLS': 'United States - Russell',  # Russell 2000 Settlement
    
    # NYSE
    'NYA': 'United States - NYSE',  # NYSE Composite
    'NYFANG': 'United States - NYSE',  # NYSE FANG+
    'XAX': 'United States - NYSE',  # AMEX Composite
    'XMI': 'United States - NYSE',  # NYSE Arca Major Market
    
    # Wilshire
    'W5000': 'United States - Wilshire',  # Wilshire 5000
    
    # CBOE Volatility Indices
    'VIX': 'United States - Volatility',
    'VIX1D': 'United States - Volatility',
    'VIX1Y': 'United States - Volatility',
    'VIX3M': 'United States - Volatility',
    'VIX6M': 'United States - Volatility',
    'VIX9D': 'United States - Volatility',
    'VVIX': 'United States - Volatility',
    'VXD': 'United States - Volatility',  # DJIA Volatility
    'VXN': 'United States - Volatility',  # Nasdaq Volatility
    'RVX': 'United States - Volatility',  # Russell 2000 Volatility
    'VIF': 'United States - Volatility',
    'VIN': 'United States - Volatility',
    'GVZ': 'United States - Volatility',  # Gold Volatility
    'OVX': 'United States - Volatility',  # Oil Volatility
    'EVZ': 'United States - Volatility',  # Euro Volatility
    'SKEW': 'United States - Volatility',  # CBOE Skew
    'VXTLT': 'United States - Volatility',  # Treasury Volatility
    
    # CBOE Strategy Indices
    'BXM': 'United States - CBOE Strategy',  # S&P 500 BuyWrite
    'BXN': 'United States - CBOE Strategy',  # Nasdaq 100 BuyWrite
    'BXD': 'United States - CBOE Strategy',  # DJIA BuyWrite
    'BXR': 'United States - CBOE Strategy',  # Russell 2000 BuyWrite
    'PUT': 'United States - CBOE Strategy',  # S&P 500 PutWrite
    'WPUT': 'United States - CBOE Strategy',  # One-Week PutWrite
    'CLL': 'United States - CBOE Strategy',  # S&P 500 Collar
    'VPD': 'United States - CBOE Strategy',  # VIX Premium Strategy
    'VPN': 'United States - CBOE Strategy',  # Capped VIX Premium
    'VXTH': 'United States - CBOE Strategy',  # VIX Tail Hedge
    'LOVOL': 'United States - CBOE Strategy',  # Low Volatility
    'SMILE': 'United States - CBOE Strategy',  # S&P 500 Smile
    'RXM': 'United States - CBOE Strategy',  # S&P 500 Risk Reversal
    'SPEN': 'United States - CBOE Strategy',  # Enhanced Growth
    'SPRI': 'United States - CBOE Strategy',  # Range Bound Premium
    'SPRO': 'United States - CBOE Strategy',  # Buffer Protect
    
    # CBOE Correlation Indices
    'COR1M': 'United States - Correlation',
    'COR1Y': 'United States - Correlation',
    'COR30D': 'United States - Correlation',
    'COR3M': 'United States - Correlation',
    'COR6M': 'United States - Correlation',
    'COR9M': 'United States - Correlation',
    
    # Treasury Indices
    'TNX': 'United States - Treasury',  # 10 Year Treasury
    'TYX': 'United States - Treasury',  # 30 Year Treasury
    'FVX': 'United States - Treasury',  # 5 Year Treasury
    
    # Sector Indices
    'BKX': 'United States - Sector',  # KBW Bank Index
    'HGX': 'United States - Sector',  # Housing Sector
    'OSX': 'United States - Sector',  # Oil Service
    'UTY': 'United States - Sector',  # Utility Sector
    'XAU': 'United States - Sector',  # Gold & Silver
    'DRG': 'United States - Sector',  # Pharmaceutical
    'SPSIBI': 'United States - Sector',  # Biotechnology
    'CEX': 'United States - Sector',  # Chemicals
    
    # Commodity Indices
    'SPGSCI': 'United States - Commodity',  # S&P GSCI
    'DJCIAGC': 'United States - Commodity',
    'DJCICC': 'United States - Commodity',
    'DJCIEN': 'United States - Commodity',
    'DJCIGC': 'United States - Commodity',
    'DJCIGR': 'United States - Commodity',
    'DJCIIK': 'United States - Commodity',
    'DJCIKC': 'United States - Commodity',
    'DJCISB': 'United States - Commodity',
    'DJCISI': 'United States - Commodity',
    
    # Currency
    'DXY': 'United States - Currency',  # US Dollar Index
    'XDA': 'United States - Currency',  # AUD Currency
    'XDB': 'United States - Currency',  # GBP Currency
    
    # Bitcoin/Crypto
    'BRR': 'Crypto',  # Bitcoin Reference Rate
    'BRTI': 'Crypto',  # Bitcoin Real-Time Index
    'NYXBT': 'Crypto',  # NYSE Bitcoin Index
    
    # European Index
    'XEO': 'Europe',  # S&P European 100
    'CXU': 'Multi-Region',  # US-Europe-Japan Basket
    
    # VIX Related
    'VRO': 'United States - Volatility',
    'VWA': 'United States - Volatility',
    'VWB': 'United States - Volatility',
    'VOLI': 'United States - Volatility',
    'VAF': 'United States - Volatility',
    'DVS': 'United States - S&P 500',  # Dividend Index
}


def get_ticker_listing():
    """Fetch the ticker listing for indices from the API."""
    url = f"{API_BASE_URL}/ticker_listing"
    params = {
        'type': 'index',
        'userid': USER_ID
    }
    
    print("Fetching ticker listing...")
    response = requests.get(url, params=params)
    response.raise_for_status()
    
    # Parse CSV response
    lines = response.text.strip().split('\n')
    tickers = []
    for line in lines:
        if line.strip():
            parts = line.split(',')
            if len(parts) >= 4:
                tickers.append({
                    'ticker': parts[0].strip(),
                    'name': parts[1].strip(),
                    'start_date': parts[2].strip(),
                    'end_date': parts[3].strip()
                })
    
    print(f"Found {len(tickers)} tickers")
    return tickers


def get_last_update():
    """Get the last update date for index data."""
    url = f"{API_BASE_URL}/last_update"
    params = {
        'type': 'index',
        'userid': USER_ID
    }
    
    response = requests.get(url, params=params)
    response.raise_for_status()
    return response.text.strip()


def download_index_data(period='full', timeframe='1day'):
    """Download index data from the API."""
    url = f"{API_BASE_URL}/data_file"
    params = {
        'type': 'index',
        'period': period,
        'timeframe': timeframe,
        'userid': USER_ID
    }
    
    print(f"Downloading index data (period={period}, timeframe={timeframe})...")
    print("This may take a few minutes for full historical data...")
    
    response = requests.get(url, params=params, stream=True)
    response.raise_for_status()
    
    return response.content


def parse_zip_data(zip_content):
    """Parse the zip archive and extract CSV data into DataFrames."""
    all_data = {}
    
    with zipfile.ZipFile(io.BytesIO(zip_content)) as zf:
        file_list = zf.namelist()
        print(f"Found {len(file_list)} files in archive")
        
        for filename in file_list:
            if filename.endswith('.txt') or filename.endswith('.csv'):
                # Extract ticker from filename (e.g., "SPX.txt" -> "SPX")
                ticker = os.path.splitext(os.path.basename(filename))[0]
                
                with zf.open(filename) as f:
                    try:
                        # Read CSV data
                        # Format: DateTime,Open,High,Low,Close,Volume
                        df = pd.read_csv(f, header=None, 
                                        names=['DateTime', 'Open', 'High', 'Low', 'Close', 'Volume'])
                        
                        # Parse datetime
                        df['DateTime'] = pd.to_datetime(df['DateTime'])
                        df.set_index('DateTime', inplace=True)
                        
                        # Store data
                        all_data[ticker] = df
                        
                    except Exception as e:
                        print(f"Error parsing {filename}: {e}")
    
    print(f"Successfully parsed {len(all_data)} index datasets")
    return all_data


def identify_country(ticker, name=''):
    """Identify the country/category for a given ticker."""
    # First check direct ticker mapping
    ticker_upper = ticker.upper()
    if ticker_upper in INDEX_COUNTRY_MAP:
        return INDEX_COUNTRY_MAP[ticker_upper]
    
    # Check if any mapping key is in the ticker
    for key, country in INDEX_COUNTRY_MAP.items():
        if key in ticker_upper or ticker_upper in key:
            return country
    
    # Check name for category hints (most indices are US-based)
    name_upper = name.upper()
    
    # International indices
    if 'FTSE' in name_upper or 'LONDON' in name_upper:
        return 'United Kingdom'
    if 'DAX' in name_upper or 'FRANKFURT' in name_upper or 'GERMAN' in name_upper:
        return 'Germany'
    if 'AMSTERDAM' in name_upper or 'AEX' in name_upper:
        return 'Netherlands'
    if 'EUROPEAN' in name_upper or 'EURO' in name_upper:
        return 'Europe'
    
    # US index categories based on name
    if 'S&P' in name_upper or 'STANDARD' in name_upper:
        if '500' in name_upper:
            return 'United States - S&P 500'
        if 'MIDCAP' in name_upper or 'MID CAP' in name_upper:
            return 'United States - S&P MidCap'
        if 'SMALL' in name_upper or '600' in name_upper:
            return 'United States - S&P SmallCap'
        return 'United States - S&P'
    
    if 'DOW JONES' in name_upper or 'DJ' in name_upper or 'DJIA' in name_upper:
        return 'United States - Dow Jones'
    
    if 'NASDAQ' in name_upper:
        return 'United States - Nasdaq'
    
    if 'RUSSELL' in name_upper:
        return 'United States - Russell'
    
    if 'NYSE' in name_upper or 'NEW YORK' in name_upper:
        return 'United States - NYSE'
    
    if 'VOLATILITY' in name_upper or 'VIX' in name_upper or 'VOLDEX' in name_upper:
        return 'United States - Volatility'
    
    if 'CBOE' in name_upper:
        if 'VOLATILITY' in name_upper or 'VIX' in name_upper:
            return 'United States - Volatility'
        return 'United States - CBOE Strategy'
    
    if 'TREASURY' in name_upper:
        return 'United States - Treasury'
    
    if 'COMMODITY' in name_upper or 'GOLD' in name_upper or 'SILVER' in name_upper:
        return 'United States - Commodity'
    
    if 'BITCOIN' in name_upper or 'CRYPTO' in name_upper:
        return 'Crypto'
    
    if 'CURRENCY' in name_upper or 'DOLLAR' in name_upper:
        return 'United States - Currency'
    
    if any(x in name_upper for x in ['BANK', 'HOUSING', 'OIL', 'UTILITY', 'PHARMA', 'BIOTECH', 
                                       'SECTOR', 'INTERNET', 'REIT', 'REAL ESTATE']):
        return 'United States - Sector'
    
    # Default to US - Other for remaining US indices
    return 'United States - Other'


def calculate_normalized_equity(df):
    """Calculate normalized equity curve (starting at 100)."""
    if df is None or df.empty:
        return None
    
    # Use Close prices
    prices = df['Close'].dropna()
    if len(prices) < 2:
        return None
    
    # Normalize to start at 100
    normalized = (prices / prices.iloc[0]) * 100
    return normalized


def plot_equity_by_country(all_data, ticker_info, output_dir='plots'):
    """Plot equity curves grouped by country."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Create ticker to name mapping
    ticker_names = {t['ticker']: t['name'] for t in ticker_info}
    
    # Group data by country
    country_data = {}
    for ticker, df in all_data.items():
        name = ticker_names.get(ticker, '')
        country = identify_country(ticker, name)
        
        if country not in country_data:
            country_data[country] = {}
        country_data[country][ticker] = df
    
    print(f"\nFound indices from {len(country_data)} countries/regions")
    for country, indices in sorted(country_data.items()):
        print(f"  {country}: {len(indices)} indices")
    
    # Set up plotting style
    sns.set_style("whitegrid")
    plt.rcParams['figure.figsize'] = (14, 8)
    plt.rcParams['font.size'] = 10
    
    # Create individual country plots
    for country, indices in sorted(country_data.items()):
        if not indices:
            continue
            
        fig, ax = plt.subplots(figsize=(14, 8))
        
        valid_series = 0
        for ticker, df in indices.items():
            equity = calculate_normalized_equity(df)
            if equity is not None and len(equity) > 10:
                name = ticker_names.get(ticker, ticker)
                label = f"{ticker}" if len(name) > 30 else f"{ticker} ({name})"
                ax.plot(equity.index, equity.values, label=label, alpha=0.8, linewidth=1.5)
                valid_series += 1
        
        if valid_series > 0:
            ax.set_title(f'{country} - Index Equity Curves (Normalized to 100)', fontsize=14, fontweight='bold')
            ax.set_xlabel('Date', fontsize=11)
            ax.set_ylabel('Normalized Price (Start = 100)', fontsize=11)
            ax.legend(loc='upper left', fontsize=8, ncol=max(1, valid_series // 10))
            ax.grid(True, alpha=0.3)
            
            # Add horizontal line at 100
            ax.axhline(y=100, color='gray', linestyle='--', alpha=0.5)
            
            plt.tight_layout()
            
            # Save plot
            safe_country = country.replace(' ', '_').replace('/', '_')
            filepath = os.path.join(output_dir, f'{safe_country}_indices.png')
            plt.savefig(filepath, dpi=150, bbox_inches='tight')
            print(f"Saved: {filepath}")
        
        plt.close()
    
    # Create summary plot with one index per country (most popular/main)
    fig, ax = plt.subplots(figsize=(16, 10))
    
    # Select representative index for each category
    main_indices = {
        # International
        'Netherlands': ['AEX'],
        'United Kingdom': ['UKX', 'ASX'],
        'Germany': ['DAX'],
        'Europe': ['XEO'],
        
        # Major US indices
        'United States - S&P 500': ['SPX', 'OEX'],
        'United States - Dow Jones': ['DJI', 'DJX'],
        'United States - Nasdaq': ['NDX', 'COMP'],
        'United States - Russell': ['RUT', 'RUA', 'RUI'],
        'United States - NYSE': ['NYA', 'NYFANG'],
        
        # Other US categories
        'United States - S&P MidCap': ['MID'],
        'United States - S&P SmallCap': ['SP600'],
        'United States - Wilshire': ['W5000'],
        'United States - Volatility': ['VIX'],
        'United States - Treasury': ['TNX'],
        'United States - Sector': ['BKX', 'HGX', 'OSX'],
        
        # Crypto
        'Crypto': ['BRR', 'BRTI'],
    }
    
    plotted = []
    for category, preferred in main_indices.items():
        if category in country_data:
            for ticker in preferred:
                if ticker in country_data[category]:
                    equity = calculate_normalized_equity(country_data[category][ticker])
                    if equity is not None and len(equity) > 10:
                        ax.plot(equity.index, equity.values, label=f'{ticker} ({category})', 
                               alpha=0.8, linewidth=2)
                        plotted.append(category)
                        break
    
    # Add any categories not yet plotted (skip 'Other' categories and subcategories)
    for category, indices in country_data.items():
        if category not in plotted and 'Other' not in category and 'Strategy' not in category and 'Correlation' not in category:
            for ticker, df in indices.items():
                equity = calculate_normalized_equity(df)
                if equity is not None and len(equity) > 10:
                    ax.plot(equity.index, equity.values, label=f'{ticker} ({category})', 
                           alpha=0.7, linewidth=1.5)
                    break
    
    ax.set_title('Global Index Comparison - Equity Curves (Normalized to 100)', fontsize=16, fontweight='bold')
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Normalized Price (Start = 100)', fontsize=12)
    ax.legend(loc='upper left', fontsize=9, ncol=2)
    ax.grid(True, alpha=0.3)
    ax.axhline(y=100, color='gray', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    filepath = os.path.join(output_dir, 'global_indices_summary.png')
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    print(f"\nSaved summary plot: {filepath}")
    plt.close()
    
    return country_data


def main():
    """Main function to download data and create plots."""
    print("=" * 60)
    print("FirstRate Data Index Equity Plotter")
    print("=" * 60)
    
    # Check last update
    try:
        last_update = get_last_update()
        print(f"Last data update: {last_update}")
    except Exception as e:
        print(f"Could not fetch last update date: {e}")
    
    # Get ticker listing
    ticker_info = get_ticker_listing()
    
    # Print available tickers
    print("\nAvailable indices:")
    for t in ticker_info[:10]:
        print(f"  {t['ticker']}: {t['name']} ({t['start_date']} to {t['end_date']})")
    if len(ticker_info) > 10:
        print(f"  ... and {len(ticker_info) - 10} more")
    
    # Download historical data
    print("\n" + "=" * 60)
    zip_content = download_index_data(period='full', timeframe='1day')
    print(f"Downloaded {len(zip_content) / (1024*1024):.2f} MB of data")
    
    # Parse the data
    print("\n" + "=" * 60)
    all_data = parse_zip_data(zip_content)
    
    # Plot equity curves
    print("\n" + "=" * 60)
    print("Creating equity plots...")
    country_data = plot_equity_by_country(all_data, ticker_info)
    
    print("\n" + "=" * 60)
    print("Done! Check the 'plots' directory for output files.")
    print("=" * 60)


if __name__ == "__main__":
    main()
