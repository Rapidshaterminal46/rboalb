# free signals: https://194-242-56-10.sslip.io/m/gh
"""
===============================================================================
 MNQ DATA ACQUISITION & BACKTESTING TOOLKIT
===============================================================================
 Purpose: Download MNQ historical data from multiple FREE/cheap sources,
          convert to Sierra Chart .scid format for replay backtesting,
          and run basic Python-based wall-detection backtest.

 Data Sources:
   1. Databento  ($125 FREE credits on signup) - BEST: tick-level with bid/ask
   2. Yahoo Finance (FREE, no signup)          - BACKUP: 1-min OHLCV, 7 days
   3. CSV Import (any source)                  - MANUAL: your own data files

 Output Formats:
   - Sierra Chart .scid binary file (for SC Replay Backtesting)
   - CSV file (for Python analysis)
   - Range Bars (built from tick/minute data)

 Usage:
   python mnq_data_toolkit.py --help
===============================================================================
"""

import os
import sys
import struct
import csv
import json
import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np
import pandas as pd

# ============================================================================
# CONSTANTS
# ============================================================================

MNQ_TICK_SIZE = 0.25       # MNQ minimum price increment
MNQ_TICK_VALUE = 0.50      # Dollar value per tick ($2 per point, 4 ticks per point)
MNQ_POINT_VALUE = 2.00     # Dollar value per point

# Sierra Chart SCID file format constants
SCID_HEADER_SIZE = 56      # bytes
SCID_RECORD_SIZE = 40      # bytes
SCID_MAGIC = b"SCID"
SCID_VERSION = 1

# SCDateTime epoch: December 30, 1899 (microseconds)
SCDATETIME_EPOCH = datetime(1899, 12, 30, tzinfo=timezone.utc)


# ============================================================================
# SECTION 1: SIERRA CHART .SCID FILE WRITER
# ============================================================================

def datetime_to_scdatetimems(dt):
    """Convert Python datetime to SCDateTimeMS (microseconds since 1899-12-30)."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    delta = dt - SCDATETIME_EPOCH
    # SCDateTimeMS = microseconds since epoch
    return int(delta.total_seconds() * 1_000_000)


def scdatetimems_to_datetime(scdt_ms):
    """Convert SCDateTimeMS back to Python datetime (UTC)."""
    return SCDATETIME_EPOCH + timedelta(microseconds=scdt_ms)


def write_scid_header(f):
    """Write the 56-byte SCID file header."""
    # FileTypeUniqueHeaderID (4 bytes) = "SCID"
    # HeaderSize (4 bytes uint32) = 56
    # RecordSize (4 bytes uint32) = 40
    # Version (2 bytes uint16) = 1
    # Unused1 (2 bytes uint16) = 0
    # UTCStartIndex (4 bytes uint32) = 0
    # Reserve (36 bytes) = zeros
    header = struct.pack('<4s I I H H I 36s',
                         SCID_MAGIC,
                         SCID_HEADER_SIZE,
                         SCID_RECORD_SIZE,
                         SCID_VERSION,
                         0,  # Unused1
                         0,  # UTCStartIndex
                         b'\x00' * 36)  # Reserve
    f.write(header)


def write_scid_record(f, dt, open_p, high_p, low_p, close_p,
                      num_trades=1, total_volume=1, bid_volume=0, ask_volume=0):
    """
    Write a single 40-byte SCID record.

    For tick data (single trade):
      - Open = 0.0 (SINGLE_TRADE_WITH_BID_ASK constant)
      - High = Ask price
      - Low = Bid price
      - Close = Trade price
      - NumTrades = 1
      - TotalVolume = trade size
      - BidVolume/AskVolume = volume at bid/ask

    For aggregated bars (e.g., 1-second, 1-minute):
      - Open/High/Low/Close = bar OHLC
      - NumTrades = number of trades in bar
      - TotalVolume = total volume
      - BidVolume/AskVolume = volume at bid/ask sides
    """
    scdt = datetime_to_scdatetimems(dt)
    record = struct.pack('<q f f f f I I I I',
                         scdt,
                         float(open_p),
                         float(high_p),
                         float(low_p),
                         float(close_p),
                         int(num_trades),
                         int(total_volume),
                         int(bid_volume),
                         int(ask_volume))
    f.write(record)


def dataframe_to_scid(df, output_path, is_tick_data=False):
    """
    Convert a pandas DataFrame to Sierra Chart .scid file.

    Required columns:
      - datetime: datetime object (UTC)
      - open, high, low, close: float prices
      - volume: int total volume

    Optional columns:
      - bid_volume, ask_volume: int
      - num_trades: int
      - bid_price, ask_price: float (for tick data)
    """
    print(f"\n{'='*60}")
    print(f"  WRITING SCID FILE: {output_path}")
    print(f"  Records: {len(df)}")
    print(f"  Date range: {df['datetime'].min()} → {df['datetime'].max()}")
    print(f"{'='*60}")

    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)

    with open(output_path, 'wb') as f:
        write_scid_header(f)

        for _, row in df.iterrows():
            dt = row['datetime']
            if isinstance(dt, pd.Timestamp):
                dt = dt.to_pydatetime()
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)

            if is_tick_data:
                # Tick data format: Open=0, High=Ask, Low=Bid, Close=TradePrice
                open_p = 0.0
                high_p = row.get('ask_price', row['close'])
                low_p = row.get('bid_price', row['close'])
                close_p = row['close']
                num_trades = 1
                total_vol = int(row.get('volume', 1))
                bid_vol = int(row.get('bid_volume', 0))
                ask_vol = int(row.get('ask_volume', 0))

                # If no bid/ask volume split, assign based on trade direction
                if bid_vol == 0 and ask_vol == 0:
                    if total_vol > 0:
                        # Simple heuristic: if trade at ask → ask_volume, else bid_volume
                        if 'ask_price' in row and close_p >= row['ask_price']:
                            ask_vol = total_vol
                        elif 'bid_price' in row and close_p <= row['bid_price']:
                            bid_vol = total_vol
                        else:
                            ask_vol = total_vol  # default
            else:
                # Aggregated bar format
                open_p = row['open']
                high_p = row['high']
                low_p = row['low']
                close_p = row['close']
                num_trades = int(row.get('num_trades', row.get('volume', 1)))
                total_vol = int(row.get('volume', 0))
                bid_vol = int(row.get('bid_volume', 0))
                ask_vol = int(row.get('ask_volume', 0))

            write_scid_record(f, dt, open_p, high_p, low_p, close_p,
                              num_trades, total_vol, bid_vol, ask_vol)

    file_size = os.path.getsize(output_path)
    num_records = (file_size - SCID_HEADER_SIZE) // SCID_RECORD_SIZE
    print(f"  ✅ Written {num_records} records ({file_size:,} bytes)")
    print(f"  📁 File: {output_path}")
    return output_path


def read_scid_file(scid_path):
    """Read a .scid file and return as pandas DataFrame."""
    records = []
    with open(scid_path, 'rb') as f:
        header = f.read(SCID_HEADER_SIZE)
        magic = header[:4]
        if magic != SCID_MAGIC:
            raise ValueError(f"Not a valid SCID file (magic: {magic})")

        while True:
            data = f.read(SCID_RECORD_SIZE)
            if len(data) < SCID_RECORD_SIZE:
                break

            scdt, open_p, high_p, low_p, close_p, \
                num_trades, total_vol, bid_vol, ask_vol = struct.unpack(
                    '<q f f f f I I I I', data)

            dt = scdatetimems_to_datetime(scdt)
            records.append({
                'datetime': dt,
                'open': open_p,
                'high': high_p,
                'low': low_p,
                'close': close_p,
                'num_trades': num_trades,
                'volume': total_vol,
                'bid_volume': bid_vol,
                'ask_volume': ask_vol
            })

    df = pd.DataFrame(records)
    print(f"Read {len(df)} records from {scid_path}")
    return df


# ============================================================================
# SECTION 2: DATA SOURCE - DATABENTO ($125 FREE credits)
# ============================================================================

def download_databento(api_key, start_date, end_date, output_dir="./data",
                       schema="trades", symbol="MNQ.FUT"):
    """
    Download MNQ tick/trade data from Databento.

    SIGNUP: https://databento.com/signup → get $125 FREE credits
    INSTALL: pip install -U databento

    Args:
        api_key: Your Databento API key
        start_date: "YYYY-MM-DD" start
        end_date: "YYYY-MM-DD" end
        output_dir: Directory to save files
        schema: "trades" (recommended), "mbp-1", "ohlcv-1m", etc.
        symbol: "MNQ.FUT" for front-month continuous

    Returns:
        pandas DataFrame with tick data
    """
    try:
        import databento as db
    except ImportError:
        print("❌ databento not installed. Run: pip install -U databento")
        return None

    print(f"\n{'='*60}")
    print(f"  DATABENTO DATA DOWNLOAD")
    print(f"  Symbol: {symbol}")
    print(f"  Schema: {schema}")
    print(f"  Period: {start_date} → {end_date}")
    print(f"{'='*60}")

    os.makedirs(output_dir, exist_ok=True)

    # First check cost
    client = db.Historical(key=api_key)

    print("\n📊 Checking data cost...")
    try:
        cost = client.metadata.get_cost(
            dataset="GLBX.MDP3",
            symbols=[symbol],
            schema=schema,
            start=start_date,
            end=end_date
        )
        print(f"  💰 Estimated cost: ${cost:.4f}")
    except Exception as e:
        print(f"  ⚠️  Could not estimate cost: {e}")
        print("  Proceeding anyway...")

    print("\n📥 Downloading data...")
    try:
        data = client.timeseries.get_range(
            dataset="GLBX.MDP3",
            symbols=[symbol],
            schema=schema,
            start=start_date,
            end=end_date
        )

        df = data.to_df()
        print(f"  ✅ Downloaded {len(df)} records")

        if len(df) > 0:
            # Save raw CSV
            csv_path = os.path.join(output_dir, f"MNQ_{schema}_{start_date}_{end_date}.csv")
            df.to_csv(csv_path, index=True)
            print(f"  📁 Saved CSV: {csv_path}")

            # Convert to standard format
            df_standard = convert_databento_to_standard(df, schema)

            # Save SCID
            scid_path = os.path.join(output_dir, f"MNQ_{start_date}_{end_date}.scid")
            is_tick = schema in ('trades', 'mbp-1', 'mbo')
            dataframe_to_scid(df_standard, scid_path, is_tick_data=is_tick)

            return df_standard

    except Exception as e:
        print(f"  ❌ Download failed: {e}")
        return None


def convert_databento_to_standard(df, schema="trades"):
    """Convert Databento DataFrame to our standard format."""
    records = []

    if schema == "trades":
        for idx, row in df.iterrows():
            ts = idx if isinstance(idx, pd.Timestamp) else pd.Timestamp(idx)
            record = {
                'datetime': ts.to_pydatetime().replace(tzinfo=timezone.utc)
                           if ts.tzinfo is None else ts.to_pydatetime(),
                'close': float(row.get('price', 0)) / 1e9 if row.get('price', 0) > 100000 else float(row.get('price', 0)),
                'volume': int(row.get('size', 1)),
                'bid_volume': 0,
                'ask_volume': 0
            }
            # Assign volume to side based on aggressor
            side = row.get('side', '')
            if side == 'A' or side == 'Ask':
                record['ask_volume'] = record['volume']
            elif side == 'B' or side == 'Bid':
                record['bid_volume'] = record['volume']
            else:
                record['ask_volume'] = record['volume']

            records.append(record)

    elif schema in ("ohlcv-1m", "ohlcv-1s"):
        for idx, row in df.iterrows():
            ts = idx if isinstance(idx, pd.Timestamp) else pd.Timestamp(idx)
            records.append({
                'datetime': ts.to_pydatetime().replace(tzinfo=timezone.utc)
                           if ts.tzinfo is None else ts.to_pydatetime(),
                'open': float(row.get('open', 0)) / 1e9 if row.get('open', 0) > 100000 else float(row.get('open', 0)),
                'high': float(row.get('high', 0)) / 1e9 if row.get('high', 0) > 100000 else float(row.get('high', 0)),
                'low': float(row.get('low', 0)) / 1e9 if row.get('low', 0) > 100000 else float(row.get('low', 0)),
                'close': float(row.get('close', 0)) / 1e9 if row.get('close', 0) > 100000 else float(row.get('close', 0)),
                'volume': int(row.get('volume', 0)),
                'bid_volume': 0,
                'ask_volume': 0
            })

    return pd.DataFrame(records)


# ============================================================================
# SECTION 3: DATA SOURCE - YAHOO FINANCE (FREE, no signup)
# ============================================================================

def download_yahoo(symbol="NQ=F", period="7d", interval="1m", output_dir="./data"):
    """
    Download futures data from Yahoo Finance (FREE).

    Limitations:
      - 1-minute data: max 7 days
      - 5-minute data: max 60 days
      - 1-hour data: max 730 days
      - daily data: unlimited

    Note: Yahoo has NQ=F (E-mini) but NOT MNQ=F directly.
    NQ and MNQ move identically (same index), just different contract sizes.

    Args:
        symbol: "NQ=F" (E-mini NASDAQ) or "MNQ=F" (Micro, may not work)
        period: "7d", "60d", "1mo", "6mo", etc.
        interval: "1m", "5m", "15m", "1h", "1d"
        output_dir: Directory to save files

    Returns:
        pandas DataFrame with OHLCV data
    """
    try:
        import yfinance as yf
    except ImportError:
        print("❌ yfinance not installed. Run: pip install yfinance")
        return None

    print(f"\n{'='*60}")
    print(f"  YAHOO FINANCE DATA DOWNLOAD")
    print(f"  Symbol: {symbol}")
    print(f"  Period: {period} | Interval: {interval}")
    print(f"{'='*60}")

    os.makedirs(output_dir, exist_ok=True)

    print("\n📥 Downloading...")
    try:
        df = yf.download(tickers=symbol, period=period, interval=interval,
                         auto_adjust=True, progress=True)

        if df.empty:
            print("  ❌ No data returned. Try NQ=F instead of MNQ=F")
            return None

        # Handle multi-level columns from newer yfinance
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        print(f"  ✅ Downloaded {len(df)} bars")
        print(f"  Date range: {df.index.min()} → {df.index.max()}")

        # Standardize column names
        df = df.rename(columns={
            'Open': 'open', 'High': 'high', 'Low': 'low',
            'Close': 'close', 'Volume': 'volume'
        })

        # Add datetime column
        df['datetime'] = df.index
        if df['datetime'].dt.tz is None:
            df['datetime'] = df['datetime'].dt.tz_localize('UTC')
        else:
            df['datetime'] = df['datetime'].dt.tz_convert('UTC')

        # Add missing columns
        df['bid_volume'] = 0
        df['ask_volume'] = 0

        # Save CSV
        csv_path = os.path.join(output_dir, f"{symbol.replace('=', '')}_{interval}_{period}.csv")
        df.to_csv(csv_path)
        print(f"  📁 Saved CSV: {csv_path}")

        # Save SCID
        scid_path = os.path.join(output_dir, f"{symbol.replace('=', '')}_{interval}_{period}.scid")
        dataframe_to_scid(df.reset_index(drop=True), scid_path, is_tick_data=False)

        return df

    except Exception as e:
        print(f"  ❌ Download failed: {e}")
        import traceback
        traceback.print_exc()
        return None


def download_yahoo_extended(symbol="NQ=F", days=180, interval="5m", output_dir="./data"):
    """
    Download extended period by chunking requests.
    Yahoo allows max 60 days per request for 5-min data.

    This function downloads in chunks and concatenates.
    """
    print(f"\n{'='*60}")
    print(f"  YAHOO FINANCE EXTENDED DOWNLOAD")
    print(f"  Symbol: {symbol} | Days: {days} | Interval: {interval}")
    print(f"{'='*60}")

    try:
        import yfinance as yf
    except ImportError:
        print("❌ yfinance not installed. Run: pip install yfinance")
        return None

    os.makedirs(output_dir, exist_ok=True)

    # Determine max chunk size based on interval
    if interval == "1m":
        chunk_days = 7
    elif interval in ("2m", "5m"):
        chunk_days = 60
    elif interval in ("15m", "30m"):
        chunk_days = 60
    elif interval in ("1h", "60m"):
        chunk_days = 730
    else:
        chunk_days = days

    all_dfs = []
    end_date = datetime.now()
    start_date = end_date - timedelta(days=days)
    current_start = start_date

    chunk_num = 0
    while current_start < end_date:
        chunk_end = min(current_start + timedelta(days=chunk_days), end_date)
        chunk_num += 1

        print(f"\n  📦 Chunk {chunk_num}: {current_start.strftime('%Y-%m-%d')} → {chunk_end.strftime('%Y-%m-%d')}")

        try:
            df = yf.download(
                tickers=symbol,
                start=current_start.strftime('%Y-%m-%d'),
                end=chunk_end.strftime('%Y-%m-%d'),
                interval=interval,
                auto_adjust=True,
                progress=False
            )

            if not df.empty:
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                all_dfs.append(df)
                print(f"       ✅ {len(df)} bars")
            else:
                print(f"       ⚠️  No data for this period")
        except Exception as e:
            print(f"       ❌ Error: {e}")

        current_start = chunk_end

    if not all_dfs:
        print("\n  ❌ No data collected")
        return None

    combined = pd.concat(all_dfs)
    combined = combined[~combined.index.duplicated(keep='first')]
    combined.sort_index(inplace=True)

    # Standardize
    combined = combined.rename(columns={
        'Open': 'open', 'High': 'high', 'Low': 'low',
        'Close': 'close', 'Volume': 'volume'
    })
    combined['datetime'] = combined.index
    if combined['datetime'].dt.tz is None:
        combined['datetime'] = combined['datetime'].dt.tz_localize('UTC')
    else:
        combined['datetime'] = combined['datetime'].dt.tz_convert('UTC')
    combined['bid_volume'] = 0
    combined['ask_volume'] = 0

    print(f"\n  📊 Total: {len(combined)} bars")
    print(f"  Date range: {combined.index.min()} → {combined.index.max()}")

    # Save
    tag = f"{symbol.replace('=', '')}_{interval}_{days}d"
    csv_path = os.path.join(output_dir, f"{tag}.csv")
    combined.to_csv(csv_path)
    print(f"  📁 CSV: {csv_path}")

    scid_path = os.path.join(output_dir, f"{tag}.scid")
    dataframe_to_scid(combined.reset_index(drop=True), scid_path, is_tick_data=False)

    return combined


# ============================================================================
# SECTION 4: CSV IMPORT (any data source)
# ============================================================================

def import_csv(csv_path, output_dir="./data",
               datetime_col="datetime", datetime_format=None,
               open_col="open", high_col="high", low_col="low",
               close_col="close", volume_col="volume",
               bid_volume_col=None, ask_volume_col=None,
               is_tick_data=False):
    """
    Import any CSV file with OHLCV data and convert to SCID.

    Handles various CSV formats. Specify column names if they differ.
    """
    print(f"\n{'='*60}")
    print(f"  CSV IMPORT")
    print(f"  File: {csv_path}")
    print(f"{'='*60}")

    df = pd.read_csv(csv_path)
    print(f"  Columns found: {list(df.columns)}")
    print(f"  Rows: {len(df)}")

    # Parse datetime
    if datetime_col in df.columns:
        if datetime_format:
            df['datetime'] = pd.to_datetime(df[datetime_col], format=datetime_format, utc=True)
        else:
            df['datetime'] = pd.to_datetime(df[datetime_col], utc=True)
    else:
        # Try common alternatives
        for col in ['Date', 'Time', 'Timestamp', 'date', 'time', 'timestamp']:
            if col in df.columns:
                df['datetime'] = pd.to_datetime(df[col], utc=True)
                break

    # Map columns
    col_map = {
        open_col: 'open', high_col: 'high',
        low_col: 'low', close_col: 'close',
        volume_col: 'volume'
    }
    for src, dst in col_map.items():
        if src in df.columns and src != dst:
            df[dst] = df[src]

    # Bid/Ask volume
    if bid_volume_col and bid_volume_col in df.columns:
        df['bid_volume'] = df[bid_volume_col].fillna(0).astype(int)
    else:
        df['bid_volume'] = 0

    if ask_volume_col and ask_volume_col in df.columns:
        df['ask_volume'] = df[ask_volume_col].fillna(0).astype(int)
    else:
        df['ask_volume'] = 0

    # Sort by datetime
    df.sort_values('datetime', inplace=True)
    df.reset_index(drop=True, inplace=True)

    # Convert datetime to python datetime
    df['datetime'] = df['datetime'].apply(
        lambda x: x.to_pydatetime() if isinstance(x, pd.Timestamp) else x
    )

    print(f"  Date range: {df['datetime'].min()} → {df['datetime'].max()}")

    # Save SCID
    os.makedirs(output_dir, exist_ok=True)
    base_name = Path(csv_path).stem
    scid_path = os.path.join(output_dir, f"{base_name}.scid")
    dataframe_to_scid(df, scid_path, is_tick_data=is_tick_data)

    return df


# ============================================================================
# SECTION 5: RANGE BAR BUILDER
# ============================================================================

def build_range_bars(df, range_ticks=40, tick_size=MNQ_TICK_SIZE):
    """
    Build Range Bars from tick or minute-level data.

    Range bars complete when price moves range_ticks * tick_size in either direction.
    Each bar has exactly that range (High - Low = range_ticks * tick_size).

    Args:
        df: DataFrame with columns: datetime, close (and optionally open/high/low, volume, bid_volume, ask_volume)
        range_ticks: Number of ticks for bar range (e.g., 40)
        tick_size: Instrument tick size (MNQ = 0.25)

    Returns:
        DataFrame with Range Bars (datetime, open, high, low, close, volume, bid_volume, ask_volume)
    """
    range_size = range_ticks * tick_size
    print(f"\n{'='*60}")
    print(f"  BUILDING RANGE BARS")
    print(f"  Range: {range_ticks} ticks ({range_size} points)")
    print(f"  Input records: {len(df)}")
    print(f"{'='*60}")

    bars = []
    if len(df) == 0:
        return pd.DataFrame(bars)

    # Determine if we have tick data or OHLCV bars
    has_ohlc = all(c in df.columns for c in ['open', 'high', 'low'])
    is_tick = not has_ohlc or (has_ohlc and (df['open'] == 0).all())

    # Initialize price array
    if is_tick:
        prices = df['close'].to_numpy(dtype=float)
        dts = df['datetime'].to_numpy()
        vols = df['volume'].to_numpy(dtype=int) if 'volume' in df.columns else np.ones(len(df), dtype=int)
        bids = df['bid_volume'].to_numpy(dtype=int) if 'bid_volume' in df.columns else np.zeros(len(df), dtype=int)
        asks = df['ask_volume'].to_numpy(dtype=int) if 'ask_volume' in df.columns else np.zeros(len(df), dtype=int)
        src_map = np.arange(len(df))
    else:
        opens = df['open'].to_numpy(dtype=float)
        highs = df['high'].to_numpy(dtype=float)
        lows = df['low'].to_numpy(dtype=float)
        closes = df['close'].to_numpy(dtype=float)
        dts = df['datetime'].to_numpy()
        vols = df['volume'].to_numpy(dtype=int) if 'volume' in df.columns else np.zeros(len(df), dtype=int)
        bids = df['bid_volume'].to_numpy(dtype=int) if 'bid_volume' in df.columns else np.zeros(len(df), dtype=int)
        asks = df['ask_volume'].to_numpy(dtype=int) if 'ask_volume' in df.columns else np.zeros(len(df), dtype=int)

        n_rows = len(df)
        prices = np.empty(n_rows * 4, dtype=float)
        src_map = np.repeat(np.arange(n_rows), 4)

        up_mask = closes >= opens
        for idx in range(n_rows):
            o, h, l, c = opens[idx], highs[idx], lows[idx], closes[idx]
            base_p = idx * 4
            if up_mask[idx]:
                prices[base_p] = o
                prices[base_p+1] = l
                prices[base_p+2] = h
                prices[base_p+3] = c
            else:
                prices[base_p] = o
                prices[base_p+1] = h
                prices[base_p+2] = l
                prices[base_p+3] = c

    bar_open = prices[0]
    bar_high = prices[0]
    bar_low = prices[0]
    bar_volume = 0
    bar_bid_vol = 0
    bar_ask_vol = 0

    for i, price in enumerate(prices):
        s_idx = src_map[i]
        if is_tick:
            bar_volume += vols[s_idx]
            bar_bid_vol += bids[s_idx]
            bar_ask_vol += asks[s_idx]
        elif i % 4 == 0:
            bar_volume += vols[s_idx]
            bar_bid_vol += bids[s_idx]
            bar_ask_vol += asks[s_idx]

        if price > bar_high:
            bar_high = price
        if price < bar_low:
            bar_low = price

        # Check if range bar is complete
        if bar_high - bar_low >= range_size:
            bar_close = price
            bar_dt = dts[min(s_idx, len(dts)-1)]

            bars.append({
                'datetime': bar_dt,
                'open': bar_open,
                'high': bar_high,
                'low': bar_low,
                'close': bar_close,
                'volume': bar_volume,
                'bid_volume': bar_bid_vol,
                'ask_volume': bar_ask_vol,
                'num_trades': bar_volume
            })

            # Start new bar from close of previous
            bar_open = bar_close
            bar_high = bar_close
            bar_low = bar_close
            bar_volume = 0
            bar_bid_vol = 0
            bar_ask_vol = 0

    result = pd.DataFrame(bars)
    print(f"  ✅ Built {len(result)} range bars")
    if len(result) > 0:
        print(f"  Date range: {result['datetime'].min()} → {result['datetime'].max()}")
        avg_range = (result['high'] - result['low']).mean()
        print(f"  Avg bar range: {avg_range:.2f} points ({avg_range/tick_size:.0f} ticks)")
    return result


# ============================================================================
# SECTION 6: BASIC WALL-DETECTION BACKTESTER
# ============================================================================

def find_walls(df, lookback_bars=30, touch_count=2, tolerance_ticks=1,
               tick_size=MNQ_TICK_SIZE, break_buffer_ticks=24):
    """
    Replicate the ACSIL wall detection logic in Python with fast NumPy vectorization.
    Returns resistance and support levels for each bar.
    """
    n = len(df)
    walls = []

    tolerance = tolerance_ticks * tick_size
    break_buffer = break_buffer_ticks * tick_size

    highs = df['high'].to_numpy(dtype=float)
    lows = df['low'].to_numpy(dtype=float)
    closes = df['close'].to_numpy(dtype=float)

    for i in range(lookback_bars, n):
        best_res_level = 0.0
        best_res_touches = 0
        best_sup_level = 0.0
        best_sup_touches = 0

        start = max(0, i - lookback_bars)
        w_highs = highs[start:i+1]
        w_lows = lows[start:i+1]
        w_closes = closes[start:i+1]

        for base_idx in range(len(w_highs)):
            candidate_high = w_highs[base_idx]
            candidate_low = w_lows[base_idx]

            # Resistance check
            res_diff = np.abs(w_highs - candidate_high)
            res_touches = int(np.count_nonzero(res_diff <= tolerance))
            res_broken = bool(np.any(w_closes > (candidate_high + break_buffer)))

            if not res_broken and res_touches >= touch_count and res_touches > best_res_touches:
                best_res_touches = res_touches
                best_res_level = candidate_high

            # Support check
            sup_diff = np.abs(w_lows - candidate_low)
            sup_touches = int(np.count_nonzero(sup_diff <= tolerance))
            sup_broken = bool(np.any(w_closes < (candidate_low - break_buffer)))

            if not sup_broken and sup_touches >= touch_count and sup_touches > best_sup_touches:
                best_sup_touches = sup_touches
                best_sup_level = candidate_low

        walls.append({
            'bar_index': i,
            'resistance': best_res_level if best_res_touches >= touch_count else 0.0,
            'res_touches': best_res_touches,
            'support': best_sup_level if best_sup_touches >= touch_count else 0.0,
            'sup_touches': best_sup_touches
        })

    return pd.DataFrame(walls)


def run_basic_backtest(df, wall_tolerance_ticks=1, stop_range_multiple=2.5,
                       entry_zone_ticks=24, entry_offset_ticks=8,
                       min_range_width_ticks=160, breakout_confirm_bars=2,
                       tick_size=MNQ_TICK_SIZE, tick_value=MNQ_TICK_VALUE,
                       lookback_bars=30, touch_count=2,
                       break_buffer_ticks=24, walls=None, verbose=True):
    """
    Basic wall-detection backtest replicating core ACSIL strategy logic.

    This is a SIMPLIFIED version - it tests the core concept without all
    53 parameters. Good for initial validation.

    Returns:
        Dictionary with backtest results and trade list
    """
    if verbose:
        print(f"\n{'='*60}")
        print(f"  BASIC WALL-DETECTION BACKTEST")
        print(f"  Bars: {len(df)}")
        print(f"  Wall Tolerance: {wall_tolerance_ticks} ticks")
        print(f"  Stop: {stop_range_multiple}x Range")
        print(f"  Entry Zone: {entry_zone_ticks} ticks")
        print(f"{'='*60}")

    if len(df) < lookback_bars + 10:
        if verbose:
            print("  ❌ Not enough data for backtest")
        return None

    # Calculate average range bar size
    avg_range_ticks = ((df['high'] - df['low']) / tick_size).rolling(20).mean()

    # Find walls if not provided
    if walls is None:
        if verbose:
            print("\n  🔍 Finding walls...")
        walls = find_walls(df, lookback_bars=lookback_bars, touch_count=touch_count,
                           tolerance_ticks=wall_tolerance_ticks,
                           tick_size=tick_size, break_buffer_ticks=break_buffer_ticks)

    trades = []
    in_long = False
    in_short = False
    entry_price = 0.0
    stop_level = 0.0
    entry_bar = 0

    bar_indices = walls['bar_index'].to_numpy(dtype=int)
    resistances = walls['resistance'].to_numpy(dtype=float)
    supports = walls['support'].to_numpy(dtype=float)

    closes = df['close'].to_numpy(dtype=float)
    highs = df['high'].to_numpy(dtype=float)
    lows = df['low'].to_numpy(dtype=float)
    dts = df['datetime'].to_numpy()
    avg_ranges = avg_range_ticks.to_numpy(dtype=float)

    n_walls = len(walls)

    for i in range(n_walls):
        bar_idx = bar_indices[i]
        close = closes[bar_idx]
        high = highs[bar_idx]
        low = lows[bar_idx]
        dt = dts[bar_idx]

        res = resistances[i]
        sup = supports[i]
        have_res = res > 0.0
        have_sup = sup > 0.0

        cur_avg = avg_ranges[bar_idx] if bar_idx < len(avg_ranges) else 40.0
        if np.isnan(cur_avg) or cur_avg <= 0:
            cur_avg = 40.0
        stop_ticks = cur_avg * stop_range_multiple

        # ---------- EXIT LOGIC ----------
        if in_short:
            # Trailing stop check
            if high >= stop_level:
                pnl_ticks = (entry_price - stop_level) / tick_size
                trades.append({
                    'entry_bar': entry_bar, 'exit_bar': bar_idx,
                    'direction': 'Short', 'entry_price': entry_price,
                    'exit_price': stop_level, 'exit_reason': 'TrailingStop',
                    'pnl_ticks': pnl_ticks, 'pnl_usd': pnl_ticks * tick_value,
                    'datetime': dt
                })
                in_short = False

            # Wall broken check
            elif have_res and close > res:
                pnl_ticks = (entry_price - close) / tick_size
                trades.append({
                    'entry_bar': entry_bar, 'exit_bar': bar_idx,
                    'direction': 'Short', 'entry_price': entry_price,
                    'exit_price': close, 'exit_reason': 'WallBroken',
                    'pnl_ticks': pnl_ticks, 'pnl_usd': pnl_ticks * tick_value,
                    'datetime': dt
                })
                in_short = False

            # Take profit at support
            elif have_sup and low <= sup + entry_offset_ticks * tick_size:
                exit_p = sup + entry_offset_ticks * tick_size
                pnl_ticks = (entry_price - exit_p) / tick_size
                trades.append({
                    'entry_bar': entry_bar, 'exit_bar': bar_idx,
                    'direction': 'Short', 'entry_price': entry_price,
                    'exit_price': exit_p, 'exit_reason': 'TakeProfit',
                    'pnl_ticks': pnl_ticks, 'pnl_usd': pnl_ticks * tick_value,
                    'datetime': dt
                })
                in_short = False

        elif in_long:
            # Trailing stop check
            if low <= stop_level:
                pnl_ticks = (stop_level - entry_price) / tick_size
                trades.append({
                    'entry_bar': entry_bar, 'exit_bar': bar_idx,
                    'direction': 'Long', 'entry_price': entry_price,
                    'exit_price': stop_level, 'exit_reason': 'TrailingStop',
                    'pnl_ticks': pnl_ticks, 'pnl_usd': pnl_ticks * tick_value,
                    'datetime': dt
                })
                in_long = False

            # Wall broken check
            elif have_sup and close < sup:
                pnl_ticks = (close - entry_price) / tick_size
                trades.append({
                    'entry_bar': entry_bar, 'exit_bar': bar_idx,
                    'direction': 'Long', 'entry_price': entry_price,
                    'exit_price': close, 'exit_reason': 'WallBroken',
                    'pnl_ticks': pnl_ticks, 'pnl_usd': pnl_ticks * tick_value,
                    'datetime': dt
                })
                in_long = False

            # Take profit at resistance
            elif have_res and high >= res - entry_offset_ticks * tick_size:
                exit_p = res - entry_offset_ticks * tick_size
                pnl_ticks = (exit_p - entry_price) / tick_size
                trades.append({
                    'entry_bar': entry_bar, 'exit_bar': bar_idx,
                    'direction': 'Long', 'entry_price': entry_price,
                    'exit_price': exit_p, 'exit_reason': 'TakeProfit',
                    'pnl_ticks': pnl_ticks, 'pnl_usd': pnl_ticks * tick_value,
                    'datetime': dt
                })
                in_long = False

        # ---------- ENTRY LOGIC (simplified - no delta confirmation) ----------
        if not in_long and not in_short:
            # Short entry near resistance
            if have_res and have_sup:
                range_width = (res - sup) / tick_size
                dist_to_res = abs(close - res) / tick_size

                if range_width >= min_range_width_ticks and dist_to_res <= entry_zone_ticks:
                    entry_price = res - entry_offset_ticks * tick_size
                    stop_level = entry_price + stop_ticks * tick_size
                    in_short = True
                    entry_bar = bar_idx

            # Long entry near support
            if not in_short and have_sup and have_res:
                range_width = (res - sup) / tick_size
                dist_to_sup = abs(close - sup) / tick_size

                if range_width >= min_range_width_ticks and dist_to_sup <= entry_zone_ticks:
                    entry_price = sup + entry_offset_ticks * tick_size
                    stop_level = entry_price - stop_ticks * tick_size
                    in_long = True
                    entry_bar = bar_idx

    # ---------- RESULTS ----------
    trades_df = pd.DataFrame(trades)

    if len(trades_df) == 0:
        if verbose:
            print("\n  ⚠️  No trades generated. Try adjusting parameters.")
        return {'trades': trades_df, 'summary': {}}

    winners = trades_df[trades_df['pnl_ticks'] > 0]
    losers = trades_df[trades_df['pnl_ticks'] <= 0]

    summary = {
        'total_trades': len(trades_df),
        'winners': len(winners),
        'losers': len(losers),
        'win_rate': len(winners) / len(trades_df) * 100 if len(trades_df) > 0 else 0,
        'total_pnl_ticks': trades_df['pnl_ticks'].sum(),
        'total_pnl_usd': trades_df['pnl_usd'].sum(),
        'avg_win_ticks': winners['pnl_ticks'].mean() if len(winners) > 0 else 0,
        'avg_loss_ticks': losers['pnl_ticks'].mean() if len(losers) > 0 else 0,
        'largest_win': trades_df['pnl_ticks'].max(),
        'largest_loss': trades_df['pnl_ticks'].min(),
        'profit_factor': abs(winners['pnl_ticks'].sum() / losers['pnl_ticks'].sum())
                         if len(losers) > 0 and losers['pnl_ticks'].sum() != 0 else float('inf'),
        'avg_win_loss_ratio': abs(winners['pnl_ticks'].mean() / losers['pnl_ticks'].mean())
                              if len(losers) > 0 and losers['pnl_ticks'].mean() != 0 else float('inf'),
    }

    # Max drawdown
    cumulative = trades_df['pnl_usd'].cumsum()
    running_max = cumulative.cummax()
    drawdown = cumulative - running_max
    summary['max_drawdown_usd'] = drawdown.min()

    if verbose:
        print(f"\n  {'─'*50}")
        print(f"  📊 BACKTEST RESULTS")
        print(f"  {'─'*50}")
        print(f"  Total Trades:    {summary['total_trades']}")
        print(f"  Winners:         {summary['winners']} ({summary['win_rate']:.1f}%)")
        print(f"  Losers:          {summary['losers']}")
        print(f"  Profit Factor:   {summary['profit_factor']:.2f}")
        print(f"  Win/Loss Ratio:  {summary['avg_win_loss_ratio']:.2f}")
        print(f"  Total PnL:       {summary['total_pnl_ticks']:.0f} ticks (${summary['total_pnl_usd']:.2f})")
        print(f"  Avg Winner:      {summary['avg_win_ticks']:.1f} ticks")
        print(f"  Avg Loser:       {summary['avg_loss_ticks']:.1f} ticks")
        print(f"  Largest Win:     {summary['largest_win']:.1f} ticks")
        print(f"  Largest Loss:    {summary['largest_loss']:.1f} ticks")
        print(f"  Max Drawdown:    ${summary['max_drawdown_usd']:.2f}")
        print(f"  {'─'*50}")

        # Exit reason breakdown
        print(f"\n  Exit Reasons:")
        for reason in trades_df['exit_reason'].unique():
            subset = trades_df[trades_df['exit_reason'] == reason]
            pnl = subset['pnl_ticks'].sum()
            print(f"    {reason:15s}: {len(subset):3d} trades, {pnl:+.0f} ticks")

    return {'trades': trades_df, 'summary': summary}


# ============================================================================
# SECTION 7: PARAMETER SWEEP
# ============================================================================

def run_parameter_sweep(df, output_dir="./data"):
    """
    Run backtests across key parameter combinations.
    Focus on the 4 most impactful parameters.
    """
    print(f"\n{'='*60}")
    print(f"  PARAMETER SWEEP")
    print(f"{'='*60}")

    # Parameter ranges to test
    wall_tolerances = [1, 2, 4, 8]
    stop_multiples = [1.5, 2.0, 2.5, 3.0]
    entry_zones = [16, 24, 32]
    min_ranges = [120, 160, 200]

    results = []
    total = len(wall_tolerances) * len(stop_multiples) * len(entry_zones) * len(min_ranges)
    count = 0

    print("  Precomputing wall matrices for different tolerances...")
    wall_cache = {}
    for wt in wall_tolerances:
        print(f"    Building walls for tolerance={wt} ticks...")
        wall_cache[wt] = find_walls(df, tolerance_ticks=wt)

    print(f"\n  Running {total} strategy parameter permutations...")
    for wt in wall_tolerances:
        w_df = wall_cache[wt]
        for sm in stop_multiples:
            for ez in entry_zones:
                for mr in min_ranges:
                    count += 1
                    if count % 20 == 0 or count == total:
                        print(f"    Progress: {count}/{total} ({count/total*100:.0f}%)...")

                    result = run_basic_backtest(
                        df, wall_tolerance_ticks=wt,
                        stop_range_multiple=sm,
                        entry_zone_ticks=ez,
                        min_range_width_ticks=mr,
                        walls=w_df,
                        verbose=False
                    )

                    if result and result['summary']:
                        s = result['summary']
                        results.append({
                            'wall_tolerance': wt,
                            'stop_multiple': sm,
                            'entry_zone': ez,
                            'min_range': mr,
                            'total_trades': s['total_trades'],
                            'win_rate': s['win_rate'],
                            'profit_factor': s['profit_factor'],
                            'total_pnl_ticks': s['total_pnl_ticks'],
                            'total_pnl_usd': s['total_pnl_usd'],
                            'max_drawdown': s['max_drawdown_usd'],
                            'avg_win_ticks': s['avg_win_ticks'],
                            'avg_loss_ticks': s['avg_loss_ticks']
                        })

    results_df = pd.DataFrame(results)
    if len(results_df) > 0:
        results_df.sort_values('total_pnl_ticks', ascending=False, inplace=True)

        csv_path = os.path.join(output_dir, "parameter_sweep_results.csv")
        results_df.to_csv(csv_path, index=False)

        print(f"\n  📊 TOP 10 PARAMETER COMBINATIONS:")
        print(f"  {'─'*80}")
        for _, row in results_df.head(10).iterrows():
            print(f"  WT={row['wall_tolerance']:1.0f} SM={row['stop_multiple']:.1f} "
                  f"EZ={row['entry_zone']:2.0f} MR={row['min_range']:3.0f} → "
                  f"PnL={row['total_pnl_ticks']:+6.0f}t "
                  f"WR={row['win_rate']:4.1f}% "
                  f"PF={row['profit_factor']:5.2f} "
                  f"Trades={row['total_trades']:3.0f}")

        print(f"\n  📁 Full results: {csv_path}")

    return results_df


# ============================================================================
# SECTION 8: CLI INTERFACE
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="MNQ Data Acquisition & Backtesting Toolkit",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Download 7 days of 1-min NQ data from Yahoo (FREE)
  python mnq_data_toolkit.py yahoo --symbol NQ=F --period 7d --interval 1m

  # Download extended 6 months of 5-min data from Yahoo (FREE)
  python mnq_data_toolkit.py yahoo-ext --symbol NQ=F --days 180 --interval 5m

  # Download tick data from Databento ($125 FREE credits)
  python mnq_data_toolkit.py databento --api-key YOUR_KEY --start 2026-06-01 --end 2026-09-01

  # Import your own CSV and convert to SCID
  python mnq_data_toolkit.py import-csv --file data.csv

  # Build range bars from downloaded data
  python mnq_data_toolkit.py range-bars --file data/NQF_1m_7d.csv --range 40

  # Run backtest on range bars
  python mnq_data_toolkit.py backtest --file data/range_bars.csv --wall-tolerance 1

  # Run parameter sweep
  python mnq_data_toolkit.py sweep --file data/range_bars.csv
        """
    )

    subparsers = parser.add_subparsers(dest="command")

    # Yahoo Finance
    p_yahoo = subparsers.add_parser("yahoo", help="Download from Yahoo Finance (FREE)")
    p_yahoo.add_argument("--symbol", default="NQ=F", help="Symbol (default: NQ=F)")
    p_yahoo.add_argument("--period", default="7d", help="Period (default: 7d)")
    p_yahoo.add_argument("--interval", default="1m", help="Interval (default: 1m)")
    p_yahoo.add_argument("--output", default="./data", help="Output directory")

    # Yahoo Extended
    p_yext = subparsers.add_parser("yahoo-ext", help="Download extended period from Yahoo")
    p_yext.add_argument("--symbol", default="NQ=F", help="Symbol")
    p_yext.add_argument("--days", type=int, default=180, help="Days of history")
    p_yext.add_argument("--interval", default="5m", help="Interval")
    p_yext.add_argument("--output", default="./data", help="Output directory")

    # Databento
    p_db = subparsers.add_parser("databento", help="Download from Databento ($125 free credits)")
    p_db.add_argument("--api-key", required=True, help="Databento API key")
    p_db.add_argument("--start", required=True, help="Start date YYYY-MM-DD")
    p_db.add_argument("--end", required=True, help="End date YYYY-MM-DD")
    p_db.add_argument("--schema", default="trades", help="Data schema")
    p_db.add_argument("--symbol", default="MNQ.FUT", help="Symbol")
    p_db.add_argument("--output", default="./data", help="Output directory")

    # CSV Import
    p_csv = subparsers.add_parser("import-csv", help="Import CSV and convert to SCID")
    p_csv.add_argument("--file", required=True, help="CSV file path")
    p_csv.add_argument("--tick-data", action="store_true", help="CSV contains tick data")
    p_csv.add_argument("--output", default="./data", help="Output directory")

    # Range Bars
    p_rb = subparsers.add_parser("range-bars", help="Build range bars from data")
    p_rb.add_argument("--file", required=True, help="CSV file with OHLCV data")
    p_rb.add_argument("--range", type=int, default=40, help="Range in ticks (default: 40)")
    p_rb.add_argument("--output", default="./data", help="Output directory")

    # Backtest
    p_bt = subparsers.add_parser("backtest", help="Run basic wall-detection backtest")
    p_bt.add_argument("--file", required=True, help="CSV file with range bar data")
    p_bt.add_argument("--wall-tolerance", type=int, default=1, help="Wall tolerance ticks")
    p_bt.add_argument("--stop-multiple", type=float, default=2.5, help="Stop range multiple")
    p_bt.add_argument("--entry-zone", type=int, default=24, help="Entry zone ticks")
    p_bt.add_argument("--min-range", type=int, default=160, help="Min range width ticks")
    p_bt.add_argument("--output", default="./data", help="Output directory")

    # Parameter Sweep
    p_sw = subparsers.add_parser("sweep", help="Run parameter sweep optimization")
    p_sw.add_argument("--file", required=True, help="CSV file with range bar data")
    p_sw.add_argument("--output", default="./data", help="Output directory")

    args = parser.parse_args()

    if args.command == "yahoo":
        download_yahoo(args.symbol, args.period, args.interval, args.output)

    elif args.command == "yahoo-ext":
        download_yahoo_extended(args.symbol, args.days, args.interval, args.output)

    elif args.command == "databento":
        download_databento(args.api_key, args.start, args.end, args.output,
                           args.schema, args.symbol)

    elif args.command == "import-csv":
        import_csv(args.file, args.output, is_tick_data=args.tick_data)

    elif args.command == "range-bars":
        df = pd.read_csv(args.file, parse_dates=['datetime'])
        if 'datetime' not in df.columns:
            # Try index as datetime
            df = pd.read_csv(args.file, index_col=0, parse_dates=True)
            df['datetime'] = df.index

        range_bars = build_range_bars(df, range_ticks=args.range)
        if len(range_bars) > 0:
            rb_path = os.path.join(args.output, f"range_bars_{args.range}t.csv")
            range_bars.to_csv(rb_path, index=False)
            print(f"\n  📁 Range bars saved: {rb_path}")

            # Also save as SCID
            scid_path = os.path.join(args.output, f"range_bars_{args.range}t.scid")
            dataframe_to_scid(range_bars, scid_path, is_tick_data=False)

    elif args.command == "backtest":
        df = pd.read_csv(args.file, parse_dates=['datetime'])
        result = run_basic_backtest(
            df, wall_tolerance_ticks=args.wall_tolerance,
            stop_range_multiple=args.stop_multiple,
            entry_zone_ticks=args.entry_zone,
            min_range_width_ticks=args.min_range
        )
        if result and len(result['trades']) > 0:
            trades_path = os.path.join(args.output, "backtest_trades.csv")
            result['trades'].to_csv(trades_path, index=False)
            print(f"\n  📁 Trades saved: {trades_path}")

    elif args.command == "sweep":
        df = pd.read_csv(args.file, parse_dates=['datetime'])
        run_parameter_sweep(df, args.output)

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
