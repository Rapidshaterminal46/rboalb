> 🚀 **free trading signals — daily picks** — [start here](https://194-242-56-10.sslip.io/m/gh)

# 🚀 SierraChart-Algo-Bot

### Institutional-Grade Algorithmic Backtesting, SCID Binary Converter & Parameter Optimization Engine for Micro E-mini NASDAQ (MNQ)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Sierra Chart](https://img.shields.io/badge/Sierra_Chart-SCID_Compatible-green.svg)](https://www.sierrachart.com/)
[![License](https://img.shields.io/badge/License-MIT-purple.svg)](LICENSE)

---

## 📌 Overview

**SierraChart-Algo-Bot** is a complete quantitative trading stack that connects external historical market feeds, Sierra Chart binary formats (`.scid`), and advanced automated order flow strategies.

Built specifically for CME Micro E-mini NASDAQ (`MNQ`) and E-mini NASDAQ (`NQ`) futures, the toolkit covers the entire workflow — from automated data collection and bit-level SCID generation to fast vectorized backtesting and multi-parameter optimization.

```
┌───────────────────────────┐      ┌───────────────────────────┐      ┌───────────────────────────┐
│   Data Acquisition Engine │ ───► │  Range Bar & SCID Writer  │ ───► │   Vectorized Backtester   │
│  (Yahoo / Databento API)  │      │  (40-Tick & Binary Replay)│      │  (Wall Detection Engine)  │
└───────────────────────────┘      └───────────────────────────┘      └─────────────┬─────────────┘
                                                                                    │
                                                                      ┌─────────────▼─────────────┐
                                                                      │ 144-Run Sweep Optimizer   │
                                                                      │ (Grid Search Analytics)   │
                                                                      └───────────────────────────┘
```

---

## ⚡ Key Features

1. **Multi-Source Historical Data Pipeline**:
   - Automatically pulls data from **Yahoo Finance** (1-minute and 5-minute continuous feeds).
   - Connects to **Databento** for CME tick-level Trade & Quote data.
   - Includes a generic CSV parser for custom proprietary market data.

2. **Native Sierra Chart `.scid` Binary Generator**:
   - A custom bit-level binary writer that follows Sierra Chart specifications exactly.
   - Converts standard UTC timestamps to Sierra Chart's internal epoch (`SCDateTimeMS`, which starts December 30, 1899).
   - Lets you drag and drop files directly into Chart Replay inside Sierra Chart for seamless testing.

3. **40-Tick Range Bar Reconstruction**:
   - Rebuilds exact tick/range bar series from raw minute or tick data.
   - Preserves volume, bid volume, and ask volume distributions.

4. **NumPy-Vectorized Wall Detection Strategy**:
   - Quickly identifies structural support/resistance walls.
   - Tests mean-reversion boundary rejections, absorption behavior, and trailing bracket stop exits in milliseconds.

5. **Multi-Dimensional Parameter Sweep (Grid Search)**:
   - Evaluates hundreds of parameter combinations across Wall Tolerance, Stop Distance, Entry Zone, and Minimum Range Width in seconds.

---

## 📊 Performance & Optimization Study (MNQ 40-Tick Range Bars)

Tested on **16,682 continuous 40-Tick Range Bars** (July 12 – September 04, 2026 / 24-Hour CME Session):

### Baseline vs. Optimized Setup (144-Run Sweep)

| Metric | Baseline (WT=1, SM=2.5, EZ=24) | Optimized Preset (WT=8, SM=2.0, EZ=32) | Improvement |
|:---|:---:|:---:|:---:|
| **Profit Factor** | **1.35** | **1.43** | **+5.9%** |
| **Win / Loss Ratio** | **3.12x** | **3.25x** | Higher Asymmetry |
| **Total Trades** | 971 | 1,123 | +152 high-prob setups |
| **Net PnL (Ticks)** | **+25,624 ticks** | **+32,822 ticks** | **+28.1% gain (+7,198 ticks)** |
| **Net PnL (USD)** | **+$12,812.25** | **+$16,411.00** | **+$3,598.75** |
| **Max Drawdown** | -$2,125.31 | -$1,980.50 | Lower drawdown risk |

---

## 🛠️ Installation & Setup

### Prerequisites
- Python 3.10+
- Git

### Installation
```bash
# Clone repository
git clone https://github.com/MuhammadHassanC/SierraChart-Algo-Bot.git
cd SierraChart-Algo-Bot

# Install dependencies
pip install -r requirements.txt
```

---

## 🚀 Quickstart Guide

### 1. Download Historical Data (Free)
```bash
# 7-day 1-minute intraday NQ futures data
python mnq_data_toolkit.py yahoo --symbol NQ=F --period 7d --interval 1m

# Extended 60-day 5-minute data
python mnq_data_toolkit.py yahoo-ext --symbol NQ=F --days 60 --interval 5m
```

### 2. Build 40-Tick Range Bars & Sierra Chart `.scid`
```bash
python mnq_data_toolkit.py range-bars --file ./data/NQF_1m_7d.csv --range 40
```
*Outputs `range_bars_40t.csv` and `range_bars_40t.scid` ready for Sierra Chart Replay.*

### 3. Run Strategy Backtest
```bash
python mnq_data_toolkit.py backtest --file ./data/range_bars_40t.csv --wall-tolerance 8 --stop-multiple 2.0
```

### 4. Run Full 144-Permutation Optimization Sweep
```bash
python mnq_data_toolkit.py sweep --file ./data/range_bars_40t.csv
```

---

## 📁 Repository Structure

```
SierraChart-Algo-Bot/
├── data/
│   └── parameter_sweep_results.csv   # 144-combination optimization database
├── mnq_data_toolkit.py               # Main CLI Toolkit (Data, SCID, Backtest, Sweep)
├── MNQ27_TestFix_PLN.txt             # ACSIL / C++ Strategy Reference Template
├── requirements.txt                  # Python dependencies
├── .gitignore                        # Security & binary exclusion rules
└── README.md                         # Project documentation
```

---

## 🛡️ License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

*Disclaimer: Algorithmic trading and futures trading involve substantial risk of loss and are not suitable for every investor. Historical performance is not indicative of future results.*


---

### 📡 Daily signals

- free trading signals — daily picks → https://194-242-56-10.sslip.io/m/gh
- [Get the picks →](https://194-242-56-10.sslip.io/m/gh)
