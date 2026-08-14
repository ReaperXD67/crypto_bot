<div align="center">

![Bitcoin Hybrid Research Bot — animated project overview](./docs/assets/readme/crypto-bot-hero.svg)

</div>

[![Python](https://img.shields.io/badge/Python-3.x-3776ab?logo=python&logoColor=white)](./main_bot.py)
[![scikit-learn](https://img.shields.io/badge/model-scikit--learn-f7931e?logo=scikitlearn&logoColor=white)](./train_model.py)
[![CCXT](https://img.shields.io/badge/market_data-CCXT-2f66ff)](./data_loader.py)
[![Status](https://img.shields.io/badge/status-research_only-c0392b)](#risk-and-claims)

**An experimental pipeline for turning market candles into features, model probabilities, and risk-bounded trade decisions.**

This repository separates data loading, 24-hour feature engineering, model training/optimization, position sizing, and bot orchestration so each assumption can be inspected independently.

## Pipeline

```mermaid
flowchart LR
  EX["Exchange candles"] --> LOAD["data_loader.py"]
  LOAD --> FEAT["feature_engineer_24h.py"]
  FEAT --> TRAIN["train_model.py"]
  TRAIN --> OPT["optimize_model.py"]
  OPT --> SIGNAL["main_bot.py"]
  SIGNAL --> RISK["risk_manager.py"]
```

The feature layer includes volatility and momentum signals such as RSI, ATR, and Bollinger-band behavior. Tree-based classifiers produce a directional probability; the risk layer applies confidence and position-sizing rules before a decision can become an order candidate.

## Repository map

| File | Purpose |
|---|---|
| `data_loader.py` | Market-data acquisition and normalization |
| `feature_engineer_24h.py` | Rolling technical features |
| `train_model.py` | Baseline model training |
| `optimize_model.py` | Model/parameter experiments |
| `risk_manager.py` | Risk/reward and position sizing |
| `main_bot.py` | End-to-end orchestration |

## Run as a research project

Create an isolated Python environment, install the imports used by the modules, and configure exchange credentials only through environment variables. Start with data loading and offline training; inspect every signal before enabling any exchange action.

## Risk and claims

> [!CAUTION]
> This is educational software, not financial advice. Backtest figures in source artifacts are not independently verified, do not include every fee/slippage/market-impact regime, and do not predict future returns. Keep execution disabled or on an exchange sandbox until you have added walk-forward validation, leakage checks, position limits, kill switches, and durable audit logs.

The earlier README described the bot as “institutional-grade” and highlighted a large simulated ROI. Those labels have been removed because the repository does not contain the operational evidence needed to support them.
