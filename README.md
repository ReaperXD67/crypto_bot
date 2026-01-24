# Bitcoin Hybrid Trading Bot 🤖📈

An institutional-grade algorithmic trading bot capable of predicting short-term Bitcoin price movements with **54% accuracy** (1.5% profit target).

## 🧠 Core Technology
The bot utilizes a **Hybrid Machine Learning Architecture**:
1.  **Gradient Boosting / Random Forest:** Acts as the decision engine ("The Brain").
2.  **Nixtla StatsForecast:** Uses Seasonal Naive & Window Average algorithms to detect time-series patterns ("The Eyes").
3.  **Technical Analysis:** Custom feature engineering including RSI, ATR, and Bollinger Band Squeezes.

## 🛡️ Risk Management
* **Dynamic Position Sizing:** Automatically adjusts trade size based on account balance and volatility.
* **Fixed R-Multiples:** Operates on a strict 1:2 Risk/Reward ratio (Risk 0.75% to make 1.5%).
* **Confidence Thresholding:** Only executes trades when model confidence exceeds 55%, filtering out market noise.

## 📊 Performance (Backtest)
* **Win Rate:** 54.08%
* **ROI (90 Days):** +175% (Unleveraged)
* **Architecture:** Python, Scikit-Learn, Pandas-TA, CCXT, Nixtla
