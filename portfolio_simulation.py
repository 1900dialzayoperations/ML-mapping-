#!/usr/bin/env python3
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Load data
returns = pd.read_csv('data/qatar_returns.csv', index_col=0, parse_dates=True)
selected = returns[['QNBK.QA', 'IQCD.QA', 'QIBK.QA', 'MRDS.QA', 'ORDS.QA']].dropna()

# Your optimized weights
weights = [0.1998, 0.2028, 0.1999, 0.1852, 0.2123]
portfolio_returns = selected.dot(weights)

# Calculate performance
cumulative = (1 + portfolio_returns).cumprod()
cumulative_max = cumulative.expanding().max()
drawdown = (cumulative - cumulative_max) / cumulative_max

print("=" * 60)
print("QATAR RISK PARITY PORTFOLIO - DETAILED ANALYSIS")
print("=" * 60)
print(f"💰 Final Value from $1: ${cumulative.iloc[-1]:.2f}")
print(f"📈 Total Return: {(cumulative.iloc[-1] - 1) * 100:.1f}%")
print(f"📅 Trading Days: {len(cumulative)}")
print(f"📊 Annualized Return: {((cumulative.iloc[-1])**(252/len(cumulative)) - 1) * 100:.1f}%")
print(f"⚠️  Max Drawdown: {drawdown.min() * 100:.1f}%")
print(f"📉 Volatility (Annual): {portfolio_returns.std() * np.sqrt(252) * 100:.1f}%")
print(f"🎯 Sharpe Ratio: {(portfolio_returns.mean() / portfolio_returns.std()) * np.sqrt(252):.3f}")

# Create enhanced chart
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))

# Cumulative returns
ax1.plot(cumulative.index, cumulative, linewidth=2.5, color='#006838', label='Portfolio')
ax1.fill_between(cumulative.index, cumulative, 1, where=(cumulative >= 1), 
                 alpha=0.3, color='green', label='Profit')
ax1.fill_between(cumulative.index, cumulative, 1, where=(cumulative < 1), 
                 alpha=0.3, color='red', label='Loss')
ax1.axhline(y=1, color='black', linestyle='--', alpha=0.5)
ax1.set_title('Qatar Risk Parity Portfolio: 176.6% Total Return', fontsize=16, fontweight='bold')
ax1.set_ylabel('Portfolio Value ($)', fontsize=12)
ax1.legend()
ax1.grid(True, alpha=0.3)

# Drawdown chart
ax2.fill_between(drawdown.index, 0, drawdown * 100, color='red', alpha=0.7)
ax2.axhline(y=0, color='black', linestyle='-', alpha=0.5)
ax2.set_title('Portfolio Drawdown', fontsize=14)
ax2.set_ylabel('Drawdown (%)', fontsize=12)
ax2.set_xlabel('Date', fontsize=12)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('data/portfolio_detailed.png', dpi=150, bbox_inches='tight')
print(f"\n📊 Chart saved: 'data/portfolio_detailed.png'")
