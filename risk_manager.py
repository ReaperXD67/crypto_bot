# risk_manager.py
class RiskManager:
    def __init__(self, account_balance, risk_per_trade_pct=0.01, stop_loss_pct=0.0075):
        """
        :param account_balance: Total capital available (e.g., $1000)
        :param risk_per_trade_pct: How much capital to risk losing per trade (1%)
        :param stop_loss_pct: The stop loss distance (0.75%)
        """
        self.balance = account_balance
        self.risk_pct = risk_per_trade_pct
        self.stop_loss_pct = stop_loss_pct

    def calculate_position_size(self):
        """
        Calculates position size based on strict risk management.
        Formula: (Account * Risk%) / StopLossDistance%
        """
        risk_amount = self.balance * self.risk_pct
        
        # If I am willing to lose $10, and the stop loss is 0.75%, 
        # I can buy $1333 worth of Bitcoin.
        position_size = risk_amount / self.stop_loss_pct
        
        # Safety: Cap at account balance (assuming 1x leverage for safety)
        # Remove this line if you want to simulate leverage
        if position_size > self.balance:
            position_size = self.balance
            
        return {
            "risk_amount": risk_amount,
            "position_size": position_size
        }