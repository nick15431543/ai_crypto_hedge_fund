import numpy as np
import backtrader as bt
import pandas as pd

class CommInfoFractional(bt.CommissionInfo):
    pass

class PandasPred(bt.feeds.PandasData):
    lines = ('pred','tradable',)
    params = (('pred', -1), ('tradable', -1),)

class MultipleCoinMlStrategyStatic(bt.Strategy):
    params = dict(
        buy_default=0.55, 
        sell_default=0.45,
        buy_thrs=None,    
        sell_thrs=None,
        keep_cash_frac=0.0001,
        weights=None,
        logs=False
    )

    def start(self):
        total = float(self.broker.getcash())
        names = [d._name for d in self.datas]
        self.buy_thrs  = self.p.buy_thrs  or {}
        self.sell_thrs = self.p.sell_thrs or {}
        w = self.p.weights or {n: 1.0/len(names) for n in names}
        s = sum(w.get(n, 0.0) for n in names) or 1.0
        self.bank = {n: total * (w.get(n,0.0)/s) for n in names}
        if self.p.logs:
            print("init bank:", {k: round(v,2) for k,v in self.bank.items()})

    def _thr(self, name):
        buy  = float(self.buy_thrs.get(name,  self.p.buy_default))
        sell = float(self.sell_thrs.get(name, self.p.sell_default))
        return buy, sell

    def _allin_size(self, name, data):
        bank_i = max(0.0, float(self.bank.get(name, 0.0)))
        spendable = bank_i * (1.0 - self.p.keep_cash_frac)
        spendable = max(0.0, min(spendable, float(self.broker.getcash())))
        px = float(data.open[0])
        return 0.0 if px <= 0 else spendable / px

    def next_open(self):
        for data in self.datas:
            if int(data.tradable[0]) != 1:
                pos = self.getposition(data)
                if pos.size:
                    self.sell(data=data, size=pos.size)
                continue

            p = float(data.pred[0])
            if np.isnan(p):
                continue

            pos = self.getposition(data)

            buy, sell = self._thr(data._name)
            if pos.size == 0:
                if p > buy:
                    sz = self._allin_size(data._name, data)
                    if sz > 0:
                        self.buy(data=data, size=sz)
                        if self.p.logs:
                            print(f"{data.datetime.date(0)} BUY {data._name} size≈{sz:.6f} @open={float(data.open[0]):.2f}")
            else:
                if p < sell:
                    self.sell(data=data, size=pos.size)
                    if self.p.logs:
                        print(f"{data.datetime.date(0)} SELL {data._name} size={pos.size:.6f} @open={float(data.open[0]):.2f}")

    def notify_trade(self, trade):
        if trade.isclosed:
            name = trade.data._name
            self.bank[name] = self.bank.get(name, 0.0) + float(trade.pnlcomm)

    def stop(self):
        for d in self.datas:
            pos = self.getposition(d)
            if pos.size:
                self.sell(data=d, size=pos.size)

def get_metrics_for_static_portfolio(
    df_bt_dict,
    weights=None,
    buy_thrs=None,
    sell_thrs=None,
    buy_default=0.55, sell_default=0.45, keep_cash_frac=0.0001,
    start_cash=100000,
    logs=True,
    metrics=True
):
    cerebro = bt.Cerebro(cheat_on_open=True)
    for sym, df_bt in df_bt_dict.items():
        data = PandasPred(
            dataname=df_bt, timeframe=bt.TimeFrame.Minutes, compression=5,
            open='open', high='high', low='low', close='close',
            volume='volume', openinterest=-1,
            pred='pred', tradable='tradable'
        )
        cerebro.adddata(data, name=sym)

    cerebro.broker.setcash(start_cash)

    if metrics:
        print(f"Start Value: {cerebro.broker.getvalue()}")

    cerebro.addanalyzer(bt.analyzers.AnnualReturn, _name='ar')
    cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name='sh',
                        timeframe=bt.TimeFrame.Days, annualize=True, factor=365,
                        riskfreerate=0.03, convertrate=True, stddev_sample=True)
    cerebro.addanalyzer(bt.analyzers.Returns, _name='rets')
    cerebro.addanalyzer(bt.analyzers.DrawDown, _name='dd')
    cerebro.addanalyzer(bt.analyzers.TimeReturn, _name='tr_bar',
                    timeframe=bt.TimeFrame.Days)
    cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name='ta')

    cerebro.broker.addcommissioninfo(CommInfoFractional(commission=0.0))

    cerebro.addstrategy(MultipleCoinMlStrategyStatic,
                        buy_default=buy_default, sell_default=sell_default,
                        buy_thrs=buy_thrs, sell_thrs=sell_thrs,
                        keep_cash_frac=keep_cash_frac,
                        weights=weights, logs=logs)

    res = cerebro.run()
    strat = res[0]
    rebar = pd.Series(strat.analyzers.tr_bar.get_analysis())
    equity = 100000 * (1.0 + rebar).cumprod()
    ta = strat.analyzers.ta.get_analysis()
    won  = ta.get('won',  {}).get('total', 0)
    lost = ta.get('lost', {}).get('total', 0)
    closed = ta.get('total', {}).get('closed', won + lost)
    win_rate = (100.0 * won / closed) if closed else float('nan')
    if metrics:
        print("Annual Return", strat.analyzers.ar.get_analysis())
        print("Sharpe:", strat.analyzers.sh.get_analysis())
        print("Returns:", strat.analyzers.rets.get_analysis())
        print("DrawDown:", strat.analyzers.dd.get_analysis())
        print("Number of trades:", closed)
        print("Percent of won trades:", win_rate)
        print(f"End Value: {cerebro.broker.getvalue():.2f}")
    return strat.analyzers.sh.get_analysis().get('sharperatio'), equity