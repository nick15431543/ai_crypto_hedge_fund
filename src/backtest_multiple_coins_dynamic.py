import numpy as np
import backtrader as bt
import pandas as pd

class CommInfoFractional(bt.CommissionInfo): pass

class PandasPred(bt.feeds.PandasData):
    lines = ('pred','tradable',)
    params = (('pred', -1), ('tradable', -1),)

class MultipleCoinMlStrategyDynamic(bt.Strategy):
    params = dict(
        K=5,
        buy_default=0.55, sell_default=0.45,
        keep_cash_frac=0.0001,
        logs=False
    )

    def _pos_val(self, d):
        pos = self.getposition(d)
        return float(pos.size) * float(d.open[0])

    def next_open(self):
        # принудительная продажа неторгуемых
        freed = 0.0
        for d in self.datas:
            if int(d.tradable[0]) != 1 and self.getposition(d).size:
                freed += self._pos_val(d)
                self.sell(data=d, size=self.getposition(d).size)

        # валидные преды
        preds = [(d, float(d.pred[0])) for d in self.datas
                 if int(d.tradable[0]) == 1 and not np.isnan(float(d.pred[0]))]
        if not preds: 
            return

        # Top-K по pred
        preds.sort(key=lambda x: x[1], reverse=True)
        topK = set(d for d,_ in preds[:self.p.K])

        # 1) СНАЧАЛА ПРОДАЁМ: вышел из Top-K или pred < sell_default
        to_sell = []
        for d, p in preds:
            if self.getposition(d).size <= 0: continue
            if (d not in topK) or (p < self.p.sell_default):
                to_sell.append(d)
                freed += self._pos_val(d)
        for d in to_sell:
            sz = self.getposition(d).size
            if sz: 
                self.sell(data=d, size=sz)
                if self.p.logs:
                    print(f"{d.datetime.date(0)} SELL {d._name} size={float(sz):.6f} @open={float(d.open[0]):.2f}")

        # 2) ПОТОМ ПОКУПАЕМ НОВЫЕ ВХОДЫ: в Top-K и pred > buy_default и нет позиции
        buy_now = [d for d,p in preds[:self.p.K]
                   if (p > self.p.buy_default) and (self.getposition(d).size == 0)]
        if not buy_now: 
            return

        cash = float(self.broker.getcash()) + freed
        budget = max(0.0, cash * (1.0 - self.p.keep_cash_frac))
        per_coin = budget / len(buy_now)
        rem = budget

        for d in buy_now:
            px = float(d.open[0])
            if px <= 0 or rem <= 0: break
            spend = min(per_coin, rem)
            size = spend / px
            if size > 0:
                self.buy(data=d, size=size)
                rem -= spend
                if self.p.logs:
                    print(f"{d.datetime.date(0)} BUY  {d._name} size≈{size:.6f} @open={px:.2f}")

    def stop(self):
        for d in self.datas:
            pos = self.getposition(d)
            if pos.size: self.sell(data=d, size=pos.size)

def get_metrics_for_dynamic_portfolio(
    df_bt_dict, K=5, buy_default=0.55, sell_default=0.45,
    keep_cash_frac=0.0001, start_cash=100000, logs=False, metrics=True
):
    cerebro = bt.Cerebro(cheat_on_open=True)
    for sym, df_bt in df_bt_dict.items():
        data = PandasPred(
            dataname=df_bt, timeframe=bt.TimeFrame.Minutes, compression=5,
            open='open', high='high', low='low', close='close',
            volume='volume', openinterest=-1, pred='pred', tradable='tradable'
        )
        cerebro.adddata(data, name=sym)

    cerebro.broker.setcash(start_cash)

    if metrics:
        print(f"Start Value: {cerebro.broker.getvalue()}")
    
    cerebro.broker.addcommissioninfo(CommInfoFractional(commission=0.0))
    cerebro.addanalyzer(bt.analyzers.AnnualReturn, _name='ar')
    cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name='sh',
                        timeframe=bt.TimeFrame.Days, annualize=True, factor=365,
                        riskfreerate=0.03, convertrate=True, stddev_sample=True)
    cerebro.addanalyzer(bt.analyzers.Returns, _name='rets')
    cerebro.addanalyzer(bt.analyzers.DrawDown, _name='dd')
    cerebro.addanalyzer(bt.analyzers.TimeReturn, _name='tr_bar',
                    timeframe=bt.TimeFrame.Days)
    cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name='ta')

    cerebro.addstrategy(MultipleCoinMlStrategyDynamic,
                        K=K, buy_default=buy_default, sell_default=sell_default,
                        keep_cash_frac=keep_cash_frac, logs=logs)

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
