import backtrader as bt
import pandas as pd

class CommInfoFractional(bt.CommissionInfo):
    pass

class SMACrossover(bt.Strategy):
    params = dict(
        fast_length=50,
        slow_length=200,
        keep_cash_frac=0.0001, # keeping a little bit of cash to avoid rounding problems
    )

    def __init__(self):
        # MA over open and crossover stratege
        self.sma_fast = bt.indicators.SMA(self.data.open, period=self.p.fast_length)
        self.sma_slow = bt.indicators.SMA(self.data.open, period=self.p.slow_length)
        self.crossover = bt.indicators.CrossOver(self.sma_fast, self.sma_slow)

    def next_open(self):
        if not self.position:
            if self.crossover > 0:
                cash = float(self.broker.getcash())
                price = float(self.data.open[0])
                size = (cash * (1.0 - self.p.keep_cash_frac)) / price
                if size > 0:
                    self.buy(size=size)
        else:
            if self.crossover < 0:
                self.sell(size=self.position.size)
    
    def stop(self):
        if self.position:
            self.sell(size=self.position.size)


def get_metrics_for_sma(df, fast_length=50, slow_length=100, metrics=True):
    data = bt.feeds.PandasData(
    dataname=df,
    timeframe=bt.TimeFrame.Minutes,
    compression=5,
    open='open', high='high', low='low', close='close',
    volume='volume', openinterest=-1
    )

    cerebro = bt.Cerebro(cheat_on_open=True)
    cerebro.adddata(data)
    cerebro.broker.setcash(100000)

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

    cerebro.addstrategy(SMACrossover, fast_length=fast_length, slow_length=slow_length)
    results = cerebro.run()
    strat = results[0]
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
        print(f"End Value: {cerebro.broker.getvalue()}")
    return strat.analyzers.sh.get_analysis().get('sharperatio'), equity