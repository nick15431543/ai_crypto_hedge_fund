import backtrader as bt

class CommInfoFractional(bt.CommissionInfo):
    pass

class SMACrossover(bt.Strategy):
    params = dict(
        logs=True,
        fast_length=50,
        slow_length=200,
        keep_cash_frac=1e-4, # keeping a little bit of cash to avoid rounding problems
    )

    def __init__(self):
        # MA over open and crossover stratege
        self.sma_fast = bt.indicators.SMA(self.data.open, period=self.p.fast_length)
        self.sma_slow = bt.indicators.SMA(self.data.open, period=self.p.slow_length)
        self.crossover = bt.indicators.CrossOver(self.sma_fast, self.sma_slow)

        self.last_dt = self.data.p.dataname.index[-1].to_pydatetime()
        self._order = None
        self.logs = self.p.logs

    # log for debug
    def _tag_and_log_submit(self, order, side: str):
        if order is None:
            return
        sdt = self.data.datetime.datetime(0)
        sopen = float(self.data.open[0])
        order.addinfo(submit_dt=sdt, submit_open=sopen, side=side)
        if self.logs:
            print(f"{sdt.date()} ORDER Submitted at current OPEN={sopen} ({order.getordername()})")

    def next(self):
        if self._order and self._order.alive():
            return

        now = self.data.datetime.datetime(0)

        if now >= self.last_dt and self.position:
            o = self.sell(size=self.position.size)
            self._tag_and_log_submit(o, "close_lastbar")
            self._order = o
            return

        if not self.position:
            if self.crossover > 0:
                cash = float(self.broker.getcash())
                price = float(self.data.open[0])
                size = (cash * (1.0 - self.p.keep_cash_frac)) / price
                if size > 0:
                    o = self.buy(size=size)
                    self._tag_and_log_submit(o, "buy")
                    self._order = o
        else:
            if self.crossover < 0:
                o = self.sell(size=self.position.size)
                self._tag_and_log_submit(o, "sell")
                self._order = o

    # log of orders and trades
    def notify_order(self, order):
        if order.status in (order.Accepted, order.Submitted):
            return

        if order.status == order.Completed:
            dt = bt.num2date(order.executed.dt)
            print(f"{dt.date()} {order.getordername()} "
                    f"size={order.executed.size} "
                    f"price={order.executed.price} "
                    f"value={order.executed.value}")
            self._order = None

        elif order.status in (order.Canceled, order.Margin, order.Rejected):
            dt = bt.num2date(order.executed.dt) if order.executed.dt else self.data.datetime.datetime(0)
            print(f"{dt.date()} ORDER {order.Status[order.status]}")
            self._order = None

    def notify_trade(self, trade):
        if trade.isclosed:
            dt = self.data.datetime.datetime(0)
            print(f"{dt.date()} TRADE closed: pnl={trade.pnl} pnl_net={trade.pnlcomm}")



def print_metrics_for_sma(df, fast_length=50, slow_length=100):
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

    cerebro.broker.addcommissioninfo(CommInfoFractional(commission=0.0))

    print(f"Start Cash: {cerebro.broker.getcash()}")
    print(f"Start Value: {cerebro.broker.getvalue()}")

    cerebro.addanalyzer(bt.analyzers.AnnualReturn, _name='ar')
    cerebro.addanalyzer(
        bt.analyzers.SharpeRatio,
        _name='sharpe_day',
        timeframe=bt.TimeFrame.Days,
        annualize=True,
        factor=365,
        riskfreerate=0.03,
        convertrate=True,
        stddev_sample=True
    )
    cerebro.addanalyzer(bt.analyzers.Returns, _name='rets')
    cerebro.addanalyzer(bt.analyzers.DrawDown, _name='dd')

    cerebro.addstrategy(SMACrossover, logs=False, fast_length=fast_length, slow_length=slow_length)
    results = cerebro.run()
    strat = results[0]

    print("Annual Return", strat.analyzers.ar.get_analysis())
    print("Sharpe:", strat.analyzers.sharpe_day.get_analysis())
    print("Returns:", strat.analyzers.rets.get_analysis())
    print("DrawDown:", strat.analyzers.dd.get_analysis())

    print(f"End Cash: {cerebro.broker.getcash()}")
    print(f"End Value: {cerebro.broker.getvalue()}")