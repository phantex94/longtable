import numpy as np

from quant_engine.access import Alpha, xs_rank


class ShortPressure(Alpha):
    def compute(self, ctx):
        prices = ctx.read("mkt/ohlcv", fields=["open", "close"])
        short = ctx.read("alt/short_interest.short_ratio")
        prices, short = ctx.align(prices, short, coverage="intersection")
        pressure = (prices.field("close") / prices.field("open") - 1.0) * short
        values = np.column_stack([pressure.last(), xs_rank(pressure).last()])
        ctx.emit(pressure.with_values(values, fields=self.meta.outputs))
