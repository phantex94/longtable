from quant_engine.access import Alpha, xs_zscore


class PressureSignal(Alpha):
    def compute(self, ctx):
        ctx.emit(xs_zscore(ctx.read("neutral_pressure.pressure")))
