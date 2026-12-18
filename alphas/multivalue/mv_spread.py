"""TC04 L3 alpha: mean minus median spread on L2 mv_agg outputs."""
from quant_engine.access import Alpha


class Spread(Alpha):
    """Emit a - b over the two declared upstream outputs where both are observed."""

    def compute(self, ctx) -> None:
        a, b = (ctx.read(f"{r.source}.{f}") for r in self.meta.reads for f in r.fields)
        a, b = ctx.align(a, b, coverage="intersection")
        ctx.emit(**{self.meta.outputs[0]: a - b})
