"""LT-003 §5 example alpha: a + b with a declared coverage and fill (defaults: union, fill 0)."""
from quant_engine.access import Alpha


class UnionSum(Alpha):
    def compute(self, ctx) -> None:
        a = ctx.read("example/a.value")
        b = ctx.read("example/b.value")
        fill = ctx.params["fill"]
        a, b = ctx.align(a, b, coverage=ctx.params["coverage"], fill_values=[fill, fill])
        ctx.emit(alpha_001=a + b)
