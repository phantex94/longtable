"""JP L3 composite alpha: cross-sectionally demean L2 signal."""
from quant_engine.access import Alpha, xs_demean


class JpCombo(Alpha):
    def compute(self, ctx) -> None:
        sig = ctx.read("jp_mom_neut.mom_neut")
        ctx.emit(sig.with_values(xs_demean(sig).last(), fields=self.meta.outputs))
