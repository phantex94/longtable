"""JP L2 tagged alpha: projects only jp_pv_multi.mom and aligns with DI-2 barra/JP/basis."""
import numpy as np

from quant_engine.access import Alpha, xs_zscore


class JpMomNeut(Alpha):
    def compute(self, ctx) -> None:
        mom, risk = ctx.align(ctx.read("jp_pv_multi.mom"), ctx.read("barra/JP/basis.sqrt_w"), coverage="intersection")
        vals = xs_zscore(mom).last() * np.where(risk.last() > 0.0, 1.0, np.nan)
        ctx.emit(mom.with_values(vals, fields=self.meta.outputs))
