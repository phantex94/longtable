"""JP L1 multi-column price-volume alpha (mom, vol_z, rev)."""
import numpy as np

from quant_engine.access import Alpha, xs_zscore


class JpPvMulti(Alpha):
    def compute(self, ctx) -> None:
        pv = ctx.read("mkt/pv", lookback=2, fields=["close", "volume", "ret1d"])
        close = pv.values[:, :, 0]
        mom = (close[-1] - close[0]) / np.where(close[0] != 0.0, close[0], np.nan)
        vol_z = xs_zscore(pv.with_values(pv.values[-1, :, 1:2], fields=("vol_z",))).last()[:, 0]
        rev = -pv.values[-1, :, 2]
        ctx.emit(pv.with_values(np.column_stack([mom, vol_z, rev]), fields=self.meta.outputs))
