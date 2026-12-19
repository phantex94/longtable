"""LT-003 M4 multi-output example: emit demeaned and z-scored outputs via with_values()."""
import numpy as np

from quant_engine.access import Alpha, xs_demean, xs_zscore


class MultiOutputExample(Alpha):
    def compute(self, ctx) -> None:
        a = ctx.read("example/a.value")
        b = ctx.read("example/b.value")
        fill = ctx.params["fill"]
        a, b = ctx.align(a, b, coverage=ctx.params["coverage"], fill_values=[fill, fill],
                         sample=self.meta.sample_policy)
        total = a + b
        out = np.column_stack([
            total.last()[:, 0],
            xs_demean(total).last()[:, 0],
            xs_zscore(total).last()[:, 0],
        ])
        ctx.emit(total.with_values(out, fields=self.meta.outputs))
