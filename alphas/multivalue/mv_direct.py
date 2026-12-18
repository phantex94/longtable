"""TC04 L1 alpha: aggregates read directly from the analyst/eps multi-value family."""
from quant_engine.access import Alpha
from quant_engine.operators.multivalue.alphas import emit_aggregates


class DirectAggregate(Alpha):
    """Compute configured per-output aggregates directly on the multi-value family."""

    def compute(self, ctx) -> None:
        read = self.meta.reads[0]
        emit_aggregates(ctx, ctx.read_multi(read.source, read.fields))
