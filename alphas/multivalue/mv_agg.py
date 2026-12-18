"""TC04 L2 alpha: aggregates computed from the segmented L1 mv_active output."""
from quant_engine.access import Alpha
from quant_engine.operators.multivalue.alphas import emit_aggregates


class UpstreamAggregate(Alpha):
    """Compute configured per-output aggregates on the segmented upstream mv_active output."""

    def compute(self, ctx) -> None:
        read = self.meta.reads[0]
        emit_aggregates(ctx, ctx.read_multi(read.source, read.fields))
