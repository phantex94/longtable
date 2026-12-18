"""TC04 L1 alpha: as-of active set of analyst/eps committed raw as a segmented block."""
from quant_engine.access import Alpha


class ActiveSet(Alpha):
    """Emit the as-of active set of the declared multi-value family without aggregation."""

    def compute(self, ctx) -> None:
        read = self.meta.reads[0]
        ctx.emit_segments(ctx.read_multi(read.source, read.fields, view=ctx.params.get("view", "asof")))
