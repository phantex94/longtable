from quant_engine.operators.barra import BarraAlpha, BarraRunner


class NeutralPressure(BarraAlpha):
    @classmethod
    def from_meta(cls, meta, region_spec):
        return cls(meta, BarraRunner(region=meta.region, region_spec=region_spec))
