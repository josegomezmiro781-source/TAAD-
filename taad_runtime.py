"""Fachada de ejecución TAAD: ensambla capas 2-5 sin arrastrar pruebas."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence


try:
    from . import taad_nucleo as nucleo
except ImportError:
    import taad_nucleo as nucleo
try:
    from . import taad_limites as limites
except ImportError:
    import taad_limites as limites
try:
    from . import adaptador_mujoco as adaptador
except ImportError:
    import adaptador_mujoco as adaptador
try:
    from . import taad_persistencia as persistencia
except ImportError:
    import taad_persistencia as persistencia

@dataclass
class ControladorTAAD:
    enlace: adaptador.EnlaceAdaptadorMujoco
    sesion: persistencia.SesionPersistencia

    @classmethod
    def desde_mujoco(
        cls,
        model: object,
        data: object,
        *,
        dir_logs: str | Path = "/content/TAAD_repo/logs",
        politica: limites.PoliticaLimites | None = None,
        rearme: nucleo.ConfigRearme | None = None,
    ) -> "ControladorTAAD":
        enlace = adaptador.EnlaceAdaptadorMujoco(
            model=model,
            data=data,
            politica=politica or limites.PoliticaLimites(),
            rearme=rearme or nucleo.ConfigRearme(),
        )
        sesion = persistencia.crear_sesion_jsonl(dir_logs)
        return cls(enlace=enlace, sesion=sesion)

    def iniciar(
        self,
        umbrales: Mapping[str, float],
        *,
        retraso_bus: bool = False,
        ciclos_purga: int = 2,
    ) -> nucleo.EstadoArranque:
        return self.enlace.arrancar(
            umbrales,
            retraso_bus=retraso_bus,
            ciclos_purga=ciclos_purga,
        )

    def paso(
        self,
        ciclo: int,
        temps: Sequence[float],
        consigna: Sequence[float] | None = None,
    ) -> tuple[bool, str, tuple[float, ...]]:
        return self.enlace.aplicar_paso(ciclo, temps, consigna)

    def guardar_log(self, metadatos: dict | None = None) -> Path:
        self.sesion.volcar_caja_negra(self.enlace.caja_negra, metadatos=metadatos)
        return self.sesion.ruta_jsonl
