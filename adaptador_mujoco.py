"""Capa 4 de TAAD: adaptador de entorno MuJoCo sobre nucleo y limites."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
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
    import mujoco  # type: ignore
except ImportError:  # pragma: no cover
    mujoco = None

XML_MINIMO_6_ACT = """
<mujoco model="taad_6_nodos">
  <option timestep="0.002"/>
  <worldbody>
    <body name="base" pos="0 0 1">
      <joint name="j0" type="hinge" axis="0 0 1"/>
      <geom type="capsule" size="0.04 0.2"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="a0" joint="j0" gear="1"/>
    <motor name="a1" joint="j0" gear="1"/>
    <motor name="a2" joint="j0" gear="1"/>
    <motor name="a3" joint="j0" gear="1"/>
    <motor name="a4" joint="j0" gear="1"/>
    <motor name="a5" joint="j0" gear="1"/>
  </actuator>
</mujoco>
"""


def _vector_6_desde_array(valores: Sequence[float] | None) -> tuple[float, ...]:
    if valores is None:
        return (0.0,) * nucleo.NODOS
    salida: list[float] = []
    for i in range(nucleo.NODOS):
        if i < len(valores):
            v = float(valores[i])
            salida.append(v if math.isfinite(v) else 0.0)
        else:
            salida.append(0.0)
    return tuple(salida)


def leer_lecturas_arranque_mujoco(model, data) -> dict[str, float]:
    """Construye las 6 familias de arranque a partir del estado de MuJoCo."""
    q = _vector_6_desde_array(getattr(data, "qpos", None))
    dq = _vector_6_desde_array(getattr(data, "qvel", None))
    c = _vector_6_desde_array(getattr(data, "ctrl", None))
    return {
        "termico": float(abs(q[0]) * 10.0),
        "deriva": float(dq[1] if len(dq) > 1 else 0.0),
        "bus": float(c[2] if len(c) > 2 else 0.0),
        "acoplo": float(q[3] - q[0]),
        "nucleo": float(dq[4] if len(dq) > 4 else 0.0),
        "enlace": float(c[5] if len(c) > 5 else 0.0),
    }


def leer_temperaturas_sinteticas(model, data, base_temp: float = 25.0) -> tuple[float, ...]:
    """Devuelve 6 temperaturas derivadas del estado articular para pruebas en banco."""
    q = _vector_6_desde_array(getattr(data, "qpos", None))
    return tuple(round(base_temp + abs(q[i]) * 5.0, 3) for i in range(nucleo.NODOS))


@dataclass
class EnlaceAdaptadorMujoco:
    model: object
    data: object
    politica: limites.PoliticaLimites = field(default_factory=limites.PoliticaLimites)
    rearme: nucleo.ConfigRearme = field(default_factory=nucleo.ConfigRearme)
    caja_negra: nucleo.RegistroCajaNegra = field(default_factory=nucleo.RegistroCajaNegra)
    a_act: tuple[float, ...] = field(default_factory=lambda: (0.0,) * nucleo.NODOS)
    der_act: tuple[float, ...] = field(default_factory=lambda: (0.0,) * nucleo.NODOS)
    consigna_previa: tuple[float, ...] = field(default_factory=lambda: (0.0,) * nucleo.NODOS)
    armado: bool = False

    def escribir_cero(self, _valores: Sequence[float] | None = None) -> None:
        ctrl = getattr(self.data, "ctrl", None)
        if ctrl is not None:
            for i in range(len(ctrl)):
                ctrl[i] = 0.0

    def escribir_ctrl(self, valores: Sequence[float]) -> None:
        ctrl = getattr(self.data, "ctrl", None)
        if ctrl is None:
            return
        for i in range(min(len(ctrl), nucleo.NODOS)):
            v = float(valores[i])
            ctrl[i] = v if math.isfinite(v) else 0.0

    def arrancar(
        self,
        umbrales: Mapping[str, float],
        *,
        lecturas_override: Mapping[str, float] | None = None,
        retraso_bus: bool = False,
        ciclos_purga: int = 2,
    ) -> nucleo.EstadoArranque:
        lect = (
            dict(lecturas_override)
            if lecturas_override is not None
            else leer_lecturas_arranque_mujoco(self.model, self.data)
        )
        boot = limites.arrancar_con_limites(
            lect,
            umbrales,
            self.escribir_cero,
            self.politica,
            retraso_bus=retraso_bus,
            ciclos_purga=ciclos_purga,
        )
        self.armado = boot.ok
        if boot.ok:
            self.a_act = boot.a
            self.der_act = boot.deriva
            self.consigna_previa = (0.0,) * nucleo.NODOS
        self.caja_negra.registrar(
            self.caja_negra.ciclo,
            boot.motivo,
            (0.0,) * nucleo.NODOS,
            self.der_act,
        )
        return boot

    def aplicar_paso(
        self,
        ciclo: int,
        temps: Sequence[float],
        consigna_objetivo: Sequence[float] | None = None,
        *,
        t_corte: float = 80.0,
        der_corte: float = 3.0,
    ) -> tuple[bool, str, tuple[float, ...]]:
        if not self.armado:
            self.escribir_cero()
            self.caja_negra.registrar(ciclo, "NO_ARMADO", temps, self.der_act)
            return False, "NO_ARMADO", (0.0,) * nucleo.NODOS

        ok, motivo, ctrl, res_consigna = limites.evaluar_paso_con_limites(
            self.a_act,
            self.der_act,
            temps,
            consigna_objetivo=consigna_objetivo,
            consigna_previa=self.consigna_previa,
            politica=self.politica,
            t_corte=t_corte,
            der_corte=der_corte,
        )
        if not ok:
            self.escribir_cero()
            self.caja_negra.registrar(ciclo, motivo, temps, self.der_act)
            return False, motivo, (0.0,) * nucleo.NODOS

        if res_consigna is not None:
            self.consigna_previa = res_consigna.valores
        self.escribir_ctrl(ctrl)
        if mujoco is not None:
            mujoco.mj_step(self.model, self.data)
        self.caja_negra.registrar(ciclo, motivo, temps, self.der_act)
        return True, motivo, ctrl

    def intentar_rearme(
        self,
        umbrales: Mapping[str, float],
        *,
        lecturas_override: Mapping[str, float] | None = None,
    ) -> tuple[bool, str]:
        lect = (
            dict(lecturas_override)
            if lecturas_override is not None
            else leer_lecturas_arranque_mujoco(self.model, self.data)
        )
        ok, motivo, boot = nucleo.intentar_rearme_nucleo(
            self.rearme,
            lect,
            umbrales,
            self.escribir_cero,
        )
        self.armado = bool(ok and boot is not None)
        if self.armado and boot is not None:
            self.a_act = boot.a
            self.der_act = boot.deriva
            self.consigna_previa = (0.0,) * nucleo.NODOS
        self.caja_negra.registrar(
            self.caja_negra.ciclo,
            motivo,
            (0.0,) * nucleo.NODOS,
            self.der_act,
        )
        return ok, motivo
