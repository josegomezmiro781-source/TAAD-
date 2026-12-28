"""Capa 3 de TAAD: validación de entrada y límites de consigna para 6 nodos."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence


try:
    from . import taad_nucleo as nucleo
except ImportError:
    import taad_nucleo as nucleo

@dataclass(frozen=True)
class PoliticaLimites:
    rango_lectura_abs: float = 15.0
    temp_min: float = -40.0
    temp_max: float = 120.0
    consigna_min: float = -1.0
    consigna_max: float = 1.0
    max_delta_por_paso: float = 0.05
    umbrales_defecto: float = 100.0


@dataclass(frozen=True)
class ResultadoValidacion:
    ok: bool
    motivo: str
    valores: tuple[float, ...]
    saturado: bool = False
    limitado_tasa: bool = False


def validar_vector_6(
    valores: Sequence[float],
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    etiqueta: str = "VECTOR",
) -> ResultadoValidacion:
    """Comprueba longitud 6, finitud y rangos opcionales sin mutar la entrada."""
    cero = (0.0,) * nucleo.NODOS
    if len(valores) != nucleo.NODOS:
        return ResultadoValidacion(False, f"ERROR_LONGITUD_{etiqueta}", cero)

    salida: list[float] = []
    for raw in valores:
        try:
            val = float(raw)
        except (TypeError, ValueError):
            return ResultadoValidacion(False, f"ERROR_TIPO_{etiqueta}", cero)
        if not math.isfinite(val):
            return ResultadoValidacion(False, f"ERROR_NAN_INF_{etiqueta}", cero)
        if min_val is not None and val < min_val:
            return ResultadoValidacion(False, f"ERROR_MIN_{etiqueta}", cero)
        if max_val is not None and val > max_val:
            return ResultadoValidacion(False, f"ERROR_MAX_{etiqueta}", cero)
        salida.append(val)

    return ResultadoValidacion(True, "OK", tuple(salida))


def sanear_lecturas_arranque(
    lecturas: Mapping[str, float],
    umbrales: Mapping[str, float],
    politica: PoliticaLimites = PoliticaLimites(),
) -> tuple[bool, str, dict[str, float], dict[str, float]]:
    """Valida las 6 familias antes de llamar a arrancar_nucleo_taad."""
    lect_limpias: dict[str, float] = {}
    umb_limpias: dict[str, float] = {}

    for clave in nucleo.FAMILIAS_ARRANQUE:
        if clave not in lecturas:
            return False, f"FALTA_LECTURA_{clave}", {}, {}
        try:
            val = float(lecturas[clave])
            umb = float(umbrales.get(clave, politica.umbrales_defecto))
        except (TypeError, ValueError):
            return False, f"ERROR_TIPO_{clave}", {}, {}

        if not (math.isfinite(val) and math.isfinite(umb)):
            return False, f"ERROR_NAN_INF_{clave}", {}, {}
        if abs(val) > politica.rango_lectura_abs:
            return False, f"FUERA_RANGO_{clave}", {}, {}
        if umb < 0.0:
            return False, f"UMBRAL_NEGATIVO_{clave}", {}, {}

        lect_limpias[clave] = val
        umb_limpias[clave] = umb

    return True, "OK", lect_limpias, umb_limpias


def acondicionar_consigna(
    consigna: Sequence[float],
    consigna_previa: Sequence[float] | None = None,
    politica: PoliticaLimites = PoliticaLimites(),
) -> ResultadoValidacion:
    """Satura por canal y limita el salto máximo (slew rate) respecto al ciclo anterior."""
    base = validar_vector_6(consigna, etiqueta="CONSIGNA")
    if not base.ok:
        return base

    saturado = False
    limitado_tasa = False
    ajustada: list[float] = []

    for i, val in enumerate(base.valores):
        v = val
        if v < politica.consigna_min:
            v = politica.consigna_min
            saturado = True
        elif v > politica.consigna_max:
            v = politica.consigna_max
            saturado = True
        ajustada.append(v)

    if consigna_previa is not None:
        prev = validar_vector_6(consigna_previa, etiqueta="CONSIGNA_PREV")
        if not prev.ok:
            return prev
        max_d = max(0.0, float(politica.max_delta_por_paso))
        for i in range(nucleo.NODOS):
            delta = ajustada[i] - prev.valores[i]
            if abs(delta) > max_d:
                ajustada[i] = prev.valores[i] + (max_d if delta > 0 else -max_d)
                limitado_tasa = True

    motivo = "OK"
    if saturado and limitado_tasa:
        motivo = "SATURADA_Y_LIMITADA"
    elif saturado:
        motivo = "SATURADA"
    elif limitado_tasa:
        motivo = "LIMITADA_TASA"

    return ResultadoValidacion(
        True,
        motivo,
        tuple(round(x, 6) for x in ajustada),
        saturado=saturado,
        limitado_tasa=limitado_tasa,
    )


def arrancar_con_limites(
    lecturas: Mapping[str, float],
    umbrales: Mapping[str, float],
    escribir_seguro,
    politica: PoliticaLimites = PoliticaLimites(),
    *,
    retraso_bus: bool = False,
    ciclos_purga: int = 2,
) -> nucleo.EstadoArranque:
    """Envoltura de arranque: sanea entradas y delega en taad_nucleo."""
    ok, motivo, lect_ok, umb_ok = sanear_lecturas_arranque(lecturas, umbrales, politica)
    cero = (0.0,) * nucleo.NODOS
    if not ok:
        escribir_seguro(cero)
        return nucleo.EstadoArranque(False, f"BLOQUEO_LIMITE_{motivo}", cero, cero, 0.0)

    return nucleo.arrancar_nucleo_taad(
        lect_ok,
        umb_ok,
        escribir_seguro,
        retraso_bus=retraso_bus,
        ciclos_purga=ciclos_purga,
        rango_abs_max=politica.rango_lectura_abs,
    )


def evaluar_paso_con_limites(
    a_act: Sequence[float],
    der_act: Sequence[float],
    temps: Sequence[float],
    consigna_objetivo: Sequence[float] | None = None,
    consigna_previa: Sequence[float] | None = None,
    politica: PoliticaLimites = PoliticaLimites(),
    *,
    t_corte: float = 80.0,
    der_corte: float = 3.0,
) -> tuple[bool, str, tuple[float, ...], ResultadoValidacion | None]:
    """Valida vectores de estado, acondiciona consigna opcional y evalúa el núcleo."""
    v_a = validar_vector_6(a_act, etiqueta="A")
    if not v_a.ok:
        return False, v_a.motivo, (0.0,) * nucleo.NODOS, v_a

    v_d = validar_vector_6(der_act, etiqueta="DERIVA")
    if not v_d.ok:
        return False, v_d.motivo, (0.0,) * nucleo.NODOS, v_d

    v_t = validar_vector_6(
        temps,
        min_val=politica.temp_min,
        max_val=politica.temp_max,
        etiqueta="TEMP",
    )
    if not v_t.ok:
        return False, v_t.motivo, (0.0,) * nucleo.NODOS, v_t

    res_consigna: ResultadoValidacion | None = None
    if consigna_objetivo is not None:
        res_consigna = acondicionar_consigna(consigna_objetivo, consigna_previa, politica)
        if not res_consigna.ok:
            return False, res_consigna.motivo, (0.0,) * nucleo.NODOS, res_consigna

    ok, motivo, ctrl = nucleo.evaluar_paso_nucleo(
        v_a.valores,
        v_d.valores,
        v_t.valores,
        t_corte=t_corte,
        der_corte=der_corte,
    )
    if not ok:
        return False, motivo, ctrl, res_consigna

    if res_consigna is not None:
        combinado = tuple(round(0.5 * (ctrl[i] + res_consigna.valores[i]), 6) for i in range(nucleo.NODOS))
        return True, res_consigna.motivo, combinado, res_consigna

    return True, motivo, ctrl, None
