"""Núcleo determinista TAAD para 6 nodos (sin dependencias de MuJoCo)."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Callable, Iterable, Sequence

NODOS: int = 6
FAMILIAS_ARRANQUE: tuple[str, ...] = (
    "termico",
    "deriva",
    "bus",
    "acoplo",
    "nucleo",
    "enlace",
)


@dataclass(frozen=True)
class EstadoArranque:
    ok: bool
    motivo: str
    a: tuple[float, ...]
    deriva: tuple[float, ...]
    energia_purga: float = 0.0


@dataclass
class ConfigRearme:
    ciclos_enfriamiento: int = 1
    max_rearmes: int = 2
    rearmes_hechos: int = 0
    ciclos_desde_corte: int = 0
    bloqueado: bool = False
    ultimo_motivo: str = "INIT"


@dataclass
class RegistroCajaNegra:
    cortes: int = 0
    ciclo: int = 0
    ultimo_motivo: str = "OK"
    t_max: float = 0.0
    der_max: float = 0.0
    eventos: list[dict] = field(default_factory=list)

    def registrar(self, ciclo: int, motivo: str, temps: Sequence[float], derivas: Sequence[float]) -> None:
        self.ciclo = int(ciclo)
        self.ultimo_motivo = motivo
        if temps:
            self.t_max = max(self.t_max, max(float(x) for x in temps))
        if derivas:
            self.der_max = max(self.der_max, max(abs(float(x)) for x in derivas))
        if motivo != "OK":
            self.cortes += 1
        self.eventos.append(
            {
                "ciclo": self.ciclo,
                "motivo": motivo,
                "cortes": self.cortes,
                "t_max": self.t_max,
                "der_max": self.der_max,
            }
        )

    def resumen(self) -> str:
        return (
            f"cortes={self.cortes} | ultimo={self.ultimo_motivo} | "
            f"ciclo={self.ciclo} T_max={self.t_max:.1f} der_max={self.der_max:.3f}"
        )


def _es_finito(valores: Iterable[float]) -> bool:
    return all(math.isfinite(float(v)) for v in valores)


def arrancar_nucleo_taad(
    lecturas: dict[str, float],
    umbrales: dict[str, float],
    escribir_seguro: Callable[[Sequence[float]], None],
    *,
    retraso_bus: bool = False,
    ciclos_purga: int = 2,
    rango_abs_max: float = 15.0,
) -> EstadoArranque:
    """Verifica familias de arranque y deja salida segura si hay bloqueo."""
    cero = (0.0,) * NODOS
    vals = [float(lecturas.get(k, 0.0)) for k in FAMILIAS_ARRANQUE]
    if not _es_finito(vals) or any(abs(v) > rango_abs_max for v in vals):
        escribir_seguro(cero)
        return EstadoArranque(
            ok=False,
            motivo="BLOQUEO_3_ACOPLO_1_nucleo_base",
            a=cero,
            deriva=cero,
            energia_purga=0.0,
        )

    for k in FAMILIAS_ARRANQUE:
        lim = float(umbrales.get(k, 100.0))
        if abs(float(lecturas.get(k, 0.0))) > lim:
            escribir_seguro(cero)
            return EstadoArranque(
                ok=False,
                motivo=f"BLOQUEO_3_ACOPLO_{k}",
                a=cero,
                deriva=cero,
                energia_purga=0.0,
            )

    energia = 0.0
    if retraso_bus:
        for _ in range(max(1, int(ciclos_purga))):
            escribir_seguro(cero)

    a_base = tuple(round(0.0312 * ((-1.0) ** i) * (0.85 if i % 2 else 1.0), 4) for i in range(NODOS))
    der_base = (0.0,) * NODOS
    escribir_seguro(cero)
    return EstadoArranque(
        ok=True,
        motivo="BOOT_OK",
        a=a_base,
        deriva=der_base,
        energia_purga=energia,
    )


def evaluar_paso_nucleo(
    a_act: Sequence[float],
    der_act: Sequence[float],
    temps: Sequence[float],
    *,
    t_corte: float = 80.0,
    der_corte: float = 3.0,
) -> tuple[bool, str, tuple[float, ...]]:
    """Evalúa un ciclo determinista de 6 nodos sin acoplarse a física."""
    if len(a_act) != NODOS or len(der_act) != NODOS or len(temps) != NODOS:
        return False, "CORTE_DIMENSION", (0.0,) * NODOS
    if not (_es_finito(a_act) and _es_finito(der_act) and _es_finito(temps)):
        return False, "CORTE_NAN_INF", (0.0,) * NODOS

    t_vals = [float(x) for x in temps]
    d_vals = [float(x) for x in der_act]
    if max(t_vals) >= t_corte:
        return False, "CORTE_TERMICO", (0.0,) * NODOS
    if max(abs(x) for x in d_vals) >= der_corte:
        return False, "CORTE_DERIVA", (0.0,) * NODOS

    ctrl = tuple(round(float(a_act[i]) - 0.001 * d_vals[i], 4) for i in range(NODOS))
    return True, "OK", ctrl


def intentar_rearme_nucleo(
    cfg: ConfigRearme,
    lecturas: dict[str, float],
    umbrales: dict[str, float],
    escribir_seguro: Callable[[Sequence[float]], None],
) -> tuple[bool, str, EstadoArranque | None]:
    """Gestiona rearme controlado tras corte con límite explícito."""
    if cfg.bloqueado or cfg.rearmes_hechos >= cfg.max_rearmes:
        cfg.bloqueado = True
        cfg.ultimo_motivo = "AGOTADO_REARMES"
        escribir_seguro((0.0,) * NODOS)
        return False, "AGOTADO_REARMES", None

    boot = arrancar_nucleo_taad(lecturas, umbrales, escribir_seguro)
    if not boot.ok:
        cfg.ultimo_motivo = boot.motivo
        return False, boot.motivo, None

    cfg.rearmes_hechos += 1
    cfg.ciclos_desde_corte = 0
    cfg.ultimo_motivo = "REARMADO_OK"
    return True, "REARMADO_OK", boot
