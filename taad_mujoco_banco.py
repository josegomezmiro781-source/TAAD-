import json
import math
import time
from dataclasses import dataclass, field
from typing import Callable
import mujoco

NODOS = 6
FAMILIAS_ARRANQUE = (
    "1_nucleo_base",
    "2_sensores_bus",
    "3_acoplo_anillo",
    "4_termica_energia",
    "5_deriva_carga",
    "6_habilitacion_ctrl",
)

XML_MINIMO_6_ACT = """
<mujoco model="taad_eco_6">
  <option timestep="0.002"/>
  <worldbody>
    <body name="base" pos="0 0 1">
      <joint name="j0" type="hinge" axis="0 0 1"/>
      <geom type="capsule" size="0.05 0.2" mass="1"/>
      <body name="b1" pos="0 0 0.4">
        <joint name="j1" type="hinge" axis="0 1 0"/>
        <geom type="capsule" size="0.05 0.2" mass="1"/>
        <body name="b2" pos="0 0 0.4">
          <joint name="j2" type="hinge" axis="0 1 0"/>
          <geom type="capsule" size="0.05 0.2" mass="1"/>
          <body name="b3" pos="0 0 0.4">
            <joint name="j3" type="hinge" axis="0 1 0"/>
            <geom type="capsule" size="0.05 0.2" mass="1"/>
            <body name="b4" pos="0 0 0.4">
              <joint name="j4" type="hinge" axis="0 1 0"/>
              <geom type="capsule" size="0.05 0.2" mass="1"/>
              <body name="b5" pos="0 0 0.4">
                <joint name="j5" type="hinge" axis="0 1 0"/>
                <geom type="capsule" size="0.05 0.2" mass="1"/>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor joint="j0" ctrlrange="-1 1" ctrllimited="true"/>
    <motor joint="j1" ctrlrange="-1 1" ctrllimited="true"/>
    <motor joint="j2" ctrlrange="-1 1" ctrllimited="true"/>
    <motor joint="j3" ctrlrange="-1 1" ctrllimited="true"/>
    <motor joint="j4" ctrlrange="-1 1" ctrllimited="true"/>
    <motor joint="j5" ctrlrange="-1 1" ctrllimited="true"/>
  </actuator>
</mujoco>
"""

def _finito(x):
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False

def paso_nucleo_p12345(ai, a_prev, hi, anext, med, med_prev, retraso, calor_i=0.0, deriva_i=0.0):
    fallo_sensor = (med > 15.0 or med < -15.0) or (not retraso and med == med_prev and abs(ai - a_prev) > 0.5)
    if fallo_sensor:
        med_limpia = 0.85 * hi + 0.15 * anext
    elif retraso:
        med_limpia = 0.65 * hi + 0.35 * med
    else:
        med_limpia = med
    if not fallo_sensor and not retraso:
        deriva_i = max(-2.5, min(2.5, 0.92 * deriva_i + 0.08 * (med_limpia - hi)))
    slip_push = abs(ai - a_prev) > 3.8
    if slip_push:
        w_prop, w_vec, max_d, lim_obj = 0.60, 0.40, 5.8, 11.9
        inn = (med_limpia - hi) + 0.18 * deriva_i
        an = abs(inn)
        gan = 0.99 if an > 5.0 else (0.88 if an > 2.0 else 0.70)
    else:
        w_prop, w_vec, max_d, lim_obj = 0.75, 0.25, 4.5, 11.8
        inn = (med_limpia - hi) + 0.18 * deriva_i
        an = abs(inn)
        gan = 0.98 if an > 5.0 else (0.85 if an > 2.0 else 0.65)
    if fallo_sensor:
        max_d *= 0.70
    elif retraso:
        max_d *= 0.82
    if calor_i > 25.0:
        max_d *= 0.95
        gan *= 0.95
    hi += gan * inn
    obj = max(-lim_obj, min(lim_obj, w_prop * hi + w_vec * anext))
    d = max(-max_d, min(max_d, obj - ai))
    nv = max(-12.0, min(12.0, ai + d))
    return nv, hi, deriva_i, slip_push, fallo_sensor, retraso, d * d

@dataclass
class EventoCorte:
    ciclo: int
    codigo: str
    detalle: str
    calor_max: float
    deriva_max: float

@dataclass
class CajaNegra:
    max_eventos: int = 128
    eventos: list = field(default_factory=list)
    cortes_totales: int = 0
    ultimo_codigo: str = "NONE"

    def registrar(self, ciclo, codigo, detalle, calores, derivas):
        self.cortes_totales += 1
        self.ultimo_codigo = codigo
        ev = EventoCorte(ciclo, codigo, detalle, max(calores) if calores else 0.0, max((abs(d) for d in derivas), default=0.0))
        if len(self.eventos) >= self.max_eventos:
            self.eventos.pop(0)
        self.eventos.append(ev)

    def resumen(self):
        if not self.eventos:
            return f"cortes={self.cortes_totales} | ultimo={self.ultimo_codigo}"
        ult = self.eventos[-1]
        return f"cortes={self.cortes_totales} | ultimo={self.ultimo_codigo} | ciclo={ult.ciclo} T_max={ult.calor_max:.1f} der_max={ult.deriva_max:.3f}"

@dataclass
class EstadoBoot:
    ok: bool
    motivo: str
    tiempo_us: float
    familias_activas: tuple = FAMILIAS_ARRANQUE
    checks: dict = field(default_factory=dict)
    a: list = field(default_factory=list)
    h: list = field(default_factory=list)
    deriva: list = field(default_factory=list)
    energia_purga: float = 0.0

def arrancar_hardware_taad(lecturas, calores, escribir_salida, retraso_bus=False, habilitar_ctrl=True, ciclos_purga=3):
    t0 = time.perf_counter_ns()
    checks = {k: False for k in FAMILIAS_ARRANQUE}
    escribir_salida([0.0] * NODOS)
    if any(k not in lecturas for k in FAMILIAS_ARRANQUE) or any(k not in calores for k in FAMILIAS_ARRANQUE):
        return EstadoBoot(False, "BLOQUEO_1_NUCLEO", (time.perf_counter_ns() - t0) / 1e3, FAMILIAS_ARRANQUE, checks)
    checks["1_nucleo_base"] = True
    meds = [lecturas[k] for k in FAMILIAS_ARRANQUE]
    temps = [calores[k] for k in FAMILIAS_ARRANQUE]
    if not all(_finito(v) for v in meds):
        return EstadoBoot(False, "BLOQUEO_2_SENSORES_BUS", (time.perf_counter_ns() - t0) / 1e3, FAMILIAS_ARRANQUE, checks)
    checks["2_sensores_bus"] = True
    if not all(_finito(c) and c < 80.0 for c in temps):
        return EstadoBoot(False, "BLOQUEO_4_TERMICA_ENERGIA", (time.perf_counter_ns() - t0) / 1e3, FAMILIAS_ARRANQUE, checks)
    checks["4_termica_energia"] = True
    a = [max(-12.0, min(12.0, float(v))) for v in meds]
    a_prev, h, med_prev = list(a), list(a), list(a)
    deriva = [0.0] * NODOS
    energia_purga = 0.0
    for _ in range(ciclos_purga):
        nxt = list(a)
        for i in range(NODOS):
            nv, hi, di, _slip, fallo, _ret, esf = paso_nucleo_p12345(a[i], a_prev[i], h[i], a[(i + 1) % NODOS], meds[i], med_prev[i], retraso_bus, temps[i], deriva[i])
            if fallo:
                return EstadoBoot(False, f"BLOQUEO_3_ACOPLO_{FAMILIAS_ARRANQUE[i]}", (time.perf_counter_ns() - t0) / 1e3, FAMILIAS_ARRANQUE, checks, nxt, h, deriva, energia_purga)
            nxt[i], h[i], deriva[i], med_prev[i] = nv, hi, di, meds[i]
            energia_purga += esf
        a_prev, a = a, nxt
    checks["3_acoplo_anillo"] = True
    if any(abs(d) > 2.5 for d in deriva):
        return EstadoBoot(False, "BLOQUEO_5_DERIVA_CARGA", (time.perf_counter_ns() - t0) / 1e3, FAMILIAS_ARRANQUE, checks, a, h, deriva, energia_purga)
    checks["5_deriva_carga"] = True
    if not habilitar_ctrl:
        return EstadoBoot(False, "BLOQUEO_6_HABILITACION_CTRL", (time.perf_counter_ns() - t0) / 1e3, FAMILIAS_ARRANQUE, checks, a, h, deriva, energia_purga)
    checks["6_habilitacion_ctrl"] = True
    return EstadoBoot(True, "BOOT_OK", (time.perf_counter_ns() - t0) / 1e3, FAMILIAS_ARRANQUE, checks, a, h, deriva, energia_purga)

@dataclass
class RearmeControlado:
    calor_rearme: float = 55.0
    deriva_rearme: float = 1.0
    ciclos_enfriamiento: int = 3
    max_rearmes: int = 5
    ciclos_frios: int = 0
    rearmes_hechos: int = 0

    def evaluar(self, calores, derivas):
        if self.rearmes_hechos >= self.max_rearmes:
            return False, "AGOTADO_REARMES"
        if any(not _finito(c) or c >= self.calor_rearme for c in calores):
            self.ciclos_frios = 0
            return False, "ESPERA_TERMICA"
        if any(not _finito(d) or abs(d) > self.deriva_rearme for d in derivas):
            self.ciclos_frios = 0
            return False, "ESPERA_DERIVA"
        self.ciclos_frios += 1
        if self.ciclos_frios < self.ciclos_enfriamiento:
            return False, f"PURGA_FRIA_{self.ciclos_frios}/{self.ciclos_enfriamiento}"
        self.rearmes_hechos += 1
        self.ciclos_frios = 0
        return True, "REARME_OK"

@dataclass
class VigilanciaEnlace:
    ctrl_min: float = -1.0
    ctrl_max: float = 1.0
    escala: float = 12.0
    max_delta: float = 0.15
    max_calor: float = 80.0
    max_deriva: float = 2.5
    ultima: list = field(default_factory=lambda: [0.0] * NODOS)
    armado: bool = False
    ciclo: int = 0
    caja: CajaNegra = field(default_factory=CajaNegra)
    rearme: RearmeControlado = field(default_factory=RearmeControlado)

    def armar_desde_boot(self, estado):
        if not estado.ok:
            self.desarmar("BOOT_NO_OK")
            return False
        self.ultima = [0.0] * NODOS
        self.armado = True
        self.ciclo = 0
        self.rearme.ciclos_frios = 0
        return True

    def desarmar(self, motivo="DESARMADO", calores=None, derivas=None):
        self.armado = False
        self.ultima = [0.0] * NODOS
        self.rearme.ciclos_frios = 0
        self.caja.registrar(self.ciclo, motivo, "salida_a_cero", calores or [], derivas or [])

    def intentar_rearme(self, lecturas, calores_dict, escribir_salida):
        calores = [calores_dict.get(k, math.nan) for k in FAMILIAS_ARRANQUE]
        derivas = [0.0] * NODOS
        ok_frio, mot_frio = self.rearme.evaluar(calores, derivas)
        if not ok_frio:
            return False, mot_frio, None
        estado = arrancar_hardware_taad(lecturas, calores_dict, escribir_salida)
        if not estado.ok:
            self.caja.registrar(self.ciclo, estado.motivo, "fallo_rearme_boot", calores, derivas)
            return False, estado.motivo, estado
        self.armar_desde_boot(estado)
        return True, "REARMADO_OK", estado

    def paso(self, estados_a, derivas, calores):
        self.ciclo += 1
        if not self.armado:
            return False, "NO_ARMADO", [0.0] * NODOS
        if any(not _finito(c) or c >= self.max_calor for c in calores):
            self.desarmar("CORTE_TERMICO", calores, derivas)
            return False, "CORTE_TERMICO", [0.0] * NODOS
        if any(not _finito(d) or abs(d) > self.max_deriva for d in derivas):
            self.desarmar("CORTE_DERIVA", calores, derivas)
            return False, "CORTE_DERIVA", [0.0] * NODOS
        salida = []
        for i in range(NODOS):
            objetivo = estados_a[i] / self.escala
            delta = max(-self.max_delta, min(self.max_delta, objetivo - self.ultima[i]))
            val = max(self.ctrl_min, min(self.ctrl_max, self.ultima[i] + delta))
            self.ultima[i] = val
            salida.append(val)
        return True, "OK", salida

class EnlaceCtrlMujoco:
    def __init__(self, model, data, vigilancia, indices=None):
        self.model, self.data, self.vig = model, data, vigilancia
        nu = int(model.nu)
        self.indices = list(range(min(NODOS, nu))) if indices is None else [i for i in indices if 0 <= i < nu][:NODOS]

    def escribir_cero(self):
        for i in self.indices:
            self.data.ctrl[i] = 0.0

    def aplicar_paso(self, estados_a, derivas, calores):
        ok, mot, salida = self.vig.paso(estados_a, derivas, calores)
        if not ok:
            self.escribir_cero()
            return False, mot
        for k, act_id in enumerate(self.indices):
            lo, hi = (float(self.model.actuator_ctrlrange[act_id][0]), float(self.model.actuator_ctrlrange[act_id][1])) if bool(self.model.actuator_ctrllimited[act_id]) else (self.vig.ctrl_min, self.vig.ctrl_max)
            self.data.ctrl[act_id] = max(lo, min(hi, salida[k]))
        return True, mot

def leer_lecturas_mujoco(model, data):
    if int(getattr(model, "nsensordata", 0)) >= NODOS:
        vals = [float(data.sensordata[i]) for i in range(NODOS)]
    else:
        nq = int(getattr(model, "nq", 0))
        vals = [float(data.qpos[i]) if i < nq else 0.0 for i in range(NODOS)]
    return {FAMILIAS_ARRANQUE[i]: vals[i] for i in range(NODOS)}

def ejecutar_20_pasos(xml_path=None, log_jsonl="taad_log.jsonl"):
    model = mujoco.MjModel.from_xml_path(xml_path) if xml_path else mujoco.MjModel.from_xml_string(XML_MINIMO_6_ACT)
    data = mujoco.MjData(model)
    for j in range(min(int(model.nq), NODOS)):
        data.qpos[j] = [0.6, -0.5, 0.4, 0.0, -0.3, 0.2][j]
    mujoco.mj_forward(model, data)
    vig = VigilanciaEnlace()
    enlace = EnlaceCtrlMujoco(model, data, vig)
    lect = leer_lecturas_mujoco(model, data)
    boot = arrancar_hardware_taad(lect, {k: 20.0 for k in FAMILIAS_ARRANQUE}, lambda _v: enlace.escribir_cero())
    vig.armar_desde_boot(boot)
    a_act, d_act = list(boot.a), list(boot.deriva)
    registros = []
    for paso in range(1, 21):
        calores = [85.0 if paso == 10 else (40.0 if paso > 10 else 20.0)] + [20.0] * (NODOS - 1)
        ok, mot = enlace.aplicar_paso(a_act, d_act, calores)
        if not ok and mot == "CORTE_TERMICO":
            for _ in range(vig.rearme.ciclos_enfriamiento):
                r_ok, _r_mot, r_boot = vig.intentar_rearme(lect, {k: 40.0 for k in FAMILIAS_ARRANQUE}, lambda _v: enlace.escribir_cero())
                if r_ok and r_boot is not None:
                    a_act, d_act = list(r_boot.a), list(r_boot.deriva)
                    ok, mot = enlace.aplicar_paso(a_act, d_act, [40.0] * NODOS)
                    break
        mujoco.mj_step(model, data)
        lect = leer_lecturas_mujoco(model, data)
        ctrl_snap = [round(float(data.ctrl[i]), 4) for i in enlace.indices]
        registros.append({"paso": paso, "ok": ok, "motivo": mot, "ctrl": ctrl_snap})
    with open(log_jsonl, "w", encoding="utf-8") as fh:
        for r in registros:
            fh.write(json.dumps(r) + "\n")
    print("RESUMEN:", vig.caja.resumen())

if __name__ == "__main__":
    ejecutar_20_pasos()
