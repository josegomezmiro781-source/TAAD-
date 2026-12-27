import json
import os
import sys

CARPETA_REPO = os.path.dirname(os.path.abspath(__file__))
if CARPETA_REPO not in sys.path:
    sys.path.insert(0, CARPETA_REPO)

import taad_mujoco_banco as banco


def ejecutar_20_pasos_estrés(
    xml_path: str | None = None,
    log_jsonl: str = "taad_estres_log.jsonl",
    max_rearmes: int = 2,
    ciclos_enfriamiento: int = 2,
) -> dict:
    if banco.mujoco is None:
        raise RuntimeError("Instala mujoco para ejecutar test_mujoco_20pasos.py.")

    model = (
        banco.mujoco.MjModel.from_xml_path(xml_path)
        if xml_path
        else banco.mujoco.MjModel.from_xml_string(banco.XML_MINIMO_6_ACT)
    )
    data = banco.mujoco.MjData(model)

    pos_inicial = [0.6, -0.5, 0.4, 0.0, -0.3, 0.2]
    for j in range(min(int(model.nq), banco.NODOS)):
        data.qpos[j] = pos_inicial[j]
    banco.mujoco.mj_forward(model, data)

    vig = banco.VigilanciaEnlace(
        rearme=banco.RearmeControlado(
            ciclos_enfriamiento=ciclos_enfriamiento,
            max_rearmes=max_rearmes,
        )
    )
    enlace = banco.EnlaceCtrlMujoco(model, data, vig)
    lect = banco.leer_lecturas_mujoco(model, data)

    boot = banco.arrancar_hardware_taad(
        lect,
        {k: 20.0 for k in banco.FAMILIAS_ARRANQUE},
        lambda _v: enlace.escribir_cero(),
    )
    vig.armar_desde_boot(boot)
    print(f"BOOT: ok={boot.ok} motivo={boot.motivo}")

    a_act, d_act = list(boot.a), list(boot.deriva)
    trazas = []

    for paso in range(1, 21):
        calores = [85.0 if paso == 6 else 30.0] + [20.0] * (banco.NODOS - 1)
        derivas = [3.1] + [0.0] * (banco.NODOS - 1) if paso == 13 else list(d_act)

        ok, mot = enlace.aplicar_paso(a_act, derivas, calores)
        rearme_info = "-"
        if not ok:
            intentos = []
            for _ in range(vig.rearme.ciclos_enfriamiento + 1):
                r_ok, r_mot, r_boot = vig.intentar_rearme(
                    lect,
                    {k: 35.0 for k in banco.FAMILIAS_ARRANQUE},
                    lambda _v: enlace.escribir_cero(),
                )
                intentos.append(r_mot)
                if r_ok and r_boot is not None:
                    a_act, d_act = list(r_boot.a), list(r_boot.deriva)
                    ok, mot = enlace.aplicar_paso(a_act, d_act, [35.0] * banco.NODOS)
                    break
            rearme_info = " -> ".join(intentos)

        banco.mujoco.mj_step(model, data)
        lect = banco.leer_lecturas_mujoco(model, data)
        ctrl_snap = [round(float(data.ctrl[i]), 4) for i in enlace.indices]
        fila = {
            "paso": paso,
            "ok": ok,
            "motivo": mot,
            "rearme": rearme_info,
            "ctrl": ctrl_snap,
        }
        trazas.append(fila)
        print(f"p{paso:02d}: ({ok},{mot}) rearme=[{rearme_info}] ctrl={ctrl_snap}")

    with open(log_jsonl, "w", encoding="utf-8") as fh:
        for fila in trazas:
            fh.write(json.dumps(fila) + "\n")

    resumen = vig.caja.resumen()
    print("RESUMEN:", resumen, "| rearmes:", vig.rearme.rearmes_hechos, "| log:", log_jsonl)
    return {
        "resumen": resumen,
        "rearmes": vig.rearme.rearmes_hechos,
        "log_jsonl": log_jsonl,
        "trazas": trazas,
    }


if __name__ == "__main__":
    ejecutar_20_pasos_estrés()


def ejecutar_prueba_agotado_rearmes(xml_path: str | None = None) -> dict:
    """Verifica que tras max_rearmes=1 el sistema bloquea con AGOTADO_REARMES."""
    if banco.mujoco is None:
        raise RuntimeError("Instala mujoco para ejecutar esta prueba.")

    model = (
        banco.mujoco.MjModel.from_xml_path(xml_path)
        if xml_path
        else banco.mujoco.MjModel.from_xml_string(banco.XML_MINIMO_6_ACT)
    )
    data = banco.mujoco.MjData(model)
    banco.mujoco.mj_forward(model, data)

    vig = banco.VigilanciaEnlace(
        rearme=banco.RearmeControlado(
            ciclos_enfriamiento=1,
            max_rearmes=1,
        )
    )
    enlace = banco.EnlaceCtrlMujoco(model, data, vig)
    lect = banco.leer_lecturas_mujoco(model, data)

    boot = banco.arrancar_hardware_taad(
        lect,
        {k: 20.0 for k in banco.FAMILIAS_ARRANQUE},
        lambda _v: enlace.escribir_cero(),
    )
    vig.armar_desde_boot(boot)
    a_act, d_act = list(boot.a), list(boot.deriva)

    motivos_rearme = []
    for paso in range(1, 8):
        calores = [90.0 if paso in (2, 5) else 25.0] + [20.0] * (banco.NODOS - 1)
        ok, mot = enlace.aplicar_paso(a_act, d_act, calores)
        if not ok:
            r_ok, r_mot, r_boot = vig.intentar_rearme(
                lect,
                {k: 30.0 for k in banco.FAMILIAS_ARRANQUE},
                lambda _v: enlace.escribir_cero(),
            )
            motivos_rearme.append((paso, r_ok, r_mot))
            if r_ok and r_boot is not None:
                a_act, d_act = list(r_boot.a), list(r_boot.deriva)
        banco.mujoco.mj_step(model, data)
        lect = banco.leer_lecturas_mujoco(model, data)

    agotado = any(mot == "AGOTADO_REARMES" for _p, _ok, mot in motivos_rearme)
    print("AGOTADO_REARMES test:", {"agotado": agotado, "rearmes_hechos": vig.rearme.rearmes_hechos, "motivos": motivos_rearme})
    return {"agotado": agotado, "rearmes_hechos": vig.rearme.rearmes_hechos, "motivos": motivos_rearme}


def ejecutar_prueba_sensor_congelado(xml_path: str | None = None) -> dict:
    """Verifica que un sensor congelado con salto grande dispara BLOQUEO_3_ACOPLO en arranque."""
    if banco.mujoco is None:
        raise RuntimeError("Instala mujoco para ejecutar esta prueba.")

    model = (
        banco.mujoco.MjModel.from_xml_path(xml_path)
        if xml_path
        else banco.mujoco.MjModel.from_xml_string(banco.XML_MINIMO_6_ACT)
    )
    data = banco.mujoco.MjData(model)
    for j in range(min(int(model.nq), banco.NODOS)):
        data.qpos[j] = 1.2
    banco.mujoco.mj_forward(model, data)

    lect = banco.leer_lecturas_mujoco(model, data)
    # Fuerza un valor fuera de rango para disparar fallo_sensor en el anillo
    lect[banco.FAMILIAS_ARRANQUE[0]] = 25.0

    cero_escrito = []
    boot = banco.arrancar_hardware_taad(
        lect,
        {k: 20.0 for k in banco.FAMILIAS_ARRANQUE},
        lambda v: cero_escrito.append(list(v)),
    )
    bloqueado = (not boot.ok) and boot.motivo.startswith("BLOQUEO_3_ACOPLO")
    print("SENSOR_CONGELADO test:", {"ok": boot.ok, "motivo": boot.motivo, "cero_escrito": bool(cero_escrito)})
    return {"ok": boot.ok, "motivo": boot.motivo, "bloqueado": bloqueado}


def ejecutar_prueba_retardo_bus(xml_path: str | None = None) -> dict:
    """Verifica el arranque con retraso_bus=True y purga de 3 ciclos."""
    if banco.mujoco is None:
        raise RuntimeError("Instala mujoco para ejecutar esta prueba.")

    model = (
        banco.mujoco.MjModel.from_xml_path(xml_path)
        if xml_path
        else banco.mujoco.MjModel.from_xml_string(banco.XML_MINIMO_6_ACT)
    )
    data = banco.mujoco.MjData(model)
    banco.mujoco.mj_forward(model, data)

    enlace = banco.EnlaceCtrlMujoco(model, data, banco.VigilanciaEnlace())
    lect = banco.leer_lecturas_mujoco(model, data)
    cero_escrito = []

    boot = banco.arrancar_hardware_taad(
        lect,
        {k: 25.0 for k in banco.FAMILIAS_ARRANQUE},
        lambda v: cero_escrito.append(list(v)),
        retraso_bus=True,
        ciclos_purga=3,
    )
    print(
        "RETARDO_BUS test:",
        {
            "ok": boot.ok,
            "motivo": boot.motivo,
            "energia_purga": round(boot.energia_purga, 4),
            "cero_escrito": bool(cero_escrito),
        },
    )
    return {
        "ok": boot.ok,
        "motivo": boot.motivo,
        "energia_purga": boot.energia_purga,
    }
