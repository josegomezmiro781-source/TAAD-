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
