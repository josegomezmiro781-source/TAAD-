"""Pruebas de cierre para capas 2, 3 y 5 (sin requerir MuJoCo)."""

from pathlib import Path
import tempfile

import taad_limites as limites
import taad_nucleo as nucleo
import taad_persistencia as persistencia


def test_flujo_nucleo_limites_y_persistencia() -> None:
    salidas = []
    umbrales = {k: 20.0 for k in nucleo.FAMILIAS_ARRANQUE}
    lecturas = {k: 1.0 for k in nucleo.FAMILIAS_ARRANQUE}

    boot = limites.arrancar_con_limites(lecturas, umbrales, salidas.append)
    assert boot.ok and boot.motivo == "BOOT_OK"
    assert len(salidas) == 1

    res = limites.acondicionar_consigna([5.0, -5.0, 0.0, 0.0, 0.0, 0.0], [0.0] * 6)
    assert res.saturado and res.limitado_tasa
    assert res.valores == (0.05, -0.05, 0.0, 0.0, 0.0, 0.0)

    caja = nucleo.RegistroCajaNegra()
    caja.registrar(1, "OK", [25.0] * 6, [0.0] * 6)
    caja.registrar(2, "CORTE_TERMICO", [85.0] * 6, [0.0] * 6)

    with tempfile.TemporaryDirectory() as tmp:
        sesion = persistencia.crear_sesion_jsonl(Path(tmp))
        n_ev = sesion.volcar_caja_negra(caja, metadatos={"modo": "cierre"})
        assert n_ev == 2
        lineas = sesion.ruta_jsonl.read_text(encoding="utf-8").strip().splitlines()
        assert len(lineas) == 3  # 1 resumen + 2 eventos


if __name__ == "__main__":
    test_flujo_nucleo_limites_y_persistencia()
    print("test_capas.py OK")
