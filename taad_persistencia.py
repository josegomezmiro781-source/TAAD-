"""Capa 5 de TAAD: persistencia JSONL y resúmenes fuera del bucle de control."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any


try:
    from . import taad_nucleo as nucleo
except ImportError:
    import taad_nucleo as nucleo

@dataclass(frozen=True)
class SesionPersistencia:
    ruta_jsonl: Path
    sesion_id: str

    def volcar_caja_negra(
        self,
        caja: nucleo.RegistroCajaNegra,
        *,
        metadatos: dict[str, Any] | None = None,
    ) -> int:
        """Escribe los eventos de RegistroCajaNegra en formato JSONL."""
        self.ruta_jsonl.parent.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).isoformat()
        cabecera = {
            "tipo": "resumen_sesion",
            "sesion_id": self.sesion_id,
            "ts_utc": ts,
            "cortes": caja.cortes,
            "ultimo_motivo": caja.ultimo_motivo,
            "ciclo": caja.ciclo,
            "t_max": caja.t_max,
            "der_max": caja.der_max,
            "metadatos": metadatos or {},
        }
        lineas = [json.dumps(cabecera, ensure_ascii=False)]
        for idx, ev in enumerate(caja.eventos):
            fila = {
                "tipo": "evento",
                "sesion_id": self.sesion_id,
                "seq": idx,
                "ts_utc": ts,
                **ev,
            }
            lineas.append(json.dumps(fila, ensure_ascii=False))

        with self.ruta_jsonl.open("a", encoding="utf-8") as fh:
            fh.write("\n".join(lineas) + "\n")
        return len(caja.eventos)


def crear_sesion_jsonl(directorio: str | Path, prefijo: str = "taad_sesion") -> SesionPersistencia:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    sesion_id = f"{prefijo}_{stamp}"
    ruta = Path(directorio) / f"{sesion_id}.jsonl"
    return SesionPersistencia(ruta_jsonl=ruta, sesion_id=sesion_id)
