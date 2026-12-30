# TAAD TRIADA

Security and stability software. Bench test phase completed.

Looking for collaborators or laboratories for hardware validation. If you are interested in coordinating a test, please get in touch.



# TAAD

Control determinista de 6 nodos, vigilancia de enlace, caja negra, rearme controlado y banco de pruebas para MuJoCo.

- Autor: José Gómez Miró
- Registro Safe Creative: 2612127917406
- Entorno probado: Python 3 + MuJoCo 4.2.0

## Ejecución de pruebas

```bash
python3 /content/TAAD_repo/test_mujoco_20pasos.py
```

Desde Python / Colab:

```python
import sys
sys.path.insert(0, "/content/TAAD_repo")
import test_mujoco_20pasos as t

t.ejecutar_20_pasos_estrés()
t.ejecutar_prueba_agotado_rearmes()
t.ejecutar_prueba_sensor_congelado()
t.ejecutar_prueba_retardo_bus()
```
