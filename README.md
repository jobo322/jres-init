# JRESInit

Inicialización guiada por física y ajuste complejo (`VARPRO`) para tripletes de primer orden en la matriz híbrida $(t_1, F_2)$ de experimentos 2D J-resueltos.

Consulta [PLAN_ENTRENAMIENTO.md](PLAN_ENTRENAMIENTO.md) para los fundamentos matemáticos, la arquitectura y la estrategia de entrenamiento.

## Organización recomendada (Opción 1)

- **GitHub (este repositorio):** código (`jres/`, `tests/`), configuración (`config.toml`, `pyproject.toml`), documentación y notebooks (`notebooks/`).
- **Google Drive (`triplet-finder/`):** datos experimentales (`.npz`), priors de literatura (`NH_biliares_JRES.json`), ejecuciones de entrenamiento (`runs/`) y checkpoints (`.pt`).
- **Entorno virtual fuera de Drive y del repo:** por ejemplo `~/.venvs/jres-init`.

## Uso local (Mac M1 / Linux)

```bash
python3.12 -m venv ~/.venvs/jres-init
source ~/.venvs/jres-init/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
```

### Prueba rápida con pesos piloto

```bash
python -m jres.simulate demo.npz --seed 42 --origin 1250 --singlet
python -m jres.predict demo.npz --checkpoint examples/pilot.pt --count 1 --fit-singlet --out resultado.json --device auto
```

## Entrenamiento en Google Colab

Abre `notebooks/train_colab.ipynb` en Google Colab (con aceleración GPU opcional). El notebook:

1. Monta Google Drive (`/content/drive/MyDrive/triplet-finder`).
2. Clona este repositorio en `/content/jres-init` y lo instala en modo editable.
3. Ejecuta las pruebas automáticas y comprueba si hay GPU (`cuda`) disponible.
4. Lanza el entrenamiento por etapas guardando `last.pt`, `best.pt` y `metrics.jsonl` directamente en Drive (permite reanudar con `--resume` si la sesión se desconecta).
5. Ejecuta la evaluación comparativa contra el inicializador físico (`jres.evaluate`).
