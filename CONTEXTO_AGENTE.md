# Contexto para continuar la implementación — JRESInit (Ácidos biliares conjugados)

Este documento resume el estado actual del proyecto, los hallazgos clave extraídos de `chatgpt-conversation.json` y `NH_biliares_JRES.json`, y el plan técnico exacto para continuar con la implementación del **generador jerárquico** y el **estudio de identificabilidad**.

## 1. Objetivo científico

Detectar, inicializar y cuantificar de **1 a 6 tripletes NH de primer orden** de ácidos biliares conjugados directamente en la **matriz híbrida compleja $(t_1, F_2)$** de un experimento RMN 2D J-resuelto, **antes** de la segunda FFT, el módulo, el *shearing*, la simetrización y la ventana seno.

- **Modelo complejo de un triplete:**
  $$H_\theta(t, f) = e^{-Rt} \sum_{s=-1}^{1} \frac{w_s e^{i\,2\pi\,\epsilon\,sJt}}{\gamma + i(f - \nu_0 - sJ)}, \qquad (w_{-1}, w_0, w_{+1}) = (1/4, 1/2, 1/4)$$
  donde $\theta = (\nu_0, J, \gamma, R)$ son los 4 parámetros no lineales y $\epsilon$ es `sign`.
- **Ventaja clave:** la dispersión ya está en el denominador complejo. Las colas dispersivas de señales vecinas se suman linealmente en complejo antes de tomar módulo, y el giro de fase $\pm 2\pi J t_1$ permite separar componentes coincidentes en $F_2$.
- **Refinamiento:** `VARPRO` — en cada paso se resuelven los coeficientes complejos $(c_k)$ por mínimos cuadrados lineales (`numpy.linalg.lstsq`), y SciPy `trf` optimiza los parámetros no lineales con límites físicos.

## 2. Organización actual (Opción 1: GitHub + Drive + Colab)

- **Repositorio Git (código):** `/home/antigravity/jres-init` (rama `main`).
- **Datos (espejo de Google Drive, fuera de Git):** `/home/antigravity/triplet-finder/`
  - Contiene `NH_biliares_JRES.json` (priors digitalizados de literatura).
  - *Nota:* en Drive también existe el respaldo original `triplet-finder/JRESInit/` y `chatgpt-conversation.json`.
- **Entorno virtual (fuera de Git y Drive):** `/home/antigravity/.venvs/jres-init` (Python 3.12, `numpy==2.6.0`, `scipy==1.18.1`, `torch==2.16.0+cpu`, `jres-init==0.1.0` en modo editable).
- **Google Colab:** `notebooks/train_colab.ipynb` clona el repo en `/content/jres-init`, monta `/content/drive/MyDrive/triplet-finder` y guarda checkpoints/métricas en `runs/` dentro de Drive (soporta `--resume`).

## 3. Estado actual del código y pruebas

- **Suite de pruebas:** **11/11 OK** (`python -m unittest discover -s tests -v`).
- **Pesos piloto:** `examples/pilot.pt` (entrenado para **1 triplete** en CPU; ~324k parámetros).
- **Módulos principales:**
  - `config.toml` / `jres/config.py`: malla actual `echoes=64, dt_s=0.005, first_s=0.0, points=256, df_hz=0.25, sign=1`, `slots=1`, `center_limit=16.0`, `j_min=4.0, j_max=10.0, j_step=0.25`, `gamma_min=0.25, gamma_max=2.0`, `rate_min=0.3, rate_max=12.0`.
  - `jres/data.py`: generador sintético **actualmente aleatorio e independiente** (no usa familias químicas ni correlaciones de concentración).
  - `jres/physics.py`: ecuaciones NumPy y PyTorch y reconstrucción diferenciable.
  - `jres/model.py`: rama de filtros físicos (correlación + proyección $S_\perp$) + CNN residual anisotrópica + atención cruzada.
  - `jres/learning.py` / `jres/train.py`: emparejamiento húngaro, pérdidas, entrenamiento por 5 etapas y checkpoints atómicos (`last.pt`, `best.pt`, `metrics.jsonl`).
  - `jres/fit.py` / `jres/predict.py`: refinamiento complejo VARPRO + `--fit-singlet`.
  - `jres/evaluate.py`: comparación directa filtros físicos vs. red + ajuste.
- **Limitación actual en `tests/` y `examples/`:** las consultas múltiples son anónimas (sin identidad química) y los resultados previos (50/50 dentro de 0.25 Hz con singlete estimado conjuntamente) son para **1 triplete**; aún falta validar 6 tripletes solapados y datos experimentales.

## 4. Datos de literatura en `NH_biliares_JRES.json`

Fuentes: **Nagana Gowda et al. (2009)** (*Lipids* 44, 527–535; 800 MHz, 1D homonuclear desacoplado de $\text{CH}_2$, pH 6 ± 0.5, Figs. 2, 3, 4a y Tabla 1) y contraste con **Ijare et al. (2007, 2011)** (360 y 600 MHz).

### Dos familias en 7.8–8.1 ppm

| Familia | Compuesto | Mediana δ (ppm) | Rango (ppm) | FWHM aparente 1D (Hz) |
|---|---|---:|---:|---:|
| Taurina | TCA | 8.010 | 8.007–8.011 | 7.0 |
| Taurina | TDCA | 7.988 | 7.987–7.990 | 8.5 |
| Taurina | TCDCA | 7.979 | 7.975–7.980 | 8.4 |
| Glicina | GCA | 7.927 | 7.926–7.935 | 8.4 |
| Glicina | GDCA | 7.894 | 7.892–7.897 | 9.4 |
| Glicina | GCDCA | 7.860 | 7.856–7.862 | 10.5 |

### Parametrización relativa intrafamiliar
$$\delta_1 = \mu, \qquad \delta_2 = \mu - \alpha D, \qquad \delta_3 = \mu - D$$

- **Taurina (asimétrica):** $\mu \approx 8.010$ ppm, $D \approx 0.0298$ ppm (`0.0284–0.0365`), $\alpha \approx 0.636$ (`0.617–0.655`, `n=2`).
  - Parejas a **600 MHz**: `TCA–TDCA` ≈ 13.3 Hz, **`TDCA–TCDCA` ≈ 7.6 Hz**, `TCA–TCDCA` ≈ 17.9 Hz. (A 600 MHz en estudio independiente de Ijare se observó ~0.012 ppm entre `TDCA` y `TCDCA`.)
- **Glicina (casi equidistante):** $\mu \approx 7.927$ ppm, $D \approx 0.0693$ ppm (`0.0662–0.0753`), $\alpha \approx 0.495$ (`0.475–0.523`, `n=4`).
  - Parejas a **600 MHz**: `GCA–GDCA` ≈ 21.2 Hz, `GDCA–GCDCA` ≈ 21.5 Hz, `GCA–GCDCA` ≈ 41.6 Hz.

### Perfiles de concentración y advertencias importantes
- `figures_3_and_4a.profiles`: **24 perfiles** completos de los 6 compuestos.
- Relación total glicina/taurina $r_{G/T}$: min `0.27`, mediana `2.68`, max `9.28` (comprobado contra Fig. 4a, error relativo mediano 1.4 %).
- **Discrepancia documentada en Gowda (2009):** el texto indica 14/24 muestras con los 6 conjugados, pero al sumar la Tabla 1 y las gráficas salen **10/24**. No fijar una probabilidad rígida de presencia basada solo en ese número.
- **No medidos en estas figuras (`unmeasured_in_these_figures`):** $J_{\text{NH-CH}_2}$, $R_{\text{eco}}$, $\phi_0$, y el ancho individual de cada componente en JRES. Mantener provisionalmente $J \in [4, 10]$ Hz y $R \in [0.3, 12]\ \text{s}^{-1}$, pero **explorar anchos más grandes** ($\gamma = \text{FWHM}/2$ hasta ~3–6.5 Hz) además de líneas estrechas.
- **Malla espectral:** `points=256` a `0.25 Hz` solo cubre 64 Hz. Para 7.8–8.1 ppm se necesitan ~720 Hz/0.25 (=720 pts a 600 MHz) o ~960 pts (a 800 MHz). Se recomienda **`points=1024`** a `0.25 Hz/pt` en una configuración específica de ácidos biliares.

## 5. Próximos pasos concretos para el siguiente agente

1. **Implementar el generador jerárquico** (p. ej. `jres/bile_acids.py` o integración en `jres/data.py`) que cargue `NH_biliares_JRES.json` (ruta configurable por argumento/env var):
   - Desplazamiento global $\Delta_{\text{global}}$ + desplazamiento por familia $\Delta_{\text{familia}}$ + separaciones intrafamiliares $(\mu, D, \alpha)$ basadas en las trazas (especialmente trazas completas 1 y 5, con perturbación cautelosa).
   - Remuestreo de los 24 perfiles completos de concentración + perturbaciones de respuesta por NH.
   - Mantener una **fracción de simulaciones generales/aleatorias** para evitar que la red memorice solo 5 trazas / 24 perfiles.
   - Explorar $J$ y $R$ por familia + variación individual, y sensibilidad a $\gamma$ estrecho y ancho.
2. **Crear configuración específica** (p. ej. `config_biliares.toml`) para 600/800 MHz (`points=1024`, `slots=6`, rango de `gamma` ampliado, `center_limit` acorde).
3. **Ejecutar el estudio de identificabilidad (Monte Carlo)** *antes* de entrenar a gran escala:
   - Especialmente el par cercano **`TDCA–TCDCA` (~7.6 Hz a 600 MHz)** y mezclas completas de 4 y 6 tripletes.
   - Medir precisión y tasa de convergencia de `VARPRO` complejo y cuándo conviene compartir $J$ o $\gamma$ dentro de cada familia.
4. **Preparar el entrenamiento en Colab:** actualizar `notebooks/train_colab.ipynb` para usar el generador jerárquico y `config_biliares.toml`, y eventualmente evolucionar las 6 consultas anónimas a 6 consultas con identidad química (`TCA, TDCA, TCDCA, GCA, GDCA, GCDCA`).
5. **Validar con pruebas unitarias:** asegurar reproducibilidad por semilla, límites físicos válidos y compatibilidad con `read_sample` / `write_sample` / `train.py`.
