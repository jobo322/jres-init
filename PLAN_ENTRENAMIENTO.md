# JRESInit · Plan de entrenamiento y uso

**Objetivo.** Estimar valores iniciales de uno a seis tripletes de primer orden en una región de la matriz compleja $(t_1,F_2)$ y refinarlos simultáneamente. El criterio principal es la recuperación de parámetros después del ajuste, en especial el error de amplitud de las señales débiles.

El ZIP incluye código, configuración, pruebas y pesos piloto para **un triplete**. Las consultas múltiples representan candidatos sin identidad química. Para asignar los seis tripletes de ácidos biliares hacen falta patrones o etiquetas experimentales. Los intervalos incluidos son ejemplos en Hz.

## 1. Primera ejecución en un Mac M1

Abre Terminal en la carpeta `JRESInit` descomprimida, donde están `config.toml` y `pyproject.toml`. Usa Python 3.11 o 3.12 nativo para Apple Silicon. Si tienes 3.11, cambia el primer comando a `python3.11 -m venv .venv`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
```

Las dependencias son PyTorch, NumPy y SciPy. El paquete funciona desde la raíz con `python -m jres.…`. Puedes abrir esa carpeta en Codex Desktop o VS Code. En cada sesión nueva, vuelve a activar el entorno.

### Prueba sin entrenar desde cero

```bash
python -m jres.simulate demo.npz --seed 42 --origin 1250 --singlet
python -m jres.predict demo.npz --checkpoint examples/pilot.pt --count 1 --fit-singlet --out resultado.json --device cpu
```

El primer comando imprime los parámetros verdaderos. El segundo ajusta también el singlete a partir de la señal, sin usar su anotación. Compara `initial` y `refined`. En la prueba de CPU, el centro simulado fue 1258,7666 Hz y el estimado final 1258,7752 Hz. El acoplamiento pasó de una estimación inicial de 6,8097 Hz a 6,6319 Hz, con un valor verdadero de 6,6333 Hz.

Para comparar contra la inicialización física sin pesos aprendidos, ejecuta el mismo ejemplo.

```bash
python -m jres.predict demo.npz --physical --count 1 --fit-singlet --out fisica.json
```

**Dispositivos.** `--device auto` busca CUDA, luego MPS y después CPU. Usa `--device mps` para probar Metal. Si tu versión de PyTorch encuentra una operación sin soporte, ejecuta con `--device cpu`. Para reducir memoria al entrenar, comienza con `--batch 2` o `--batch 4`. El ajuste de SciPy siempre corre en CPU. Esta entrega se verificó con Python 3.12, PyTorch 2.8.0 CPU, NumPy 2.3.5 y SciPy 1.17.0 en Linux. Queda pendiente medir el rendimiento en MPS.

## 2. Preparación de datos

Transforma únicamente $t_2$ y conserva ambos canales complejos. Trabaja antes de la segunda FFT, el módulo, el shearing y la simetrización. El perfil actual corresponde a una lorentziana compleja. En la primera validación usa FID suficientemente decaído, sin ventana seno, con el retardo instrumental corregido y una misma escala para todos los ecos. La fase constante se estima junto con la amplitud.

El archivo `.npz` representa una región por adquisición. Puedes generarlo en Python a partir de tus matrices real e imaginaria.

```python
import numpy as np

def exportar_region(ruta, real, imaginaria, t1_s, f2_hz):
    y = np.asarray(real, dtype=np.float64) + 1j * np.asarray(imaginaria, dtype=np.float64)
    np.savez_compressed(
        ruta,
        signal=y,
        t1_s=np.asarray(t1_s, dtype=np.float64),
        f2_hz=np.asarray(f2_hz, dtype=np.float64),
    )
```

| Clave | Forma | Convención |
|---|---|---|
| `signal` | `[T,F]` | Compleja. Una fila por eco. Obligatoria |
| `t1_s` | `[T]` | Tiempo total de evolución del eco en segundos, incluyendo el tiempo inicial |
| `f2_hz` | `[F]` | Hz, ascendente o descendente. La lectura reordena también las columnas |
| `origin_hz` | Escalar opcional | Por defecto se toma el punto de índice `F//2` del eje ascendente |
| `labels` | `[N,4]` | Solo para entrenamiento supervisado. Columnas centro absoluto en Hz, J en Hz, semiancho en Hz y R en s⁻¹ |
| `singlets` | `[M,3]` | Opcional. Centro absoluto, semiancho y R conocidos de cada singlete vecino |
| `coefficients` | `[N]` | Verdad compleja guardada por el simulador para inspección. Se excluye de la predicción |

Para un ejemplo negativo usa `labels=np.empty((0, 4))`. Convierte ppm a Hz multiplicando por la frecuencia del espectrómetro en MHz y mantén la misma referencia al etiquetar los centros. Pasar de un eje descendente a uno ascendente invierte el orden de columnas. El signo de la evolución compleja debe verificarse aparte con un patrón.

### Configuración inicial

| Variable | Valor incluido | Interpretación |
|---|---:|---|
| `echoes`, `dt_s`, `first_s` | 64, 0,005, 0 | Tiempos de 0 a 0,315 s |
| `points`, `df_hz` | 256, 0,25 | Frecuencias relativas de −32 a +31,75 Hz |
| `sign` | +1 | La lateral de mayor frecuencia gira con $+J$ |
| `center_limit` | 16 | Margen de búsqueda de ±16 Hz desde el origen |
| `j_min`, `j_max`, `j_step` | 4, 10, 0,25 | Intervalo inicial y paso del banco de filtros |
| `gamma_min`, `gamma_max` | 0,25 a 2 | Semiancho de absorción en Hz |
| `rate_min`, `rate_max` | 0,3 a 12 | Decaimiento entre ecos en s⁻¹ |
| `filter_gamma`, `filter_rate` | 0,6 y 3 | Referencias fijas de los filtros físicos |

La configuración presupone espaciado uniforme y ecos completos. `j_max` debe quedar por debajo de $1/(2\Delta t_1)$. Deja margen en ambos bordes de $F_2$ para incluir las laterales. Si necesitas otra malla, edita una copia de `config.toml` y pásala a `simulate`, `train` o `predict --physical` con `--config`. El checkpoint guarda su propia malla y la comprueba al leer el archivo. Los pesos piloto se limitan a la adquisición de ejemplo. Para una malla o convención distinta, entrena desde cero con los parámetros correspondientes.

## 3. Modelo y ajuste

Para $\theta=(\nu_0,J,\gamma,R)$, se modela cada triplete con

$$
H_\theta(t,f)=e^{-Rt}\sum_{s=-1}^{1}
\frac{w_s e^{i\,2\pi\,\epsilon\,sJt}}{\gamma+i(f-\nu_0-sJ)},
\qquad (w_{-1},w_0,w_{+1})=(1/4,1/2,1/4).
$$

$\epsilon$ es `sign`. En el ajuste global $S=\sum_k c_k H_{\theta_k}+\sum_l d_l G_l+\eta$, donde $G_l$ representa un singlete y $\eta$ el ruido. Los coeficientes complejos se calculan en la escala original. $A_0=|c|$ y $\phi_0=\arg(c)$ en radianes. En esta convención, la integral de absorción del triplete aislado extrapolado a $t_1=0$, con la fase corregida y en un eje infinito, vale $\pi A_0$. Para convertirla a concentración se necesita calibración experimental.

1. **Normalización.** Se divide la región por un máximo de módulo común. El ajuste final recibe los datos originales.
2. **Rama física.** Se correlaciona la señal con rotaciones amortiguadas a $0,\pm J$ y perfiles lorentzianos complejos. Se alinean las posiciones $\nu_0,\nu_0\pm J$ mediante interpolación. Se conserva una segunda vista $S_\perp=S-u(u^H S)$ con $u$ exponencial normalizada a la tasa de referencia. Esta proyección atenúa la contribución estacionaria que coincide con $u$. Un singlete con otro decaimiento puede dejar residuo.
3. **Rama aprendida.** La CNN recibe real e imaginaria originales y proyectadas junto con el tiempo normalizado. Usa convoluciones anisotrópicas, bloques residuales, GroupNorm, SiLU y dilataciones temporales 1, 2, 4 y 8. Conserva la resolución de frecuencia.
4. **Fusión.** Se combinan las características en las tres posiciones del triplete con ocho mapas físicos y coordenadas. Un mapa sobre $(J,\nu_0)$ parte de la respuesta de las laterales. La red aprende una corrección a ese mapa.
5. **Consultas.** Se priorizan máximos locales y se suprimen duplicados cercanos. Entre una y seis consultas aprenden mediante atención cruzada de cuatro cabezas. Predicen presencia, ajustes continuos del centro y J, semiancho y tasa de decaimiento. Los candidatos se emparejan con las etiquetas mediante el algoritmo húngaro.
6. **Refinamiento.** En cada iteración se resuelven conjuntamente los coeficientes complejos mediante `numpy.linalg.lstsq`. SciPy optimiza las variables no lineales mediante región de confianza reflectiva (`trf`), lo que permite imponer límites físicos. Con `--max-nfev 0` solo se calculan los coeficientes lineales.

La versión compacta tiene 324 422 parámetros para una consulta y 324 902 para seis. La función de pérdida suma regresión Smooth L1, presencia mediante entropía cruzada binaria, supervisión del mapa con peso 0,25 y error relativo cuadrático de reconstrucción con peso 0,2. La pérdida de reconstrucción usa la máscara de tripletes verdaderos y puede incorporar formas conocidas de singletes. Se resuelve un sistema real regularizado con $10^{-5}$ para permitir derivadas estables. El ajuste final opera directamente en complejo y reporta rango y condicionamiento.

## 4. Entrenamiento por etapas

### Comprobar la instalación

```bash
python -m jres.train --out runs/prueba --epochs 5 --steps 2 --validation-steps 1 --batch 2 --device cpu
```

Este recorrido prueba la generación dinámica, el cálculo de gradientes y el guardado. Para reproducir el tamaño del entrenamiento piloto usa `--epochs 10 --steps 45 --batch 4 --validation-steps 12` con una carpeta nueva. Los pesos incluidos corresponden a la época 6, que minimizó la pérdida de validación de esa ejecución. Pueden existir diferencias numéricas entre equipos.

### Entrenar con una y con seis consultas

```bash
python -m jres.train --out runs/uno --slots 1 --epochs 30 --steps 100 --batch 4 --validation-steps 25 --device auto
python -m jres.train --out runs/seis --slots 6 --init runs/uno/best.pt --epochs 40 --steps 150 --batch 4 --validation-steps 25 --learning-rate 0.0003 --device auto
```

También puedes iniciar la segunda ejecución con `--init examples/pilot.pt`. Cambiar el número de consultas conserva el encoder y la fusión e inicializa las consultas adicionales con pequeñas perturbaciones. Debes entrenarlas antes de evaluar mezclas. Cada etapa ocupa aproximadamente una quinta parte de las épocas solicitadas. Las cantidades de épocas y lotes son un punto de partida.

| Etapa | Generación | Qué revisar |
|---|---|---|
| 1 | Un triplete, fase cero, SNR 100 | Centro, signo y escala de J |
| 2 | Fase uniforme, SNR entre 3 y 60 y ejemplos negativos | Error de fase circular y falsos positivos |
| 3 | Posible singlete con fase independiente, a 0,6–5 Hz del primer triplete | Recuperación del triplete débil y sesgo de amplitud |
| 4 | De uno al máximo de consultas, con amplitudes y decaimientos independientes | Detección, duplicados, pares omitidos |
| 5 | Pares cercanos más frecuentes y SNR entre 1 y 60 | Robustez frente al solapamiento y al ruido |

La SNR usa como referencia la mediana de las alturas ideales de las laterales en el eco cero y la desviación estándar por canal. Los negativos se generan desde la etapa 2 con probabilidad 0,10. El ruido es gaussiano complejo independiente. Se usa AdamW con recorte de gradiente. La validación sintética utiliza una semilla independiente, las mismas regiones en cada época y dificultad de etapa 5.

### Continuar una ejecución

```bash
python -m jres.train --out runs/seis --resume --device auto
```

Si ya alcanzaste el límite, usa `--resume --epochs 60` para llegar a 60 épocas totales. Al ampliarlo se redistribuye el calendario de etapas de las épocas restantes según el nuevo total. `--resume` restaura el modelo, AdamW, la configuración y el historial del último cierre de época. `--init` abre una ejecución independiente con optimizador nuevo. Usa una carpeta de salida distinta para cada experimento.

| Archivo | Para qué sirve |
|---|---|
| `last.pt` | Reanudar después de una interrupción |
| `best.pt` | Inferencia y transferencia desde la menor pérdida de validación |
| `metrics.jsonl` | Historial por época, con entrenamiento, validación y segundos |

`mae_center`, `mae_j`, `mae_gamma` y `mae_rate` son errores absolutos medios de las propuestas emparejadas antes del ajuste. Para `recall_025` y `precision_025` se exige presencia de al menos 0,5 y errores simultáneos de centro y J de hasta 0,25 Hz. Los denominadores son el número de tripletes reales y el de candidatos declarados, respectivamente.

## 5. Predicción y cuantificación

```bash
python -m jres.simulate mezcla.npz --count 6 --seed 77
python -m jres.predict mezcla.npz --checkpoint runs/seis/best.pt --threshold 0.5 --out mezcla.json
```

- Para conocer el rendimiento cuando sabes cuántos tripletes hay, usa `--count 6`. Esto fuerza los seis candidatos de mayor puntuación, incluso cuando algunos son débiles. Para estimar cuántos hay, omite `--count` y calibra `--threshold` con mezclas etiquetadas.
- Por defecto se usan las formas de `singlets` presentes en el archivo y solo se estiman sus coeficientes complejos. Con `--ignore-singlets` se omiten esas formas. Con `--fit-singlet` se estima un singlete adicional a partir del residuo de los tripletes iniciales y se refinan conjuntamente su centro, ancho, decaimiento y coeficiente. Esta opción asume la presencia de un singlete y omite las anotaciones de singletes.
- Cada triplete conserva su identificador `candidate` entre estimación inicial y final, aunque los resultados se ordenan por centro. `presence_score` corresponde al inicializador. `relative_residual` es la razón de normas complejas del residuo y los datos.
- Revisa `success`, `message`, `nfev`, `linear_rank` y `condition`. Dos perfiles casi idénticos pueden dar coeficientes inestables. Un ajuste puede converger a una solución incorrecta, especialmente cuando se omiten señales vecinas o varias propuestas cubren el mismo multiplete.

## 6. Validación por comparación directa

Ejecuta en los mismos datos simulados el inicializador físico y la red, seguidos del mismo ajuste. Estos ensayos fijan el número de tripletes y miden por separado la calidad inicial y la final.

```bash
python -m jres.evaluate examples/pilot.pt --samples 32 --seed 923 --singlet none
python -m jres.evaluate examples/pilot.pt --samples 32 --seed 923 --singlet known
python -m jres.evaluate examples/pilot.pt --samples 32 --seed 923 --singlet unknown
python -m jres.evaluate examples/pilot.pt --samples 32 --seed 923 --singlet estimate
python -m jres.evaluate examples/pilot.pt --samples 50 --seed 27721 --singlet estimate
python -m jres.evaluate runs/seis/best.pt --samples 50 --count 6 --seed 331 --singlet none
```

### Resultados de la ejecución piloto en CPU

Un acierto exige que **ambos errores**, centro y J, sean como máximo 0,25 Hz. Las tres filas de interferencia con semilla 923 comparten las mismas señales. El número de tripletes se fijó en uno. El error de amplitud es la mediana del error porcentual absoluto de la red después de refinar.

| Caso sintético | Filtros iniciales | Red inicial | Filtros + ajuste | Red + ajuste | Error de amplitud |
|---|---:|---:|---:|---:|---:|
| Aislado, 923 | 32/32 | 25/32 | 32/32 | 32/32 | 0,34 % |
| Singlete con forma conocida, 923 | 32/32 | 32/32 | 32/32 | 32/32 | 0,20 % |
| Singlete presente y omitido del ajuste, 923 | 32/32 | 32/32 | 10/32 | 10/32 | 128,87 % |
| Singlete estimado conjuntamente, 923 | 32/32 | 32/32 | 32/32 | 32/32 | 0,18 % |
| Singlete estimado conjuntamente, 27721 | 45/50 | 42/50 | 50/50 | 50/50 | 0,50 % |

En la última serie el error medio absoluto final de la red fue 0,0063 Hz en el centro y 0,0049 Hz en J. La mediana de evaluaciones del optimizador fue 9 con ambos métodos. Estos datos muestran el efecto de modelar la interferencia. La red piloto aún tiene que demostrar una ventaja sobre los filtros solos en mezclas exigentes. Los resultados sintéticos comparten el modelo matemático del ajuste. La prueba automática de seis señales usa tripletes separados y sin ruido. El rendimiento con seis señales solapadas queda por validar.

### Validación experimental y ajuste fino

1. Reserva conjuntos separados por muestra, lote o sesión de adquisición antes de extraer las regiones. Mantén todas las réplicas de la misma muestra en una sola partición.
2. Mide patrones aislados, blancos y mezclas con amplitudes de referencia. Comprueba el signo, las unidades, el espaciado y la forma de línea. Estima intervalos realistas de centro, J, ancho y decaimiento para actualizar la configuración.
3. Exporta un `.npz` por región con `labels`, incluyendo los negativos. Coloca las regiones de entrenamiento en `datos/train`, las de validación en `datos/val` y reserva `datos/test` para la evaluación final. Las dos primeras carpetas se leen directamente, sin subcarpetas.
4. Si coincide la malla, usa el comando siguiente. Cambia `--slots` y el checkpoint de partida en función del número de candidatos. Se muestrea entrenamiento con reemplazo y se recorre toda la carpeta de validación en cada época.

```bash
python -m jres.train --out runs/real --slots 6 --init runs/seis/best.pt --train-dir datos/train --val-dir datos/val --epochs 15 --steps 60 --batch 4 --learning-rate 0.00005
```

5. Selecciona el umbral de presencia con validación. En la partición final ejecuta `jres.predict` sobre cada región. Compara asignaciones, sesgo de amplitud, error circular de fase, MAE de centro y J, error de ancho y R, percentil 90 del error de amplitud, tasa de convergencia y tiempo por región. Separa los resultados por SNR, distancia al vecino, presencia de señales más intensas y número de tripletes.
6. Si observas residuos sistemáticos, prueba primero la forma de línea del modelo. Para FID truncados o apodizados, incorpora en el simulador y el ajuste la misma adquisición finita y ventana. Las extensiones para Voigt, fase instrumental dependiente de la frecuencia y acoplamiento fuerte quedan como experimentos posteriores. Para identificar químicamente seis compuestos, incorpora estándares anotados y mide la confusión entre identidades.

## 7. Dónde continuar el desarrollo

| Ruta | Contenido |
|---|---|
| `config.toml` y `jres/config.py` | Malla, límites, hiperparámetros y validación |
| `jres/data.py` y `jres/simulate.py` | Simulador, archivos y lotes |
| `jres/physics.py` | Ecuaciones NumPy y PyTorch, reconstrucción diferenciable |
| `jres/model.py` | Filtros, CNN, fusión y atención |
| `jres/learning.py` y `jres/train.py` | Emparejamiento, pérdidas, métricas y entrenamiento |
| `jres/fit.py` y `jres/predict.py` | Proyección variable, interferentes y salida JSON |
| `jres/evaluate.py` y `jres/runtime.py` | Comparación de métodos, dispositivos y checkpoints |
| `tests/test_jres.py` | Pruebas numéricas y de integración |

El primer experimento recomendado es repetir la comparación con tus tiempos de eco, resolución y rangos reales. Conserva el inicializador físico como control durante cada modificación del modelo.
