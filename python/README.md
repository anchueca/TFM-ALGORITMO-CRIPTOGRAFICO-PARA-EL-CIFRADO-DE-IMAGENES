# Herramientas de análisis y cifrado (Python)

Este directorio agrupa la parte analítica del proyecto: generación de mapas caóticos, estudio del CML, curvas de Lyapunov, pruebas estadísticas y validación del cifrado de imágenes.

Los scripts originales se mantienen intactos. Para ejecutar todo el conjunto sin tocar cada archivo individual, se usa el lanzador global en la raíz de `python/`:

```bash
cd python
./run_all.sh --help
```

---

## Lanzador global

El script `run_all.sh` permite ejecutar los análisis de golpe en modo no interactivo:

```bash
./run_all.sh
./run_all.sh --only bifurcacion,lyapunov
./run_all.sh --stats ./repositorio/set3/lena3.jpg
./run_all.sh --output-dir ./python/results
```

Características importantes:

- usa `MPLBACKEND=Agg` para evitar dependencias de interfaz gráfica
- conserva los `run.sh` originales sin modificarlos
- guarda los logs en un directorio de salida configurable
- admite ejecución parcial por nombre o batería completa

---

## Mapa caótico por defecto

El modelo por defecto del proyecto es el mapa de coseno-coseno. El selector central en `chaos_generator/Chaos_Generator.py` reconoce aliases como:

- `cosine-cosine`
- `cosine_cosine`
- `coseno-coseno`
- otros nombres equivalentes

Si no se pasa un mapa explícito, la ejecución usa la opción cosine-cosine por defecto.

---

## 1. Mapas unidimensionales (1D)

Estos scripts exploran la dinámica básica de funciones caóticas y sirven como referencia para comparar la evolución del CML.

- `chaos_generator/`
  - `Chaos_Generator.py`: selector central de mapas caóticos
  - `run.sh`: ejecuta una simulación visual de referencia
- `bifurcacion/`
  - `bifurcacion.py`: diagrama de bifurcación
  - `run.sh`: ejecución rápida del caso por defecto
- `lyapunov/`
  - `lyapunov.py`: cálculo del exponente de Lyapunov
  - `run.sh`: gráfica del exponente por defecto
- `plot/`
  - `plot.py`: visualización de sensibilidad a condiciones iniciales
  - `run.sh`: ejecución directa del ejemplo de referencia

---

## 2. Coupled Map Lattice (CML)

Estos scripts modelan la dinámica acoplada que se usa en el cifrado.

- `coupled_map/`
  - `coupled_map.py`: lógica del CML y del autómata celular de 16 bits
  - `run.sh`: evolución temporal de las celdas
- `coupled_lyapunov/`
  - `coupled_lyapunov.py`: exponente de Lyapunov del CML
- `cml_analysis/`
  - `cml_analysis.py`: análisis completo del comportamiento del CML
- `cml_spectrum/`
  - `cml_spectrum.py`: espectro completo de exponentes de Lyapunov y métricas asociadas
- `coupled_lyapunov_diagram/`
  - `coupled_lyapunov_diagram.py`: mapa de calor en parámetros
- `cml_evolution/`
  - `cml_evolution.py`: evolución espacio-tiempo del sistema

---

## 3. Pruebas estadísticas y criptográficas

- `nist_tests/`
  - `nist_tests.py`: suite NIST SP 800-22
- `local_entropy/`
  - `local_entropy.py`: entropía local de Shannon
- `key_sensitivity/`
  - `key_sensitivity.py`: sensibilidad de la clave
- `differential_analysis/`
  - `differential_analysis.py`: NPCR, UACI y análisis diferencial
- `stats.py`
  - evaluación global de imágenes cifradas y métricas de aleatoriedad

---

## Ejecución directa por subcarpeta

Cada carpeta cuenta con su propio `run.sh` si se quiere probar un análisis concreto de forma individual:

```bash
cd python/cml_spectrum
./run.sh

cd python/local_entropy
./run.sh --image /ruta/a/imagen_cifrada.png

cd python/key_sensitivity
./run.sh
```

---

## Nota sobre la validación

Para validar la suite completa sin abrir ventanas interactivas, se recomienda usar el lanzador raíz:

```bash
cd python
./run_all.sh
```

Esto mantiene los scripts originales sin tocar y centraliza la ejecución del conjunto completo del proyecto.
