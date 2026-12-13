# Evaluación Python del artículo

[`stats.py`](stats.py) es el único script de evaluación Python. Ejecuta las
pruebas y métricas presentadas en el artículo: recuperación exacta, entropía,
correlación horizontal/vertical/diagonal, chi-cuadrado, NPCR/UACI, sensibilidad
por segmentos de clave y tiempos CUDA.

Compila primero el ejecutable CUDA y luego instala las dependencias:

```bash
pip install -r python/requirements.txt
```

Ejecuta la campaña completa sobre las cuatro imágenes del artículo:

```bash
.env/bin/python python/stats.py
```

Para una comprobación rápida de una sola imagen:

```bash
.env/bin/python python/stats.py --images repositorio/set3/lena3.tif \
  --warmups 0 --repeats 1 --diff-trials 1 --key-flips 1
```

JSON, CSV y tablas LaTeX se guardan en `python/results/article_suite/`.
Usa `--help` para cambiar las imágenes, el ejecutable, los parámetros o la
carpeta de resultados. Las pruebas estadísticas son evidencia empírica, no
una demostración formal de seguridad.

La única prueba unitaria verifica el cálculo y la exportación de estos
resultados; no necesita GPU:

```bash
PYTHONPATH=python .env/bin/python -m unittest discover -s python/tests -v
```
