# Informe de auditoria tecnica y cientifica

**Repositorio:** TFM-ALGORITMO-CRIPTOGRAFICO-PARA-EL-CIFRADO-DE-IMAGENES  
**Fecha de inspeccion:** 2026-11-29  
**Alcance:** lectura estatica del codigo, documentacion, manuscrito y resultados guardados. No se compilo ni ejecuto el cifrador durante esta auditoria.

## Resumen ejecutivo

El repositorio contiene una implementacion CUDA/C++ funcional como pipeline experimental, herramientas Python de analisis dinamico y estadistico, conjuntos de imagenes y un manuscrito extenso en LaTeX. Hay dos campanas de resultados persistidas, incluyendo pruebas de round-trip exacto, estadistica, sensibilidad diferencial y temporizacion.

Sin embargo, la especificacion matematica, los comentarios, el README y el codigo no describen siempre la misma version del algoritmo. La discrepancia mas grave es la copia del estado CA: la expansion de clave produce `2W` bytes para ese segmento, mientras que el orquestador copia `16W` bytes desde el vector host. Ademas, la primera permutacion local se calcula a partir de un buffer que la llamada inicial no llena; el codigo genera `2W` claves CA de 16 bits, pero ordena solo `W`. Estos puntos comprometen reproducibilidad y validez de resultados hasta que se reproduzca la ejecucion con una implementacion corregida y controlada.

Los valores de entropia, correlacion, NPCR y UACI son observaciones descriptivas de las imagenes y parametros ensayados. No demuestran seguridad criptografica. El diseño no implementa autenticacion del ciphertext, el hash de imagen no se verifica como integridad y la derivacion de contrasena no incluye un KDF lento con sal.

## 1. Estado del proyecto y arquitectura

La implementacion principal esta en [`cuda/src`](../cuda/src) y sus interfaces/estructuras en [`cuda/include`](../cuda/include). El ejecutable de consola se construye desde [`cuda/src/main.cu`](../cuda/src/main.cu), que coordina lectura, preprocesamiento, expansion de clave, hash de imagen, cifrado/descifrado y escritura.

- **CUDA/C++:** kernels de CML, CA, conversion de secuencias, ordenacion bitonica, permutaciones, XOR, mezcla global y operaciones auxiliares.
- **Python:** scripts para estudiar mapas caoticos/CML, generar graficas y ejecutar analisis estadisticos y experimentos sobre el binario.
- **Datos:** imagenes de referencia bajo [`repositorio`](../repositorio), con imagenes grises, RGB y de distintas dimensiones.
- **Manuscrito:** [`articulo/cas-dc-template.tex`](../articulo/cas-dc-template.tex), apoyado por figuras y bibliografia bajo `articulo/`.
- **Build/runner:** [`Makefile`](../Makefile) compila; [`compile_and_execute.bash`](../compile_and_execute.bash) recorre las imagenes del repositorio para cifrar y descifrar.

### Flujo del programa

1. La CLI carga la imagen con OpenCV. Para RGB/BGR, la CPU separa los canales en una matriz de una banda con los planos concatenados horizontalmente.
2. En cifrado, `padImageToSquare` crea una matriz cuadrada alineada al tamano de bloque y coloca anchura, altura y bandera de color en los cinco bytes finales. El descifrado recupera esa metadata, recorta el padding y recompone los canales.
3. `calculate_password` deriva segmentos desde SHAKE256 o interpreta una bitstring cruda. El digest SHAKE256 de la imagen procesada produce un estado CA de 16 bits por bloque CML; esos bits tambien se incrustan en LSB de la salida.
4. El pipeline construye una permutacion global basada en CA y permutaciones locales a partir de valores CML. Aplica una confusion inicial, rondas de flujo XOR con permutacion, y una confusion final.
5. La extraccion del mensaje LSB requiere los bits de recuperacion de la insercion para restaurar exactamente los LSB previos antes del descifrado. La CLI acepta ese valor como `RecoveryHex`; la salida no lo almacena de forma efectiva en EXIF.

## 2. Funcionamiento implementado y kernels CUDA

### CML y flujo

`keystream_generation_parallel` lanza un bloque CUDA de 64 threads por segmento CML. `tid == 0` se reserva como sitio auxiliar; los otros 63 threads son sitios activos. Cada hilo evoluciona su estado con el mapa coseno-coseno y su parametro individual, escalado desde la clave al intervalo `[3,7]`. Se comparte estado entre vecinos usando memoria compartida. Los estados de CA de 16 bits se evolucionan una iteracion de Rule 30 por paso CML y controlan los pesos de mezcla; el byte de flujo se obtiene comprimiendo el estado real.

La llamada genera `rows` bytes de flujo por sitio activo despues del transitorio. Los sitios auxiliares mantienen estado adicional. `global_seed_mix_kernel` calcula la media de esas semillas auxiliares y reemplaza cada semilla por la media entre su valor y el promedio global.

### Kernels relevantes

- `keystream_generation_parallel` (`cuda/src/kernels.cu`): evolucion CML, acoplamiento por CA, produccion de flujo y valores para permutacion local.
- `coupled_map` (`cuda/src/kernels.cu`): avanza Rule 30, obtiene pesos desde los bytes del estado CA, mezcla el valor central y sus vecinos, y actualiza la CA mediante XOR con el byte comprimido.
- `generate_automata_chaotic` (`cuda/src/kernels.cu`): divide cada palabra de 32 bits del estado CA en dos claves de 16 bits e inicializa indices.
- `fused_permutation_xor_kernel` (`cuda/src/kernels.cu`): realiza gather de permutaciones de filas/columnas/bloques y, en modo de ronda, permuta el flujo y hace XOR en un solo kernel.
- `global_seed_mix_kernel` (`cuda/src/kernels.cu`): acoplamiento mean-field entre sitios auxiliares.
- `bitonic_sort_shared_kernel`, `batched_bitonic_step_kernel` y kernels de padding/copia (`cuda/src/CudaPermutation.cu`): ordenan claves y devuelven el argsort usado como permutacion.
- `invert_permutations_kernel` y conversion de float/double a byte (`cuda/src/kernels_aux.cu`): inversion de permutaciones y compresion numerica.
- `evolve_16bit_isolated_rule30_1iter` (`cuda/include/automataKernel.cuh`): regla local de Rule 30 con borde circular en una palabra de 16 bits.

Las funciones CUDA para intercalar/desintercalar tambien existen, pero el flujo principal actual usa las funciones equivalentes en CPU.

## 3. Parametros y condiciones de ejecucion

La CLI efectiva acepta:

```text
cipher.out InputPath OutputPath Password Rounds Mode BlockSize AutoSteps TransLen Verbose Bitstring [RecoveryHex]
```

`Mode=1` cifra y `Mode=0` descifra. `Bitstring=1` selecciona clave cruda; de lo contrario, `Password` se expande mediante SHAKE256. `RecoveryHex` es opcional sintacticamente, pero se necesita para garantizar round-trip exacto cuando no hay metadata EXIF utilizable.

Parametros del manuscrito y de las campañas principales: `Rounds=3`, `BlockSize=8`, `AutoSteps=20`, `TransLen=10`, precision simple. Hay diferencias importantes entre la interfaz y lo ejecutado:

- `automata_steps` se parsea y se imprime, pero no se consulta en el camino CUDA del algoritmo.
- `transition_length` se usa en la primera llamada; llamadas posteriores usan `MAX_THREADS/2 = 32`, no el valor del CLI (10 en las campañas).
- `calculate_cml_blocks` usa 63 sitios activos por bloque (`ceil(W/63)`), mientras que el texto general del manuscrito especifica `beta_CML=64` sitios activos y `ceil(N/64)`. El manuscrito tambien usa `ceil(W/63)` en el analisis de clave, por lo que su propia descripcion no es uniforme.
- No se observa validacion completa de rangos de `Rounds`, `BlockSize` y dimensiones. El procesamiento esta escrito para matrices de 8 bits con un canal o tres; profundidad de pixel y otros conteos de canal no se rechazan explicitamente, aunque los kernels tratan el raster como bytes de una sola banda.

## 4. Contraste entre formulacion matematica y CUDA

### Coincidencias parciales

- El mapa coseno-coseno del encabezado CUDA implementa la misma forma funcional que el manuscrito: `|cos(pi * mu * cos(pi * (mu + 3x^2)) * (mu + 3x^2))|`.
- El paso aislado de Rule 30 usa `L XOR (C OR R)`, con envoltura circular de 16 bits, consistente con la regla booleana indicada.
- La especializacion `float` de `convertToBitStream` pliega bytes de la representacion IEEE-754 y coincide con la compresion descrita para precision simple. La especializacion `double` usa otra reduccion de bits; no es la misma ecuacion escrita para float.

### Divergencias y riesgos de implementacion

1. **Lectura fuera del segmento de clave CA.** `calculate_password` crea el segmento CA con `2W` bytes (`W` palabras de 16 bits). `encrypt_image` calcula el tamano como `W * 2 * 8` bytes y copia esa cantidad desde el vector host: lee ocho veces la longitud del segmento. Ademas, `d_automata_state` se interpreta como `W` palabras de 32 bits, cuando el texto de clave especifica `W` estados de 16 bits. La fuente del vector host no contiene los bytes que se copian. Revisar [`cuda/src/aux.cu`](../cuda/src/aux.cu) y [`cuda/src/encryption.cu`](../cuda/src/encryption.cu).

2. **Longitud de argsort CA inconsistente.** `generate_automata_chaotic` escribe dos claves de 16 bits por cada uno de los `W` estados de 32 bits, esto es `2W` claves. La llamada a `batched_gpu_argsort` ordena solo `W` elementos. El manuscrito, en cambio, describe una secuencia de longitud `N` para obtener la permutacion global. Debe definirse primero cual es la representacion CA prevista y ordenar exactamente la secuencia especificada.

3. **Permutacion local inicial derivada de datos no inicializados.** En la primera llamada a `generate_flow_stream_parallel`, se asigna `d_chaotic_values_for_permutation`, pero el puntero local `chaotic_values` permanece nulo. Por ello, esa llamada no escribe los valores caoticos en el buffer. A continuacion, el flujo de cifrado llama a `generate_permutation_block`, que ordena ese buffer para crear la permutacion inicial. El mismo orden de llamadas ocurre al descifrar. Esto hace que la permutacion dependa de contenido previo/no especificado de memoria GPU; debe corregirse o demostrarse otro mecanismo de inicializacion.

4. **Pesos de vecinos intercambiados.** El manuscrito asigna `w- = eta*(1-v2)` al vecino izquierdo y `w+ = eta*v2` al derecho. En CUDA, `r_seed` apunta a `tid-1` (izquierda) y recibe `r_influence = eta*v2`; `l_seed` apunta a `tid+1` (derecha) y recibe `l_influence = eta*(1-v2)`. Con la convencion espacial del manuscrito, las influencias de izquierda/derecha estan intercambiadas.

5. **Transitorios y llamadas adicionales.** Tras la inicializacion, cada generacion de flujo descarta 32 pasos. La tabla y ecuaciones describen un transitorio de 10 en todas las rondas. Ademas, `global_seed_mix_kernel` se ejecuta al final de cada llamada, incluida la llamada inicial usada antes de la permutacion inicial, no solo despues de cada ronda de difusion como se describe en el texto.

6. **Estado hash auxiliar repetido entre bloques.** La primera llamada lee `image_automata_state[blockIdx.x]`; cuando el buffer de valores para permutacion ya no es nulo, las llamadas posteriores leen `image_automata_state[0]` para todos los bloques. El propio manuscrito menciona este comportamiento, pero no concuerda con el modelo de un estado de hash por bloque que continua evolucionando.

7. **Ordenacion estable no garantizada.** El manuscrito especifica desempate estable por indice original. Los comparadores CUDA comparan solo los valores y no incluyen el indice como segundo criterio. Para claves CA de 16 bits, los empates son posibles; la permutacion resultante puede depender del orden de la red bitonica y de detalles de implementacion.

8. **La semantica de hash/integridad es limitada.** El digest SHAKE256 se calcula sobre la imagen acolchada y sus palabras se usan como estados CA y bits LSB. El descifrado recupera esos bits para inicializar el flujo; no recalcula SHAKE256 sobre el plaintext ni compara un tag de autenticacion. Esto no es una verificacion de integridad criptografica.

9. **Insercion LSB con posiciones repetidas.** El recorrido no exige posiciones distintas. Si una posicion se repite, una insercion posterior sobrescribe un bit anterior y la extraccion secuencial con bits de recuperacion no garantiza reconstruir el mensaje ni el ciphertext exactos. El manuscrito describe esta limitacion; no se ve una deteccion/rechazo de colisiones.

## 5. Dependencias y compilacion

El [`Makefile`](../Makefile) compila fuentes `.cu` y `.cpp` con `nvcc`, `-rdc=true`, OpenMP y arquitectura `sm_89`; fija `-ccbin g++-14`. El modo normal usa `-O3` y precision `float` por defecto. `PRECISION=double` agrega `USE_DOUBLE_PRECISION`; el modo debug cambia las banderas CUDA.

Dependencias nativas observables: CUDA Toolkit/NVCC, GCC 14, OpenCV 4 accesible via `pkg-config`, libexif, OpenSSL (`libssl`/`libcrypto`) y OpenMP/libgomp. Compilacion documentada: `make MODE=normal -j$(nproc)`; debug: `make MODE=debug -j$(nproc)`. La GPU debe soportar la arquitectura objetivo o ajustarse la configuracion de build.

[`python/requirements.txt`](../python/requirements.txt) fija paquetes para analisis: NumPy, OpenCV Python, SciPy, Matplotlib, PyCUDA y otros. Estos requisitos no son necesarios para compilar el binario C++/CUDA, aunque si para la bateria Python.

El README esta desactualizado en puntos de interfaz/toolchain: menciona `g++-12`, SHA-512 aunque el codigo usa SHAKE256, y firmas CLI antiguas que no incluyen los argumentos actuales `Verbose`, `Bitstring` y `RecoveryHex`. La fuente de verdad para CLI es [`cuda/src/cli_helpers.cu`](../cuda/src/cli_helpers.cu).

## 6. Tests y validacion existentes

No se encontro una suite convencional CTest, GoogleTest, Catch2 o pytest que cubra los kernels y contratos del binario.

- [`test_kernel.cu`](../test_kernel.cu) solo imprime `Test`; no verifica comportamiento CUDA.
- [`compile_and_execute.bash`](../compile_and_execute.bash) compila y ejecuta cifrado/descifrado sobre imagenes de `repositorio/`, captura `RecoveryHex` y comprueba codigos de salida, pero no compara pixeles fuente y recuperados.
- [`python/stats.py`](../python/stats.py) es el punto de entrada actual para comprobar round-trip exacto y reproducir las métricas del artículo. Los anteriores `validate_cipher.py` y `run_comprehensive_experiments.py` se retiraron por duplicar esta ruta.
- [`python/tests/test_article_suite.py`](../python/tests/test_article_suite.py) cubre el cálculo mínimo de métricas y la exportación de tablas; no sustituye pruebas de kernels CUDA.
- La antigua suite NIST independiente de Python se retiró al reducir el flujo a las métricas presentadas en el artículo. Sus resultados históricos no son evidencia de que el cifrador CUDA haya superado las 15 pruebas NIST.

## 7. Estado del manuscrito

El borrador [`articulo/cas-dc-template.tex`](../articulo/cas-dc-template.tex) contiene introduccion, trabajos relacionados, modelo CA/CML, ecuaciones de mezcla, compresion, procedimiento de permutacion, embedding LSB, implementacion, metricas y resultados. Incluye tablas/figuras y una bibliografia. Es un borrador sustancial, no una version lista para envio.

Pendientes editoriales verificables:

- `\subsection{Complexity}` esta vacia.
- `\section{Conclusions}` no tiene conclusiones: contiene la tabla de notacion y luego pasa a recursos.
- El abstract y los highlights afirman evaluacion NIST/metricas fuertes. La seccion de resultados dice que NIST no se ejecuto sobre el binario CUDA; existe otra campana archivada que si reporta seis pruebas sobre el raster ciphertext. Hay que reconciliar alcance, fecha y procedencia.
- La tabla de parametros afirma `beta_CML=64`, 20 pasos CA y transitorio 10; el codigo usa 63 sitios activos, no usa `automata_steps` y usa transitorio 32 en llamadas posteriores.
- La definicion matematica debe alinearse con el manejo de estado CA, vecinos, ordenacion y generacion de permutacion local descritos arriba.
- El log LaTeX persistido [`articulo/cas-dc-template.log`](../articulo/cas-dc-template.log) termina con error fatal `Incomplete \\ifnum` y reporta que no produjo PDF. Es evidencia del intento registrado en ese log; requiere una compilacion nueva para confirmar el estado actual del fuente. No hay un PDF del articulo en el directorio inspeccionado.
- Las referencias bibliograficas y figura `fig:rule30` aparecen como indefinidas en ese log, por lo que tambien hay que completar la secuencia de compilacion/bibliografia y revisar avisos.

## 8. Experimentos realizados y resultados registrados

### Campana del 9 de octubre de 2026

Los artefactos de esta campana se retiraron del repositorio (ver addendum); la descripcion historica que sigue conserva sus parametros y resultados registrados en la auditoria. Declaraba precision simple; `R=3`, bloque 8, `AutoSteps=20`, `TransLen=10`; clave cruda de prueba determinista y semilla `20261009`; 100 perturbaciones de plaintext por imagen y cinco bits seleccionados por segmento para sensibilidad de clave.

El JSON registra round-trip exacto para las cuatro imagenes, entropia de ciphertext de aproximadamente 7.99717 a 7.99984 bits, correlaciones vecinas cercanas a cero, NPCR medio cercano a 99.61% y UACI medio cercano a 33.43-33.46%. El manuscrito presenta esos resultados y anota que las metricas se calculan sobre el raster acolchado completo. Son resultados descriptivos para esas entradas, parametros y artefacto.

La metadata identifica SHA-256 del ejecutable como `15e5dd336e7f4dad420d818f1281f970f393ad3928a90f0be1276e65c4fda074`. El binario actualmente almacenado en `cuda/bin/cipher.out` tiene hash `a298f57703c643168b47e16e25f4efd68aec3f4cd0938608c51f83cb83734796`. Por tanto, los resultados archivados no corresponden al binario presente actualmente en el checkout. Tampoco se registra en esa metadata el commit fuente.

La tabla del manuscrito dice que cada operacion se midio en 11 ejecuciones, mientras que el antiguo driver `validate_cipher.py` declaraba 7 repeticiones por defecto mas la corrida inicial. La metadata JSON de esta campana no conserva `timing_repeats`. El numero real de repeticiones debe confirmarse con logs o comando de ejecucion.

### Campana del 12 de octubre de 2026

Esta campana abarca 12 imagenes (4 de cada set, incluyendo grises y RGB), semilla `20261012`, 100 diferenciales y 10 repeticiones de timing; sus artefactos tambien se retiraron (ver addendum). La campaña incluía round-trip exacto, entropia global/local, chi-cuadrado, correlaciones, NPCR/UACI, sensibilidad de clave, throughput y seis pruebas NIST sobre los bytes del raster cifrado. Su driver se retiró al consolidar las pruebas necesarias para el artículo en `stats.py`; los datos que se conservan aquí son la descripcion registrada de esa campaña, no una ejecución reproducible de la versión actual.

Esta campana amplía la cobertura registrada y contradice la frase del manuscrito que afirma que no se hizo NIST sobre el ciphertext CUDA. El JSON no registra hash del ejecutable ni commit; no se puede atribuir inequívocamente a la fuente actual. Los seis p-values por imagen tampoco constituyen la suite NIST completa ni una certificacion de seguridad.

### Analisis Python adicionales

Hay programas separados para bifurcacion, exponentes de Lyapunov, evolucion/espectro CML, entropia local, sensibilidad y pruebas estadisticas. Sirven para analizar modelos y generar figuras; salvo los drivers citados, no hay evidencia de que cada uno se conecte a una salida de una compilacion identificada del cifrador.

## 9. Experimentos pendientes

1. **Resolver primero las discrepancias de especificacion y memoria.** Definir el formato del estado CA, su longitud, el conjunto de claves argsort y el generador de la permutacion inicial; eliminar lecturas fuera de limites y datos no inicializados. No usar resultados antiguos para validar una correccion.
2. **Crear pruebas reproducibles de comportamiento.** Incluir casos grayscale/RGB, dimensiones no cuadradas, dimensiones minimas, bordes y distintos block sizes admitidos; verificar igualdad exacta, rechazo claro de entradas no soportadas, repetibilidad y correspondencia encrypt/decrypt. Añadir comprobaciones de kernels/permutaciones y valores conocidos.
3. **Fijar la especificacion matematica.** Acordar beta/sitios activos, transitorios, estado auxiliar, orden de vecinos, orden de permutacion, desempate y rol de `automata_steps`; actualizar ecuaciones, pseudocodigo y parametros a partir del comportamiento que se decida conservar.
4. **Regenerar resultados con procedencia completa.** Registrar commit, hash binario, flags, precision, GPU/driver/CUDA, comando, imagenes, semilla, clave de prueba, recuperacion, ejecuciones descartadas y metricas. Separar tiempos de kernel, pipeline CUDA y tiempo total de aplicacion; publicar distribuciones y no solo medianas.
5. **Completar evaluacion estadistica con protocolo predefinido.** Especificar streams, longitudes, cantidad de secuencias, nivel alfa, multiples pruebas y criterios. Medir salida del binario corregido; reportar p-values y proporciones de aprobacion, sin equiparar el paso de pruebas con seguridad.
6. **Ampliar analisis criptografico.** Evaluar adversarios de plaintext/ciphertext conocido y elegido, propagacion de cambios con control de padding/hash, distribucion de claves efectiva, precision finita, estados equivalentes, ciclos y ataques estructurales. Comparar contra baselines bajo el mismo hardware y protocolo.
7. **Resolver autenticidad y manejo de claves.** El hash actual no autentica el contenido y el ciphertext es maleable. Definir si se requiere AEAD/tag y como transportar la informacion de recuperacion. Para contrasenas de usuario, estudiar una KDF apropiada con sal y coste configurable, o exigir material de clave de alta entropia.
8. **Cerrar el manuscrito.** Reconciliar las dos campanas y afirmaciones NIST, completar complejidad y conclusiones, corregir formula/codigo, compilar LaTeX desde cero, resolver citas/figuras y publicar artefactos de reproduccion.

## 10. Posibles problemas metodologicos y riesgos cientificos

- **No hay argumento de seguridad formal.** Caoticidad, sensibilidad inicial, entropia alta y baja correlacion no implican indistinguibilidad criptografica ni resistencia a ataques conocidos.
- **Metricas de imagen son diagnosticas.** Entropia, histograma, correlacion, NPCR y UACI pueden detectar defectos simples, pero no prueban seguridad; un NPCR alto ante cambios de plaintext no descarta ataques diferenciales/chosen-plaintext.
- **Muestras y claves acotadas.** Cuatro imagenes en una campana y doce en otra, con claves publicas/de prueba deterministas, no caracterizan el espacio de claves de despliegue. Los flips seleccionados no son un muestreo uniforme de bits ni una estimacion de entropia efectiva.
- **NIST no sustituye criptanalisis.** Seis pruebas sobre bytes de una imagen por caso no equivalen a 15 pruebas sobre flujos independientes y de longitud suficiente; los p-values individuales no certifican aleatoriedad ni seguridad.
- **Padding y metadata afectan las metricas.** Las tablas incluyen el raster acolchado; el protocolo debe reportar por separado regiones de imagen, padding y metadata, y justificar cual representa el ciphertext operativo.
- **Reproducibilidad comprometida.** La permutacion inicial parece consumir un buffer no escrito; la copia del estado CA lee mas bytes que los existentes; y el hash del binario actual no coincide con el de la campana usada por el paper.
- **No existe autenticacion.** Recuperar un digest embebido para inicializar el descifrado no detecta modificaciones maliciosas, y el algoritmo no comprueba el digest contra el plaintext recuperado.
- **Clave de contrasena sin endurecimiento.** SHAKE256 expande una contrasena de forma determinista, pero no eleva su entropia ni reemplaza una KDF lenta con sal frente a adivinacion offline.
- **Dominio numerico y empates.** Los mapas se implementan en precision finita; las claves discretas CA pueden empatar y la ordenacion no especifica desempate estable. El efecto debe analizarse en lugar de extrapolar resultados de variables continuas IID.
- **Dependencia de plataforma.** El build fija `sm_89` y GCC 14. La tabla de tiempos es de una GPU/stack y no permite generalizar escalabilidad o rendimiento a otras plataformas.

## 11. Plan de trabajo priorizado

### P0 - Validez y seguridad de memoria

- Corregir y probar el tamano/representacion del segmento CA y la longitud del argsort.
- Inicializar de forma determinista las claves de la permutacion inicial antes de ordenarlas.
- Ejecutar herramientas de deteccion de errores de memoria CUDA disponibles y pruebas de limites.
- Congelar el modelo matematico que se pretende evaluar.

### P1 - Contrato algoritmo-codigo

- Alinear sitios activos, numero de bloques, estados hash, pesos izquierda/derecha y transitorios.
- Decidir el comportamiento de `automata_steps` y validar parametros de entrada.
- Actualizar el pseudocodigo, ecuaciones, README y CLI para una sola interfaz.

### P2 - Regresion y reproduccion

- Incorporar pruebas automatizadas de round-trip, determinismo, permutaciones y entradas gris/RGB.
- Volver a ejecutar ambos drivers con el binario reconstruido y registrar commit/hash/toolchain.
- Reconciliar las tablas del paper, numero de repeticiones y datos NIST con sus fuentes JSON.

### P3 - Evaluacion cientifica

- Ampliar protocolo estadistico y analisis criptografico, con metricas separadas de claims de seguridad.
- Evaluar KDF/autenticacion y amenazas relevantes al caso de uso.
- Presentar rendimiento reproducible en mas de una plataforma y comparacion con baselines.

### P4 - Manuscrito

- Corregir discrepancias restantes; completar complejidad, conclusiones, limitaciones y disponibilidad de datos.
- Compilar LaTeX y revisar referencias, figuras y trazabilidad de cada tabla.

## Fuentes principales consultadas

- Implementacion y CLI: [`cuda/src/main.cu`](../cuda/src/main.cu), [`cuda/src/encryption.cu`](../cuda/src/encryption.cu), [`cuda/src/encryption_aux.cu`](../cuda/src/encryption_aux.cu), [`cuda/src/kernels.cu`](../cuda/src/kernels.cu), [`cuda/src/CudaPermutation.cu`](../cuda/src/CudaPermutation.cu), [`cuda/src/aux.cu`](../cuda/src/aux.cu), [`cuda/src/cli_helpers.cu`](../cuda/src/cli_helpers.cu).
- Modelo y manuscrito: [`articulo/cas-dc-template.tex`](../articulo/cas-dc-template.tex).
- Reproduccion experimental actual: [`python/stats.py`](../python/stats.py). Los resultados de las campanas de octubre de 2026 se retiraron del repositorio (ver addendum); su descripcion historica queda en la seccion 8.
- Build y pruebas: [`Makefile`](../Makefile), [`compile_and_execute.bash`](../compile_and_execute.bash), [`test_kernel.cu`](../test_kernel.cu), [`python/requirements.txt`](../python/requirements.txt).

---

**Conclusión:** el proyecto tiene una base de implementacion y datos experimentales considerable, pero la correspondencia matematica-codigo y la trazabilidad del binario no son suficientes para sostener actualmente las conclusiones de seguridad. La prioridad es cerrar errores de memoria/no inicializacion, fijar una especificacion unica y repetir los experimentos sobre esa version antes de consolidar el manuscrito.

## Addendum: correcciones aplicadas el 2026-11-29

Las secciones anteriores registran el estado observado en la auditoria inicial. En una pasada posterior se aplicaron los siguientes cambios; las afirmaciones de defectos correspondientes deben leerse como hallazgos historicos ya atendidos, sujetos a regresion y nueva campana experimental.

- El estado CA global ahora usa exactamente `W` palabras `unsigned short`, y su copia se valida contra el segmento de clave. La generacion y ordenacion de la permutacion global usa las mismas `W` claves.
- El buffer de valores CML para la permutacion local se pasa al kernel desde la primera llamada, por lo que la permutacion inicial deja de depender de memoria GPU no inicializada.
- El acoplamiento asigna `w-` al vecino izquierdo y `w+` al derecho; cada bloque sigue leyendo y actualizando su propio estado CA auxiliar.
- El transitorio de todas las llamadas usa `params.transition_length`. La mezcla global se ejecuta despues de la transicion inicial y despues de cada generacion de flujo de ronda.
- La configuracion conserva 64 threads por bloque: `beta_CML=63` sitios activos mas un auxiliar. Se retiro `AutoSteps` de la estructura de parametros y de la CLI; los runners Python/Bash y ejemplos documentados se actualizaron.
- Los argsort float y CA usan el indice original como desempate determinista. Se conserva el soporte de precision `double`; no se amplio a ese modo la validacion de esta tarea.
- Embedding y extraccion LSB comparten ahora la generacion de posiciones. Las colisiones se resuelven por sondeo ciclico hacia delante para que no se repitan posiciones; la operacion rechaza mensajes con mas bits que bytes disponibles.
- El manuscrito se ajusto en los puntos asociados: numero de estados CA, sitios CML, transitorio, estado auxiliar por bloque y recorrido LSB sin reemplazo.
- El Makefile genera e incluye dependencias `.d` para los headers. Esto evita mezclar objetos compilados con layouts distintos de `EncryptionParams`, problema observado durante las pruebas.

**Validacion posterior:** `make clean_objs` seguido de `make MODE=normal -j$(nproc)` completo correctamente. El antiguo driver experimental (ahora retirado), sobre `repositorio/set1/montage.tif`, verifico inicialmente `exact_round_trip=True`; tras activar tambien la mezcla global inicial, se recompilo y repitio la prueba, que volvio a dar `exact_round_trip=True` y ejecuto una perturbacion diferencial (NPCR 99.6284%, UACI 33.4774%), con resultados bajo `/tmp/cipher-validation-global-mix`. Las estadisticas son pruebas funcionales puntuales, no sustituyen una campana reproducible ni validan seguridad. La prueba produjo un aviso de OpenCV/libtiff al leer el TIFF de origen, aunque pudo completar y verificar el round-trip.

La ejecucion del driver necesitó una ruta absoluta para `--exe`, porque el script usa `Path.relative_to(ROOT)` al escribir metadata. Los tres scripts Python modificados pasaron analisis de sintaxis AST. El build y round-trip fueron en precision simple; el modo `double` se dejo intacto y no se verifico.

- Retiro de artefactos experimentales y de pruebas: se eliminaron los directorios historicos `python/results/2026-10-09_cipher_experiments`, `python/results/paper_experiments`, `python/results/logs`, `python/results/benchmarks`, los scripts de analisis retirados y su cache `__pycache__`. Los datos y metricas de esas campanas quedan descritos en la seccion 8 de este informe; el flujo de reproduccion vigente es `python/stats.py` (salida en `python/results/article_suite/`) con su test unitario `python/tests/test_article_suite.py`.
