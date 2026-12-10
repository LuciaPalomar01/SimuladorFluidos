# Simulador de líquidos incompresibles con SPH

Trabajo Fin de Grado centrado en el desarrollo y la evaluación de un simulador de líquidos incompresibles basado en *Smoothed Particle Hydrodynamics* (SPH), con el objetivo de analizar el compromiso entre conservación de volumen, estabilidad numérica y coste computacional en los métodos de partículas. El trabajo compara tres estrategias de imposición de la incompresibilidad: WCSPH, basada en una ecuación de estado débilmente compresible; PCISPH, formulada mediante un esquema predictivo-correctivo de presión; e INDSPH, planteada como una aproximación implícita basada en la densidad numérica.

Para ello, se ha diseñado una arquitectura modular que integra los principales componentes de un sistema SPH completo: representación de partículas, estimación de densidad, cálculo de fuerzas, integración temporal, búsqueda de vecinas, tratamiento de colisiones, emisión de partículas y exportación de resultados para su posprocesado visual. Los tres métodos comparten esta misma base, de modo que las diferencias observadas pueden atribuirse a la formulación de presión y no a arquitecturas de simulación incompatibles.

| | |
|---|---|
| **Trabajo** | Trabajo Fin de Grado |
| **Título** | *Simulación de Fluidos Incompresibles mediante Técnicas Explícitas-Implícitas con SPH* |
| **Titulación** | Grado en Ingeniería Informática y Tecnologías Virtuales, Universidad Loyola |
| **Autor** | Lucía Palomar Sánchez |
| **Tutor** | Juan José Perea Rodríguez |
| **Año** | 2026 |
| **Tecnologías** | Python 3.10 · NumPy · Numba · VPython · Matplotlib · RealFlow (posprocesado) |

---

## Métodos implementados

**WCSPH** (`main.py`, carpeta `sph/`) calcula la presión directamente a partir de la densidad mediante la ecuación de estado de Tait, con una velocidad del sonido artificial que controla la rigidez del fluido. Al no necesitar bucles iterativos, es el método más sencillo y con menor coste por paso, aunque admite mayores fluctuaciones de densidad. Se complementa con un suavizado de velocidades XSPH y con limitadores de aceleración y de fuerza por par de partículas.

**PCISPH** (`main_pcisph.py`, carpeta `pcisph/`) predice en cada paso la posición y la densidad de las partículas y corrige la presión de forma iterativa hasta que el error de densidad baja de la tolerancia o se alcanza el número máximo de iteraciones.

**INDSPH** (`main_indsph.py`, carpeta `indsph/`) plantea el cálculo de la presión como un problema implícito basado en la densidad numérica, resuelto de forma iterativa. Este método permite elegir entre la búsqueda de vecinas por fuerza bruta y por *hashing* espacial, e incluye además la opción de simular dos fluidos con densidades y viscosidades distintas.

## Componentes del simulador

Todos los métodos comparten la misma estructura del paso de simulación: emisión, búsqueda de vecinas, cálculo de densidad y presión, cálculo de fuerzas, integración con detección de colisiones y exportación. Los cálculos más costosos se han implementado con Numba, mientras que VPython se encarga únicamente de la visualización.

La búsqueda de vecinas (`vecinas/`) se realiza mediante una malla *hash* uniforme, con un tamaño de celda igual al radio de búsqueda y un número máximo de vecinas por partícula. Se conserva también la búsqueda por fuerza bruta como referencia para comparar costes.

El tratamiento de colisiones (`colisiones/`) utiliza detección continua de colisiones con subpasos frente a una caja, una esfera, un cilindro y mallas de triángulos importadas en formato OBJ (por ejemplo, el conejo incluido en `Obj/`). Cada contacto se resuelve corrigiendo primero la penetración y aplicando después un impulso con coeficiente de restitución en la dirección normal y fricción cinética en la tangencial. Asimismo, puede activarse una fase amplia con cajas envolventes AABB para descartar contactos imposibles antes de las pruebas geométricas, lo que reduce de forma apreciable el coste en escenas con geometría compleja.

Por su parte, los emisores (`emisores/`) generan el fluido por capas, ya sea en discos circulares o en capas rectangulares, con inclinación y velocidad inicial configurables. Las partículas se almacenan como estructura de *arrays* (`particulas/`), lo que facilita su procesamiento con Numba.

Por último, la simulación se exporta fotograma a fotograma en el formato binario de RealFlow (`exportador.py`) para su renderizado, y el módulo `Graficas/medicion.py` registra en cada paso el error relativo de densidad, el tiempo de cálculo y el número de iteraciones del corrector. A partir de estos registros, los scripts de `Graficas/` generan las gráficas de error de densidad, de coste computacional y de comparación con y sin AABB.

## Resultados

La evaluación se ha realizado con distintos regímenes de simulación y dos escenarios principales: uno sin obstáculos internos y otro con interacción frente a varios obstáculos geométricos. Los resultados muestran que PCISPH ofrece el equilibrio más sólido entre precisión y coste, manteniendo errores de densidad inferiores al 1 % en todos los escenarios evaluados. WCSPH conserva interés por su simplicidad y bajo coste local, aunque acepta mayores fluctuaciones de densidad. Por su parte, INDSPH presenta un comportamiento competitivo en regímenes suaves y moderados, pero queda condicionado por la convergencia del solucionador en las configuraciones más exigentes.

En conjunto, el trabajo muestra que la calidad de una simulación SPH no depende únicamente del método de presión empleado, sino de la interacción entre formulación física, integración temporal, estructura de vecindad, tratamiento de contornos y organización computacional.

## Cómo ejecutarlo

Se necesita Python 3.10 con las dependencias principales:

```bash
pip install numpy numba vpython matplotlib
```

El fichero `requirements.txt` recoge el entorno completo con el que se desarrolló el trabajo. Cada método se ejecuta desde la carpeta raíz del proyecto:

```bash
python main.py          # WCSPH
python main_pcisph.py   # PCISPH
python main_indsph.py   # INDSPH
```

La visualización se abre en el navegador a través de VPython. Los parámetros de cada método (escena, geometrías, emisor, constantes SPH, colisiones y paso temporal) se definen en `configuracion.py`, `configuracion_pcisph.py` y `configuracion_indsph.py`. Los fotogramas `.bin` para RealFlow se guardan en `Resultados/<método>/bin/`, y las métricas de cada método en un fichero CSV dentro de `resultados/`, a partir del cual se generan las gráficas.

## Estructura del repositorio

```
├── main.py, main_pcisph.py, main_indsph.py      # programas principales de cada método
├── configuracion*.py                            # parámetros de cada método
├── sph/          # WCSPH: núcleos, densidad, fuerzas, XSPH y limitadores
├── pcisph/       # PCISPH: densidad predicha, presión y fuerzas
├── indsph/       # INDSPH: densidad numérica, presión implícita y fuerzas
├── vecinas/      # búsqueda de vecinas (malla hash y fuerza bruta)
├── colisiones/   # detección continua de colisiones con caja, esfera, cilindro y OBJ
├── emisores/     # emisores circular y rectangular
├── particulas/   # sistema de partículas (estructura de arrays)
├── Obj/          # carga de mallas OBJ y modelo de ejemplo
├── Graficas/     # registro de métricas y generación de gráficas
├── geometrias.py, pantalla.py, debug.py         # escena, ventana y depuración
└── exportador.py                                # exportación a .bin de RealFlow
```

---

*Trabajo Fin de Grado del Grado en Ingeniería Informática y Tecnologías Virtuales (Universidad Loyola).*
