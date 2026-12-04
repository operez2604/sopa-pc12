# Verificador · Documentación técnica de PC12

Equipo SOPA

El prototipo recibe una fotografía de un machete, devuelve un veredicto OK o DEFECTO y, si encuentra una región con suficiente señal, la marca con una caja. Elegimos el **modo B** como alcance principal para combinar el veredicto binario con una indicación espacial revisable. Las etiquetas disponibles describen fotografías completas. El piloto multiclase todavía confunde clases y puede asignar el nombre del defecto a una región equivocada. Las cajas representan regiones que contribuyen al veredicto. Su correspondencia con el defecto físico todavía requiere validación espacial.

### Defectos y captura en PC12

El reto sitúa PC12 en la estación de inyectado. La propuesta del equipo para el primer checkpoint distingue inspección visual del acabado y medición geométrica. La siguiente tabla sintetiza sus requisitos de captura como **propuesta para una estación controlada**.

| Defecto o control | Señal y captura propuesta |
|---|---|
| Desfase de cacha | Alineación visible entre cacha y hoja. Requiere colocación repetible y una vista calibrada si se mide el desplazamiento. |
| Dimensiones fuera de especificación | El largo y ancho visibles requieren una referencia de escala y una vista calibrada. Para el espesor se propuso un instrumento físico o un sensor de perfil. La decisión de rechazo necesita tolerancias aprobadas por IMACASA. |
| Mal inyectado | Irregularidades de acabado o material faltante. La inspección propuesta pide caras visibles de ambos lados y luz difusa. |
| Pollera tapada | Obstrucción de la zona de interés. Requiere verla directamente y complementar con un perfil si queda oculta. |
| Óxido en hoja | Cambios de color o textura. Conviene fotografiar a color con iluminación controlada para reducir la confusión con reflejos. |
| Mal desbarbado | Rebabas o irregularidades de borde. Se propuso luz rasante y vista oblicua para resaltarlas. |

Estas condiciones proceden del análisis de defectos y el protocolo de captura del primer checkpoint del equipo, complementados por la rúbrica final del reto. **Abolladura** es una etiqueta aportada en la colección, separada de la lista original de controles. El demo opera sobre fotografías recopiladas durante las visitas a planta y sus resultados no certifican dimensiones ni cobertura de todos los defectos.

### Fotografías y particiones

Las fotografías recopiladas durante las visitas a planta se organizaron en una colección inicial de 211 imágenes y cuatro archivos posteriores con 253 fotografías etiquetadas por el equipo: 50 Buenos, 156 Abolladura, 16 Desfase y 31 Mal desbarbado. Hay caras, perfiles y vistas oblicuas de cachas con distintas geometrías y acabados. Las imágenes se tomaron sobre superficies de trabajo, con variaciones de fondo, iluminación, reflejos y perspectiva. En algunas vistas aparecen manos y oclusiones. Las etiquetas describen la foto completa. Las agrupaciones reconstruidas a partir de las secuencias no equivalen a identificadores de piezas físicas.

El inventario de imágenes combinado registró 464 entradas. El procesamiento comparó hashes, nombres y similitud visual después de corregir orientación. Identificó 135 coincidencias entre colecciones y un duplicado dentro de Buenos, con lo que quedaron 328 fotografías tras eliminar duplicados. En los experimentos se trabajó con 252 fotografías etiquetadas. Los archivos HEIC se convirtieron a JPEG conservando su resolución, y se mantuvo la procedencia de los archivos y etiquetas.

Para la comparación binaria agrupamos tomas por secuencias, metadatos disponibles, vista y diseño. Cada bloque quedó completo en ajuste, calibración o prueba dentro de cada corrida. El cruce de las 252 fotos etiquetadas por SHA-256 con el código de agrupación binario devuelve seis bloques operativos: angular bueno (33), angular con abolladura (24), metálico temprano (47), metálico tardío (100), perfiles intercalados (24) y redondeada (24). PatchCore se ajustó con referencias normales compatibles por diseño y vista. Su umbral experimental se estimó con normales de un bloque reservado, de otro diseño en la reserva A por falta de referencias independientes compatibles. ResNet-18 utilizó un corte fijo de 0,5 y balanceó el peso de las clases y los bloques durante el ajuste. La ausencia de IDs físicos deja un riesgo residual de que una pieza aparezca en dos secuencias.

El clasificador multiclase de la aplicación utilizó una partición propia de 148 fotos en 40 grupos de entrenamiento, 52 en 14 grupos de validación y 52 en 14 grupos de prueba. Ningún ID de grupo del manifiesto aparece en dos particiones. Agrupó ráfagas por secuencia y similitud perceptual, y eligió la regularización mediante F1 macro en validación. Al cruzar ambos inventarios por SHA-256 encontramos 35 fotos en las dos reservas de prueba. Los tres bloques provisionales que las contenían también tenían fotos en el ajuste o la validación del multiclase. Por ello no usamos ese cruce para comparar la precisión de ambos modelos. [Manifiesto multiclase](data/manifest.csv)

### Alternativas y selección del modelo

Probamos PatchCore y PaDiM porque pueden aprender la apariencia normal con pocas referencias. Evaluamos WinCLIP sin ejemplos y con pocos ejemplos para explorar la detección mediante texto e imágenes. OpenCV aportó una alternativa rápida para segmentar y examinar la geometría. En un ensayo inicial con 11 fotos compartidas y regiones de interés revisadas manualmente, PaDiM tuvo una mediana de inferencia de 79,1 ms, frente a 69,1 ms de PatchCore. WinCLIP registró 5,72 s sin ejemplos y 6,23 s con un ejemplo de referencia. Son tiempos de inferencia del ensayo, excluido el preprocesamiento, y los umbrales eran demostrativos. El ensayo mostró el costo de WinCLIP en ese entorno y no aportó una medida de precisión para elegir PaDiM sobre PatchCore. Priorizamos la comparación posterior con etiquetas del equipo y segmentación automática. El servicio actual recibe la fotografía completa.

*Trazabilidad de la prueba inicial:* [`historico/pc12/resultados_comparados.csv`](historico/pc12/resultados_comparados.csv), filtrado a las 11 fotos comunes para los cuatro métodos.

| Prueba | Resultado observado | Alcance |
|---|---|---|
| Comparación binaria previa, reserva A | PatchCore alertó en 19 de 138 fotos y ResNet-18 en 102 de 138. En las 73 compatibles con los bancos, alertaron en 1 y 65, respectivamente. | La reserva procesable solo contenía fotos de piezas defectuosas. Estas cifras miden sensibilidad, sin estimar falsos positivos. |
| ResNet-18 + Grad-CAM exportado, reserva A | 101 alertas y 37 omisiones entre 138 fotos defectuosas procesadas de 148 reservadas. | Es el ajuste binario que alimenta el modo B. |
| Control binario en otro diseño | En la reserva B, ResNet-18 señaló las cuatro defectuosas y también las tres buenas. PatchCore dejó pasar las cuatro defectuosas y aceptó las tres buenas. | Comparación sobre siete fotos procesables de 24 reservadas, con un ajuste distinto al exportado. |
| Clasificador multiclase, prueba interna | 46 aciertos en 52 fotos y F1 macro de 0,749. Desfase acertó en 1 de 4 fotos. | Métricas de clasificación por foto en su propia partición. |

En la reserva comparable, ResNet-18 detectó más defectos que PatchCore y generó mapas también en perfiles sin banco compatible. Por los resultados, seleccionamos ResNet-18 para el modo B. El control con fotos buenas mostró que la especificidad sigue siendo una limitación. La segmentación procesó 224 de las 252 tomas etiquetadas en la evaluación global.

*Trazabilidad de las métricas binarias:* en el archivo consolidado del proyecto, [`entregables/recursos/metricas.json`](entregables/recursos/metricas.json) contiene la comparación previa en A y B y el subconjunto compatible (`A.patchcore_compatible` y `A.resnet_compatible`). [`entregables/recursos/modo_b.json`](entregables/recursos/modo_b.json), en `reservas.A.resnet`, contiene la matriz y el recuento del modelo exportado. El [JSON de integración](evidencia/integracion/inicial/respuestas.json) muestra el comportamiento de ese modelo en cuatro ejemplos HTTP. [Métricas del multiclase](evidencia/metrics.json)

También exploramos la generación automática de anotaciones espaciales mediante Grounding DINO, Grad-CAM y MobileSAM. Obtuvimos propuestas de localización en 78 de las 84 fotografías seleccionadas. Durante este proceso identificamos confusiones entre elementos propios del diseño de la cacha y posibles defectos. Debido a la necesidad de contar con anotaciones verificadas y una mayor diversidad de piezas, decidimos no utilizar estas propuestas para entrenar YOLO con las fotografías de PC12. Adicionalmente, evaluamos un modelo de detección de corrosión entrenado con datos externos, cuyos resultados no justificaron su incorporación al sistema.

### Inferencia y alcance de los modos

**Modo B.** La API corrige la orientación EXIF y convierte la entrada a RGB. OpenCV obtiene una máscara y la refina con GrabCut. Si la segmentación u orientación falla, se intenta un método de color para perfiles. A partir de esta segmentación automática, el recorte orientado de la cacha se ajusta a 240 × 240 conservando sus proporciones. ResNet-18 extrae características de `layer3` y una regresión logística emite el veredicto. Grad-CAM proyecta la activación al sistema de coordenadas de la fotografía orientada. Los componentes de mayor respuesta generan cajas en píxeles. Si la cacha no se puede segmentar y orientar, la API pide repetir la captura mediante HTTP 422.

**Modo C experimental.** El ResNet-18 congelado de ImageNet procesa dos vistas a 224 × 224, una completa con relleno y un recorte central. La regresión logística multiclase distingue Buenos, Abolladura, Desfase y Mal desbarbado. Los coeficientes de la clase predicha, corregidos por la escala del estandarizador, ponderan los mapas de `layer4`. Quitamos el relleno de la vista completa y proyectamos el recorte central a su posición original antes de sumar las contribuciones. La variante actual aplica la máscara automática de cacha, unión y hoja visible y conserva el umbral de soporte del mapa previo al enmascarado. Ante una máscara fallida o una región insuficiente, se conserva el veredicto y se devuelve una lista de detecciones vacía.

El clasificador fue entrenado con una etiqueta por imagen. Por ello, en C las cajas heredan la clase global de la fotografía. Si hay varios defectos, el sistema carece de etiquetas por instancia que permitan distinguir qué clase corresponde a cada región.

### Evidencias de funcionamiento y límites

La prueba HTTP de integración utilizó cuatro fotografías reales. En B la muestra buena dio OK y las de abolladura y desfase devolvieron DEFECTO con caja. La de mal desbarbado dio OK pese a su etiqueta. La primera versión de C coincidió con las cuatro etiquetas, pero su caja de mal desbarbado cayó sobre el fondo. [Ocho respuestas de integración](evidencia/integracion/inicial/respuestas.json)

Comparamos C con y sin máscara sobre esas cuatro muestras y cuatro fotos adicionales de la partición de prueba del multiclase. Una de las adicionales comparte grupo con una muestra de demostración. La clasificación y el puntaje se mantuvieron iguales. La máscara redujo de cinco a cuatro el total de cajas, descartó la caja de mal desbarbado sobre el fondo y estrechó las otras cuatro. La foto buena IMG_2272 siguió clasificada como Abolladura y la caja siguió próxima al agujero. La foto IMG_2249, etiquetada Desfase, siguió clasificada como Mal desbarbado y no recibió caja en ninguna variante. La comparación visual permite detectar estos fallos. Las fotos carecen de cajas de referencia verificadas para medir la precisión espacial. [Resultados y grupos de las ocho fotos](evidencia/integracion/c_con_mascara/respuestas_c_mascara.json)

### Reproducción de la comparación espacial

Las instrucciones para iniciar el servicio y ejecutar las pruebas HTTP están en el [README principal](README.md). Se conservan las cuatro muestras del visor y las fotografías del conjunto supervisado que ya estaban versionadas. Para repetir la comparación de C, usar las rutas `archivo` del JSON de evidencia, abrir los JPEG y ejecutar `mode_c.predict(inspector, imagen, mask_piece=False)` y `mode_c.predict(inspector, imagen, mask_piece=True)` con `Inspector.load("models/active")`. La selección de fotos y los pesos se mantienen fijos.

### Plan de MLOps

| Práctica | Implementado y verificado | Propuesta para el piloto |
|---|---|---|
| Pruebas y despliegue | Docker y pruebas locales de geometría, autenticación y contrato HTTP. El workflow define lint, pruebas y construcción. Su ejecución en GitHub Actions sigue pendiente de verificación. | Exigir que CI pase antes de actualizar el servicio y probar el candidato por separado antes del cambio. |
| Trazabilidad | SQLite almacena el identificador y hash de la fotografía, el modo y la versión, el resultado y la corrección humana cuando existe. El modo C registra además los identificadores del manifiesto y del código. | Versionar lotes, reglas de anotación y pesos. Asociar cada versión con datos, configuración, código y evidencia de aceptación. |
| Monitoreo | El historial permite consultar predicciones, latencias y diferencias con la corrección del inspector. | Supervisar alertas, abstenciones, latencia y desacuerdos por diseño y vista. Investigar cambios de cámara o iluminación y cambios sostenidos en los resultados antes de decidir un reentrenamiento. |
| Reentrenamiento y reversión | Los modelos del demo se cargan desde pesos guardados. | Considerar un candidato cuando haya piezas nuevas con etiquetas verificadas o cuando el monitoreo revele degradación. Separar por ID físico y mantener una reserva fija. Antes de reemplazar el modelo, comparar sensibilidad, falsos rechazos, cobertura y latencia con criterios acordados con QA. Para la localización, usar cajas verificadas. Conservar la versión anterior para revertir el cambio si disminuye el rendimiento del sistema. |

### Reproducción de los experimentos históricos

Los scripts históricos de `src/` se conservan con sus rutas originales. [`src/requirements.txt`](src/requirements.txt) registra sus dependencias. [`experimentar.py`](src/experimentar.py) admite OpenCV, PaDiM, PatchCore y WinCLIP. [`integrar_diciembre.py`](src/integrar_diciembre.py), [`agrupar_diciembre.py`](src/agrupar_diciembre.py), [`modelos_diciembre.py`](src/modelos_diciembre.py), [`vigente.py`](src/vigente.py) y [`modo_b.py`](src/modo_b.py) corresponden a la integración, agrupación, comparación y ajuste de la exportación binaria. El CSV histórico, el inventario, las regiones revisadas y ambos JSON de resultados permiten auditar las cifras. El manifiesto y las fotos versionadas permiten repetir el entrenamiento supervisado. Las comparaciones históricas que usan la colección de trabajo original requieren recuperar esos archivos autorizados en las rutas indicadas por los scripts. La API y sus pruebas con las cuatro muestras incluidas se ejecutan con los pesos de la entrega.

### Implementación en planta y plan de seis meses

El [informe supervisado del equipo SOPA](SOPA_PC12_Supervisado_Informe.pdf) contiene el plan original. La propuesta ubica una cabina fija junto a la mesa de acabado de PC12, dentro del módulo compartido por PC08, PC10 y PC12.

![Bosquejo del corte frontal de la cabina fija de inspección PC12](evidencia/bosquejo-cabina-pc12.png)

![Flujo propuesto desde inyectado hasta la decisión de inspección](evidencia/flujo-estacion-pc12.png)

El operador A desmolda la cacha tras la inyección y la entrega al operador B, que quita el remanente en la mesa de acabado. El inspector C coloca la pieza contra el tope, cierra el frente, dispara la captura, revisa el veredicto y lo confirma o corrige. Las piezas aceptadas pasan a empaque y las demás, a revisión manual.

| Elemento | Especificación propuesta |
| --- | --- |
| Cabina y posicionamiento | Bastidor de aluminio, paneles opacos, frente con puerta o cortina y módulo de referencia de 1 200 × 500 × 400 mm (ancho × alto × fondo). Cuna con tope fijo y fondo uniforme, mate y de alto contraste. |
| Cámara e iluminación | Cámara cenital Basler ace 2 a2A2448-105g5c de 5 MP, obturador global y 5GigE, sobre soporte ajustable a 300–350 mm de la pieza. LED blanca difusa para color y óxido, y dos barras rasantes regulables para bordes y rebabas. |
| Escala y disparo | Regla visible y botón físico. Capturar primero con luz difusa y luego con luz rasante. Validar con OpenCV la escala para largo, ancho y desfase de cacha. Para espesor, contrastar con instrumento físico o sensor de perfil. |
| Vista adicional | La pollera tapada requiere una vista oblicua o lateral. En el mes 2 se debe decidir, con datos, entre girar la pieza en la cuna y sumar una segunda cámara. |
| Cómputo local | Enlace 5GigE al nodo de cómputo en planta, con SSD, red dedicada y UPS. El contenedor recibe las imágenes por `/predict`; el monitor presenta veredicto, caja cuando existe e historial. Medir el tiempo desde el disparo hasta la decisión durante el piloto. |

| Mes | Actividades propuestas | Entregable y criterio de salida |
| --- | --- | --- |
| 1 · Línea base | Acordar con QA el catálogo, las piezas límite y las tolerancias. Montar una cabina provisional y fijar el protocolo de captura. | Catálogo y protocolo validados por QA, cabina provisional y primera tanda de prueba. |
| 2 · Captura y organización | Registrar pieza, máquina, turno, vista y condición. Versionar el conjunto con DVC y separar por máquina cuando sea viable, manteniendo juntas las vistas de cada pieza. | Conjunto v1 y registro de capturas trazable. Revisar la cobertura por defecto y la separación de las particiones. |
| 3 · Modelo de referencia | Usar el ResNet-18 + Grad-CAM del modo B vigente como referencia. Medir su desempeño en la reserva fija y registrar el conjunto de datos, la configuración y la versión del modelo. | Línea base reproducible en MLflow, con métricas por defecto y trazabilidad al modo B vigente. |
| 4 · Comparación y medición | Comparar candidatos como PatchCore, PaDiM y EfficientAD contra el ResNet-18 + Grad-CAM vigente, bajo el mismo protocolo y con la misma reserva. Calibrar largo, ancho y desfase con la regla. | Comparación reproducible, error de medición documentado y criterios acordados para promover un candidato o volver a la versión de referencia. |
| 5 · Piloto en modo sombra | Integrar captura, inferencia, monitor e historial. QA conserva la decisión. Registrar caídas y desacuerdos durante varias jornadas. | Cabina y nodo integrados, con bitácora y estabilidad comprobada en planta. |
| 6 · Evaluación y decisión | Evaluar sensibilidad por defecto, falsas alarmas y latencia. Reentrenar con etiquetas verificadas si corresponde. Decidir con IMACASA si conviene continuar, ajustar o extender a PC08 y PC10. | Informe de cierre y nuevo modelo solo si supera los criterios acordados. |

PC08 (enderezado), PC10 (montaje) y PC12 (inyectado) compartirían el contrato de inferencia y la consola. Cada estación conservaría su ID, perfiles de captura, criterios de rechazo y modelo. Un nodo compartido se evaluaría según la carga. El demo actual está acotado a PC12 y usa SQLite. DVC, MLflow, la conmutación del candidato, las alertas operativas y la eventual migración a PostgreSQL forman parte del plan de planta.

Para el monitoreo se propone revisar mensualmente, o al acumular 50 piezas nuevas confirmadas, los falsos rechazos, desacuerdos y tiempos de respuesta. Antes de promover un modelo, comparar los resultados por defecto con la reserva fija y verificar `/health`, `/info` y una inferencia conocida en paralelo al servicio vigente. Conservar la imagen, la configuración y los pesos anteriores para poder revertir el cambio.

### Estimación cuantitativa de datos para producción

Estas cantidades son **metas propuestas para planificar la captura de producción**. Se basan en la tabla del plan de seis meses. QA debe ajustar las metas tras el piloto, según incidencia real, cobertura por máquina y turno, tolerancias y curvas de aprendizaje. Los conteos de piezas corresponden a unidades físicas y los de fotos a capturas.

| Defecto o control | Piezas objetivo | Capturas por pieza | Fotos objetivo | Condición de captura |
| --- | ---: | ---: | ---: | --- |
| Mal inyectado | 150 | 2 | 300 | Distintas formas de llenado y faltantes, con luz difusa. |
| Mal desbarbado | 250 | 2 | 500 | Luz rasante y casos cercanos a la tolerancia. |
| Pollera tapada | 180 | 3 | 540 | Dos tomas de iluminación y una vista oblicua. |
| Óxido en hoja | 200 | 2 | 400 | Luz difusa y variación de tono y extensión sobre la hoja. |
| Abolladura | 200 | 2 | 400 | Distintas profundidades, ubicaciones y familias de cacha. |
| Desfase de cacha | 200 | 2 | 400 | Vistas alineadas con escala y ejemplos cercanos a tolerancia. |
| Dimensiones fuera de especificación | 150 | 2 | 300 | Dos fotos calibradas por pieza y medición física complementaria para espesor. |
| Piezas OK de referencia, compartidas | 300 | 3 | 900 | Máquinas, turnos y familias variados. La reserva se cuenta una sola vez. |
| **Total propuesto** | **1 630** |  | **3 740** | Supone que ninguna pieza defectuosa se repite entre categorías. |

La base original de cuatro defectos suma **1 080 piezas y 2 640 fotos**, incluidas las referencias OK. El plan añade 200 piezas para abolladura y 200 para desfase. Las 150 piezas del control dimensional son una propuesta adicional de captura para producción y quedan sujetas a que QA confirme tolerancias y método de medición. Registrar defectos simultáneos evita contar varias veces la misma pieza. La partición de referencia es 70/15/15 por grupos de máquina si el parque lo permite. Mantener juntas las vistas de cada pieza y reservar piezas físicas independientes para la evaluación.
