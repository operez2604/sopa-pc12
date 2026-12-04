# Verificador · Inspección visual PC12

**Verificador** es el prototipo de inspección del equipo **SOPA** para la estación PC12 de inyectado de IMACASA. Usa imágenes recopiladas durante las visitas a planta y pesos incluidos en el proyecto. El modo **B** es el predeterminado y devuelve un veredicto y, cuando hay señal suficiente, cajas de regiones sospechosas. El modo **C** añade una clase estimada y sigue siendo experimental. El visor permite revisar el historial y confirmar o corregir un veredicto. Las cajas requieren validación por parte de QA.

[Documentación técnica de PC12](README_TECNICO_PC12.md) · [Evidencia de la primera integración](evidencia/integracion/inicial/respuestas.json) · [Comparación de modo C con y sin máscara](evidencia/integracion/c_con_mascara/respuestas_c_mascara.json)

## Acceso para la evaluación

**Visor de evaluación:** [Abrir Verificador PC12](https://metaphorically-spoollike-wan.ngrok-free.dev) · [Comprobar estado del servicio](https://metaphorically-spoollike-wan.ngrok-free.dev/health).

El túnel HTTPS de ngrok conecta el visor con el contenedor de evaluación. El equipo anfitrión, Docker y ngrok deben permanecer activos durante la evaluación. Si ngrok muestra un aviso en la primera visita, pulsa **Visit Site** para continuar.

Al abrir el visor, inicia sesión con las credenciales de evaluación entregadas por separado. En «Demostración y pruebas», elige primero la muestra «Buenos» y luego «Abolladura». Para probar el respaldo automático, carga una foto desde «Mesa de inspección». Pulsa «Inspeccionar» para comprobar los veredictos en modo B. La segunda muestra permite revisar la caja. El visor permite confirmar o corregir ambos casos y revisar el historial.

Para comprobar la API, ejecuta estos comandos desde la raíz del repositorio. Curl pedirá la contraseña en las llamadas autenticadas.

```powershell
$url = "https://metaphorically-spoollike-wan.ngrok-free.dev"
$usuario = Read-Host "Usuario de evaluación"
curl.exe --fail "$url/health"
curl.exe --fail --user "$usuario" "$url/info?mode=b"
curl.exe --fail --user "$usuario" --form "file=@examples/buenos.jpg" "$url/predict?mode=b"
curl.exe --fail --user "$usuario" --form "file=@examples/abolladura.jpg" "$url/predict?mode=b"
```

`/health` debe responder 200. `/info` y `/predict` deben responder 401 sin credenciales. Con credenciales válidas, las dos muestras deben devolver OK y DEFECTO respectivamente.

## Ejecución

Con Docker Desktop iniciado, desde la raíz del repositorio:

```powershell
Copy-Item .env.example .env
notepad .env
docker compose up --build -d
```

En `.env`, definir `SOPA_USER` y `SOPA_PASSWORD`. Abrir [el visor](http://127.0.0.1:8000), iniciar sesión y elegir una muestra o cargar una fotografía. `SOPA_MODE` y `SOPA_PORT` permiten seleccionar el modo inicial y el puerto. El historial se conserva en un volumen SQLite. Para detener el servicio, ejecutar `docker compose down`.

## API y verificación

| Ruta | Uso |
|---|---|
| `GET /health` | Estado del servicio sin autenticación. |
| `GET /info?mode=b` o `?mode=c` | Metadatos con autenticación HTTP Basic. |
| `POST /predict?mode=b` o `?mode=c` | Inferencia autenticada. Recibe una fotografía en el campo multipart `file`. Si se omite el modo, se usa el configurado en el entorno. |

La respuesta incluye `verdict`, `confidence`, `mode`, `detections`, `image_size` e `inference_ms`. Las cajas usan `bbox=[x,y,ancho,alto]` en píxeles de la imagen con orientación EXIF aplicada. Cada detección incluye un `score` relativo, y en el modo C también `label`. El encabezado `X-Inspection-ID` vincula la respuesta con el historial. En modo B, una captura que no se puede segmentar y orientar devuelve HTTP 422.

Para ejecutar las pruebas en Python 3.12, instalar `requirements.txt` y las versiones CPU utilizadas por el contenedor:

```powershell
python -m pip install -r requirements.txt
python -m pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
python -m unittest -v test_pc12
python verificar_integracion.py
```

La última prueba inicia un servidor temporal y comprueba los endpoints y el historial por HTTP. Para probar el contenedor en ejecución, definir las credenciales en el entorno y añadir `--url http://127.0.0.1:8000`. Para guardar imágenes y respuestas de otra corrida, añadir `--evidencia` con el nombre de una carpeta nueva.

## Evidencia y reproducción

El [informe supervisado en PDF](SOPA_PC12_Supervisado_Informe.pdf) documenta el piloto multiclase. El [README técnico](README_TECNICO_PC12.md) reúne el análisis de defectos, las corridas binarias, el diseño de integración y el plan de MLOps.


## Experiencia del operador

La mesa abre sin fotografías y usa el modo B. Cargue una imagen o capture una foto con la cámara del dispositivo, pulse **Inspeccionar**, revise el resultado y confirme o corrija. **Nueva inspección** limpia el visor y conserva el historial. La cámara requiere un contexto seguro y permiso del navegador; la carga de archivos sigue disponible.

**Demostración y pruebas** incluye las muestras y el modo C experimental. Las solicitudes con `scope=demostracion` para `/predict`, `/history` y `/review/{key}` usan una base SQLite separada. Las solicitudes existentes sin ese parámetro conservan la base operativa y el mismo contrato. La práctica de **Capacitación** usa fotografías verificadas y respuestas de referencia declaradas como simulación, sin llamadas de inferencia ni registros. Los sonidos se activan desde el encabezado. La narración solo aparece cuando el navegador ofrece una voz local en español.

Para probar esta rama sin sustituir el servicio de evaluación, inicie una instancia con un proyecto Compose, un puerto y credenciales de prueba separados. Por ejemplo, defina `SOPA_PORT=18772` en su entorno local y ejecute `docker compose -p pc12-experiencia-operador up --build -d`. Abra [el visor de revisión](http://127.0.0.1:18772).

### Respaldo automático de la mesa de inspección

La modalidad principal sigue siendo **B (ResNet-18 + Grad-CAM)**. La mesa llama a `POST /predict/auto` y conserva todo resultado válido de B. Solo ante un fallo de segmentación u orientación de la cacha intenta el modo **C experimental**. El historial identifica el método y el motivo del respaldo. El inspector debe confirmar o corregir el resultado, y si C indica DEFECTO sin región localizada, el visor solicita revisar toda la pieza. Las llamadas explícitas a `/predict?mode=b` y `/predict?mode=c` mantienen su comportamiento. La consulta `/history?include_method=true` incluye los metadatos del método.

| Estrategia | Cobertura | Sensibilidad | Especificidad | Exactitud | FP | FN | Alertas correctas con / sin caja |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B | 224/252 | 80,23 % | 93,62 % | 83,04 % | 3 | 35 | 142 / 0 |
| C | 252/252 | 99,51 % | 81,63 % | 96,03 % | 9 | 1 | 166 / 36 |
| B con respaldo de C | 252/252 | 82,76 % | 89,80 % | 84,13 % | 5 | 35 | 142 / 26 |

Se evaluaron 252 fotos etiquetadas de la colección de diciembre, con sus copias de trabajo a resolución original y los pesos vigentes. La tabla mezcla entrenamiento, validación y prueba. Las tasas usan solo las fotos con veredicto. Presencia de caja significa que el modelo señaló una región; su precisión espacial queda por validar. C resolvió 28 abstenciones de B, con 26 alertas correctas y 2 falsas, todas sin caja. En la reserva común de prueba, de 35 fotos etiquetadas como defectuosas, B emitió 34 veredictos y acertó 26. El respaldo emitió 35 y acertó 27. Esa reserva carece de fotos buenas para estimar especificidad.
