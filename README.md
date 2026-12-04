# Verificador · Inspección visual PC12

**Verificador** es el prototipo de inspección del equipo **SOPA** para la estación PC12 de inyectado de IMACASA. Usa imágenes recopiladas durante las visitas a planta y pesos incluidos en el proyecto. El modo **B** es el predeterminado y devuelve un veredicto y, cuando hay señal suficiente, cajas de regiones sospechosas. El modo **C** añade una clase estimada y sigue siendo experimental. El visor permite revisar el historial y confirmar o corregir un veredicto. Las cajas requieren validación por parte de QA.

[Documentación técnica de PC12](README_TECNICO_PC12.md) · [Evidencia de la primera integración](evidencia/integracion/inicial/respuestas.json) · [Comparación de modo C con y sin máscara](evidencia/integracion/c_con_mascara/respuestas_c_mascara.json)

## Acceso para la evaluación

**Visor de evaluación:** [Abrir Verificador PC12](https://metaphorically-spoollike-wan.ngrok-free.dev) · [Comprobar estado del servicio](https://metaphorically-spoollike-wan.ngrok-free.dev/health).

El túnel HTTPS de ngrok conecta el visor con el contenedor de evaluación. El equipo anfitrión, Docker y ngrok deben permanecer activos durante la evaluación. Si ngrok muestra un aviso en la primera visita, pulsa **Visit Site** para continuar.

Al abrir el visor, inicia sesión con las credenciales de evaluación entregadas por separado. Elige primero la muestra «Buenos» y luego «Abolladura». Pulsa «Inspeccionar» para comprobar los veredictos en modo B. La segunda muestra permite revisar la caja. El visor permite confirmar o corregir ambos casos y revisar el historial.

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

