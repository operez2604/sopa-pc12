# SOPA · Clasificación supervisada PC12
El modelo incluido clasifica una imagen completa en Buenos, Abolladura, Desfase o Mal desbarbado. La interfaz conserva la decisión del inspector separada del resultado original. Las fechas del historial se muestran en hora local. Las inspecciones de versiones anteriores aparecen sin clase cuando nunca registraron una.

## Actualizar en Windows
Guardá el ZIP en Descargas. Con Docker Desktop iniciado:
~~~powershell
$zip = "$env:USERPROFILE\Downloads\SOPA_PC12_Supervisado.zip"
$proyecto = "$env:USERPROFILE\SOPA_PC12_Entrenado"
Expand-Archive -LiteralPath $zip -DestinationPath $proyecto -Force
Set-Location $proyecto
if (!(Test-Path .env)) {
  @('SOPA_USER=inspector',("SOPA_PASSWORD=" + (Read-Host "Elegí una contraseña local")),'DEEP=1') | Set-Content -Encoding ascii .env
}
docker info --format '{{.OSType}} {{.ServerVersion}}'
docker compose up --build -d
curl.exe -i http://localhost:8000/health
Start-Process http://localhost:8000
~~~
La extracción actualiza el código distribuido. Respaldá personalizaciones antes de sobrescribir. Conservá el archivo .env, DEEP=1 y el mismo proyecto Compose para reutilizar las credenciales y el historial SQLite. Si Windows no encuentra dockerDesktopLinuxEngine, iniciá Docker Desktop y esperá a que docker info muestre linux y una versión. Si tarda en iniciar el servidor, repetí la prueba de salud y revisá docker compose logs --tail 60 pc12.

## Ensayo
Accedé, elegí una categoría en Muestras y pulsá Inspeccionar. El selector indica la carpeta real de procedencia; la salida se calcula con el archivo. Leé la clase predicha y comparala con la etiqueta. Confirmar y Corregir se refieren al veredicto binario. Probá después Cargar foto. En la consola nueva el botón Ubicar mango se retiró porque el clasificador procesa toda la toma. Una foto etiquetada por carpeta indica el defecto de la imagen, sin coordenadas de ubicación.
~~~powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\smoke.ps1 -Image examples/desfase.jpg
~~~
Para la prueba externa, dejá Docker activo y ejecutá cloudflared tunnel --url http://localhost:8000 en otra ventana. Pasá su URL al script con -Url. La demo requiere el modelo ya guardado y no descarga pesos durante la inferencia.

## Entrenamiento
Las etiquetas proceden únicamente de las cuatro carpetas de SharePoint. Se omitieron archivos sueltos de la raíz. data/inventory.csv registra las imágenes convertidas y hashes SHA-256 del original. data/manifest.csv identifica particiones y grupos. Un hash perceptual y bloques de secuencia agrupan vistas probablemente relacionadas; no se conocen los identificadores físicos de las piezas ni de las máquinas. Las métricas describen fotos de esta colección.
El extractor ResNet18 de ImageNet se conserva congelado; recibe una vista completa y una vista central de la misma foto. Se ajustan estandarización y regresión logística multiclase con pesos balanceados usando solo entrenamiento. Validación selecciona la regularización por F1 macro. El puntaje softmax corresponde a la clase seleccionada y no está calibrado como probabilidad de defecto industrial.
Para reproducir, conservá models/active/extractor.pt. Desde una copia del paquete:
~~~powershell
py -3.12 -m venv .venv
$py=".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt -r requirements-train.txt
& $py -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
$env:OMP_NUM_THREADS="2"
& $py train.py
& $py -m unittest -v
~~~
El entrenamiento reemplaza la cabeza supervisada dentro de la copia y genera evidencia/test.csv y evidencia/metrics.json. El conjunto convertido ya viene en el paquete; importar.py sirve para recrear el inventario desde el ZIP original y requiere ImageMagick con soporte HEIC. El entrenamiento no necesita reimportar. Se incluyen las métricas, matriz de confusión y ejemplos en el informe.
