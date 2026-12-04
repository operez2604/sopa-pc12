'use strict';

const el = (id) => document.getElementById(id);
const tabs = [...document.querySelectorAll('[data-section]')];
const initialMessage = 'Cargue una imagen para comenzar';
const analysisError = 'No fue posible analizar la imagen. Intente con otra captura.';
const session = () => ({ bitmap: null, file: null, result: null, sample: '' });
const inspections = { operacion: session(), demostracion: session() };
const available = new Map();

let section = 'operacion';
let authorization = '';
let busy = false;
let demoMode = 'b';
let soundEnabled = false;
let audio;
let cameraStream;
let cameraRequest = 0;

const context = () => section === 'demostracion' ? 'demostracion' : 'operacion';
const inspection = () => inspections[context()];
const mode = () => context() === 'demostracion' ? demoMode : 'b';

function route(path, parameters = {}) {
  const query = new URLSearchParams(parameters);
  if (context() === 'demostracion') query.set('scope', 'demostracion');
  return query.size ? path + '?' + query.toString() : path;
}

function showNotice(text = '', error = false) {
  el('notice').textContent = text;
  el('notice').classList.toggle('error', error);
}

function controls() {
  const state = inspection();
  const ready = available.get(mode())?.ready;
  const pendingReview = state.result?.id && !state.result.review;
  el('run').disabled = busy || !state.file || !authorization || !ready || Boolean(state.result);
  el('confirm').disabled = el('correct').disabled = busy || !pendingReview || !authorization;
  el('file').disabled = el('capture').disabled = el('open').disabled = busy;
  el('new').disabled = busy || !state.file;
  el('reload').disabled = busy || !authorization;
  el('sample').disabled = el('mode').disabled = busy;
  for (const tab of tabs) tab.disabled = busy;
}

async function task(fn, message = '') {
  if (busy) return;
  busy = true;
  controls();
  showNotice(message);
  try {
    await fn();
  } catch (error) {
    showNotice(error.message, true);
    playTone('error');
  } finally {
    busy = false;
    controls();
  }
}

async function api(path, options = {}, credentials = authorization) {
  const response = await fetch(path, {
    ...options,
    headers: { Authorization: credentials, ...options.headers },
  });
  if (!response.ok) {
    const { detail } = await response.json().catch(() => ({}));
    if (response.status === 401) throw Error('Revise el usuario y la contraseña.');
    throw Error(typeof detail === 'string' ? detail : 'No se pudo completar la operación.');
  }
  return [await response.json(), response.headers];
}

function renderResult() {
  const state = inspection();
  const result = state.result;
  const verdict = result?.verdict;
  el('result').textContent = verdict || 'Pendiente de inspección';
  el('plate').className = 'rightTop' + (verdict ? verdict === 'OK' ? ' ok' : ' alert' : '');
  el('glyph').textContent = verdict === 'OK' ? '✓' : verdict === 'DEFECTO' ? '!' : '—';
  el('score').textContent = result ? result.confidence.toFixed(3) : '—';
  el('latency').textContent = result ? result.inference_ms.toFixed(1) + ' ms' : '—';

  if (result?.review) {
    el('hint').textContent = result.review === verdict ? 'Resultado confirmado.' : 'Corrección registrada: ' + result.review + '.';
  } else if (result) {
    const region = result.detections.length ? 'Revise la región marcada en la imagen.'
      : verdict === 'DEFECTO' && result.mode === 'c' ? 'Posible defecto identificado. Revise la pieza completa.'
      : 'Revise la pieza.';
    const method = result.method === 'c_respaldo' ? 'Resultado obtenido mediante análisis alternativo. Verifique la pieza. '
      : context() === 'demostracion' && result.category ? 'Clase estimada: ' + result.category + '. ' : '';
    el('hint').textContent = method + region;
  } else {
    el('hint').textContent = !state.file ? initialMessage + '.'
      : !authorization ? 'Acceda para inspeccionar la imagen.'
      : available.get(mode())?.ready ? 'La imagen está lista para inspección.' : 'Modelo pendiente de activación.';
  }
}

function draw() {
  const state = inspection();
  const canvas = el('view');
  el('empty').hidden = Boolean(state.bitmap);
  canvas.hidden = !state.bitmap;
  el('filename').textContent = state.file?.name || '';
  if (!state.bitmap) {
    canvas.width = canvas.height = 1;
    return;
  }
  canvas.width = state.bitmap.width;
  canvas.height = state.bitmap.height;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(state.bitmap, 0, 0);
  ctx.lineWidth = Math.max(4, canvas.width * .006);
  ctx.strokeStyle = '#ff994c';
  ctx.fillStyle = ctx.strokeStyle;
  ctx.font = Math.max(16, Math.round(canvas.width * .025)) + 'px sans-serif';
  for (const box of state.result?.detections || []) {
    ctx.strokeRect(...box.bbox);
    const [x, y] = box.bbox;
    if (box.label) ctx.fillText(box.label, x, Math.max(20, y - 5));
  }
}

function renderInspection() {
  draw();
  renderResult();
  controls();
}

function reset() {
  inspection().bitmap?.close();
  inspections[context()] = session();
  el('file').value = '';
  if (context() === 'demostracion') el('sample').value = '';
  showNotice();
  renderInspection();
}

async function loadImage(file, sample = '') {
  if (file.size > 16 * 1024 * 1024) throw Error('Máximo 16 MB.');
  const bitmap = await createImageBitmap(file).catch(() => { throw Error('Imagen ilegible. Intente con otra captura.'); });
  if (bitmap.width * bitmap.height > 24_000_000) {
    bitmap.close();
    throw Error('Máximo 24 megapíxeles.');
  }
  const state = inspection();
  state.bitmap?.close();
  Object.assign(state, { bitmap, file, result: null, sample });
  if (context() === 'demostracion') el('sample').value = sample;
  renderInspection();
}

el('file').onchange = () => {
  const file = el('file').files[0];
  el('file').value = '';
  if (file) task(() => loadImage(file));
};

el('sample').onchange = () => {
  const name = el('sample').value;
  if (!name) return reset();
  // Keep the selector tied to the image that actually loaded, even if loading fails.
  el('sample').value = inspection().sample;
  task(async () => {
    const response = await fetch('/examples/' + encodeURIComponent(name));
    if (!response.ok) throw Error('No se pudo cargar la muestra.');
    const blob = await response.blob();
    await loadImage(new File([blob], name + '.jpg', { type: blob.type }), name);
  });
};

async function checkMode() {
  if (!authorization || available.has(mode())) return;
  const [info] = await api('/info?mode=' + mode());
  available.set(mode(), info);
}

el('mode').onchange = () => task(async () => {
  demoMode = el('mode').value;
  inspections.demostracion.result = null;
  renderInspection();
  await checkMode();
  renderResult();
});

el('new').onclick = () => {
  reset();
  el('file').focus();
};

const cell = (row, text, tag = false) => {
  const td = row.insertCell();
  if (!tag) {
    td.textContent = text;
    return td;
  }
  const span = document.createElement('span');
  span.className = 'tag' + (text === 'DEFECTO' ? ' alert' : '');
  span.textContent = text;
  td.append(span);
  return td;
};

async function refreshHistory() {
  const demo = context() === 'demostracion';
  const body = el('history');
  el('history-title').textContent = demo ? 'Historial de demostración' : 'Historial de inspección';
  body.replaceChildren();
  const [rows] = authorization ? await api(route('/history', { include_method: 'true' })) : [[]];
  for (const record of rows) {
    const row = body.insertRow();
    cell(row, new Date(record.timestamp).toLocaleString('es-SV'));
    cell(row, record.id.slice(0, 8)).title = record.id;
    cell(row, record.verdict, true);
    const method = record.metodo === 'c_respaldo' ? 'C (respaldo)' : record.mode?.toUpperCase() || '—';
    const methodCell = cell(row, demo && record.category ? method + ' · ' + record.category : method);
    if (record.motivo_respaldo === 'segmentacion_orientacion_b') methodCell.title = 'B no pudo segmentar u orientar la cacha';
    cell(row, record.qa || 'Pendiente', Boolean(record.qa));
    cell(row, !record.qa ? 'Pendiente' : record.qa === record.verdict ? 'Confirmación' : 'Corrección');
    cell(row, record.inference_ms.toFixed(1) + ' ms');
  }
  if (!rows.length) {
    const message = cell(body.insertRow(), authorization ? 'La primera inspección aparecerá aquí.' : 'Acceda para consultar las inspecciones guardadas.');
    message.colSpan = 7;
    message.className = 'blank';
  }
}

el('reload').onclick = () => task(refreshHistory);

for (const tab of tabs) {
  tab.onclick = () => task(async () => {
    if (section === 'capacitacion') stopNarration();
    section = tab.dataset.section;
    for (const item of tabs) {
      if (item === tab) item.setAttribute('aria-current', 'page');
      else item.removeAttribute('aria-current');
    }
    el('training').hidden = section !== 'capacitacion';
    el('demo').hidden = section !== 'demostracion';
    el('mesa').hidden = section === 'capacitacion' || section === 'historial';
    el('registro').hidden = section !== 'historial' && section !== 'demostracion';
    if (!el('mesa').hidden) {
      renderInspection();
      await checkMode();
      renderResult();
    }
    if (!el('registro').hidden) await refreshHistory();
  });
}

el('open').onclick = () => {
  el('status').textContent = '';
  el('login').showModal();
};
el('cancel').onclick = () => el('login').close();
el('login').addEventListener('close', () => { el('pass').value = ''; });
el('auth').onsubmit = async (event) => {
  event.preventDefault();
  const input = el('user').value + ':' + el('pass').value;
  const encoded = 'Basic ' + btoa(String.fromCharCode(...new TextEncoder().encode(input)));
  el('connect').disabled = true;
  el('status').textContent = '';
  try {
    const [info] = await api('/info?mode=' + mode(), {}, encoded);
    authorization = encoded;
    available.clear();
    available.set(mode(), info);
    el('led').classList.add('on');
    el('session').textContent = 'Conectado';
    el('open').textContent = 'Cuenta';
    el('login').close();
    renderResult();
    if (!el('registro').hidden) await task(refreshHistory);
  } catch (error) {
    el('status').textContent = error.message;
    playTone('error');
  } finally {
    el('connect').disabled = false;
    controls();
  }
};

el('run').onclick = () => task(async () => {
  const state = inspection();
  const data = new FormData();
  data.append('file', state.file);
  let result, headers;
  try {
    const endpoint = context() === 'demostracion' ? route('/predict', { mode: mode() }) : '/predict/auto';
    [result, headers] = await api(endpoint, { method: 'POST', body: data });
  } catch (error) {
    throw Error(analysisError + ' ' + error.message);
  }
  state.result = {
    ...result,
    id: headers.get('X-Inspection-ID'),
    category: headers.get('X-Predicted-Category'),
    method: headers.get('X-Inspection-Method'),
  };
  renderInspection();
  showNotice('Inspección completada');
  playTone(result.verdict);
  if (!el('registro').hidden) await refreshHistory();
}, 'Analizando pieza…');

function review(correct) {
  return task(async () => {
    const result = inspection().result;
    const verdict = correct ? result.verdict === 'OK' ? 'DEFECTO' : 'OK' : result.verdict;
    const [saved] = await api(route('/review/' + encodeURIComponent(result.id)), {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ verdict }),
    });
    result.review = saved.qa;
    renderResult();
    showNotice(correct ? 'Corrección registrada' : 'Resultado confirmado');
    playTone('confirm');
    if (!el('registro').hidden) await refreshHistory();
  });
}

el('confirm').onclick = () => review(false);
el('correct').onclick = () => review(true);

if (navigator.mediaDevices?.getUserMedia) el('capture').hidden = false;
el('camera-close').onclick = () => el('camera').close();
el('camera').addEventListener('close', () => {
  cameraRequest++;
  cameraStream?.getTracks().forEach((track) => track.stop());
  cameraStream = null;
  el('camera-feed').srcObject = null;
});

el('capture').onclick = async () => {
  const request = ++cameraRequest;
  const dialog = el('camera');
  const video = el('camera-feed');
  el('camera-status').textContent = 'Solicitando acceso a la cámara del dispositivo…';
  el('camera-shot').disabled = true;
  dialog.showModal();
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: { facingMode: { ideal: 'environment' } } });
    if (request !== cameraRequest || !dialog.open) {
      stream.getTracks().forEach((track) => track.stop());
      return;
    }
    cameraStream = stream;
    video.srcObject = stream;
    await video.play();
    if (request !== cameraRequest || !dialog.open) return;
    el('camera-status').textContent = 'Coloque la pieza dentro del encuadre.';
    el('camera-shot').disabled = !video.videoWidth;
  } catch (error) {
    if (request !== cameraRequest || !dialog.open) return;
    el('camera-status').textContent = 'No fue posible usar la cámara del dispositivo. Puede cargar una imagen. ' + error.message;
    playTone('error');
  }
};

el('camera-shot').onclick = () => {
  const video = el('camera-feed');
  const canvas = document.createElement('canvas');
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  if (!canvas.width || !canvas.height) return;
  canvas.getContext('2d').drawImage(video, 0, 0);
  el('camera').close();
  task(async () => {
    const blob = await new Promise((resolve) => canvas.toBlob(resolve, 'image/jpeg', .95));
    if (!blob) throw Error('No fue posible capturar la imagen.');
    await loadImage(new File([blob], 'captura.jpg', { type: 'image/jpeg' }));
  });
};

const tones = {
  OK: [[523, 0, .12], [659, .10, .16]],
  DEFECTO: [[392, 0, .16], [330, .18, .15]],
  confirm: [[587, 0, .16]],
  error: [[262, 0, .15], [220, .16, .13]],
};

function playTone(name) {
  if (!soundEnabled || !audio || audio.state !== 'running') return;
  const start = audio.currentTime;
  for (const [hz, offset, duration] of tones[name]) {
    const wave = audio.createOscillator();
    const volume = audio.createGain();
    const time = start + offset;
    wave.frequency.setValueAtTime(hz, time);
    volume.gain.setValueAtTime(0, time);
    volume.gain.linearRampToValueAtTime(.065, time + .022);
    volume.gain.linearRampToValueAtTime(0, time + duration);
    wave.connect(volume).connect(audio.destination);
    wave.start(time);
    wave.stop(time + duration);
    wave.addEventListener('ended', () => { wave.disconnect(); volume.disconnect(); }, { once: true });
  }
}

const Audio = window.AudioContext || window.webkitAudioContext;
if (!Audio) el('sound').disabled = true;
el('sound').onclick = async () => {
  const button = el('sound');
  button.disabled = true;
  try {
    if (soundEnabled) soundEnabled = false;
    else {
      audio ||= new Audio();
      await audio.resume();
      soundEnabled = audio.state === 'running';
      if (soundEnabled) playTone('confirm');
    }
  } catch {
    soundEnabled = false;
    showNotice('Los sonidos no están disponibles en este navegador.', true);
  } finally {
    button.setAttribute('aria-pressed', String(soundEnabled));
    button.textContent = soundEnabled ? 'Sonidos: sí' : 'Sonidos: no';
    button.disabled = false;
  }
};

const steps = [
  ['Coloque la pieza', 'Apoye la pieza sobre una superficie estable y limpia. Use luz uniforme, evite reflejos y deje visible la zona que debe revisar.'],
  ['Cargue o capture la imagen', 'Abra la Mesa de inspección y pulse Cargar imagen. Si la cámara del dispositivo está disponible, puede usar Capturar imagen y comprobar el encuadre antes de tomar la foto.'],
  ['Inicie la inspección', 'Acceda con su usuario y pulse Inspeccionar. Espere a que termine el análisis sin cambiar la imagen.'],
  ['Lea el resultado', 'OK indica que el modelo no detectó un defecto en esa captura. DEFECTO indica que encontró indicios que debe revisar. Usted toma la decisión final.'],
  ['Revise la región señalada', 'Si aparece un recuadro, examine esa parte de la pieza. Si no aparece, revise la pieza completa.'],
  ['Confirme o corrija', 'Si la revisión coincide con el resultado, pulse Confirmar resultado. Si llega a la decisión contraria, pulse Corregir resultado.'],
  ['Consulte el historial', 'Abra Historial para consultar la fecha, el resultado del modelo y la decisión registrada por el inspector.'],
  ['Comience otra inspección', 'Vuelva a Mesa de inspección y pulse Nueva inspección. La pantalla queda lista para otra imagen y el historial conserva la decisión.'],
];

let step = 0;
let practice = null;
const synthesis = window.speechSynthesis;
const localSpanishVoice = () => synthesis?.getVoices().find((voice) => voice.localService && /^es(?:[-_]|$)/i.test(voice.lang));

function stopNarration() {
  synthesis?.cancel();
  el('narrate').textContent = 'Escuchar este paso';
}

function renderTraining() {
  stopNarration();
  el('progress-text').textContent = 'Paso ' + (step + 1) + ' de ' + steps.length;
  el('training-progress').value = step + 1;
  el('step-title').textContent = steps[step][0];
  el('step-text').textContent = steps[step][1];
  el('step-back').disabled = step === 0;
  el('step-next').textContent = step === steps.length - 1 ? 'Ir a la práctica' : 'Avanzar';
}

el('step-back').onclick = () => { step--; renderTraining(); };
el('step-next').onclick = () => {
  if (step < steps.length - 1) {
    step++;
    renderTraining();
  } else {
    stopNarration();
    el('practice').hidden = false;
    el('practice-title').focus();
  }
};

if (synthesis) {
  const updateVoice = () => { el('narrate').hidden = !localSpanishVoice(); };
  synthesis.addEventListener('voiceschanged', updateVoice);
  updateVoice();
  el('narrate').onclick = () => {
    if (synthesis.speaking || synthesis.pending) return stopNarration();
    const voice = localSpanishVoice();
    if (!voice) return;
    const reading = new SpeechSynthesisUtterance(steps[step].join('. '));
    reading.voice = voice;
    reading.lang = voice.lang;
    reading.rate = .94;
    const finished = () => { el('narrate').textContent = 'Escuchar este paso'; };
    reading.onend = reading.onerror = finished;
    el('narrate').textContent = 'Detener narración';
    synthesis.speak(reading);
  };
}

const cases = [
  { image: '/examples/buenos', verdict: 'OK' },
  { image: '/examples/abolladura', verdict: 'DEFECTO' },
];
for (const button of document.querySelectorAll('[data-practice]')) {
  button.onclick = () => {
    practice = cases[Number(button.dataset.practice)];
    const img = el('practice-image');
    img.hidden = true;
    el('practice-choices').hidden = true;
    el('practice-feedback').textContent = '';
    const selected = practice;
    img.onload = () => {
      if (practice !== selected) return;
      img.hidden = false;
      el('practice-choices').hidden = false;
    };
    img.onerror = () => { el('practice-feedback').textContent = 'No se pudo cargar la foto de práctica.'; };
    img.src = selected.image;
    if (img.complete && img.naturalWidth) img.onload();
  };
}
for (const button of document.querySelectorAll('[data-answer]')) {
  button.onclick = () => {
    if (!practice) return;
    const matches = button.dataset.answer === practice.verdict;
    el('practice-feedback').textContent = (matches ? 'Su decisión coincide con la revisión de referencia: '
      : 'Revise la pieza nuevamente. La decisión de referencia es ') + practice.verdict + '.';
  };
}

renderTraining();
renderInspection();
