const $ = id => document.getElementById(id);
const video = $('video');
let config, socket, source = 'file', running = false, capturing = false, stream, audioContext, capture;
let sample, frameTimer, captureOrigin, cameraSecond = 0, cameraFrames = [];
const liveRows = new Map();

function icons() { if (window.lucide) lucide.createIcons(); }
function status(text) { $('status').textContent = text; }
function error(message) { $('error').textContent = message; $('error').hidden = false; }
function formatTime(value) { return `${Math.floor(value / 60)}:${String(Math.floor(value % 60)).padStart(2, '0')}`; }
function captionRow(second, text, container) {
  const row = document.createElement('div');
  row.className = 'caption-row';
  const time = document.createElement('span');
  time.className = 'caption-time';
  time.textContent = formatTime(second);
  const content = document.createElement('div');
  content.textContent = text;
  row.append(time, content);
  container.append(row);
  return { row, content };
}
function setRunning(value) {
  running = value;
  for (const id of ['start', 'row', 'fps', 'file-mode', 'camera-mode']) $(id).disabled = value;
  for (const id of ['stop', 'text', 'send']) $(id).disabled = !value;
}
async function loadSample() {
  const response = await fetch(`/api/sample?row=${Number($('row').value)}`);
  if (!response.ok) throw new Error((await response.json()).detail);
  sample = await response.json();
  video.srcObject = null;
  video.src = sample.video_url;
  video.muted = false;
  video.controls = true;
  $('sample-id').textContent = sample.id;
  $('duration').textContent = formatTime(sample.duration);
  $('references').replaceChildren();
  for (const caption of sample.references) captionRow(caption.time, caption.text, $('references'));
}
async function setSource(value) {
  if (running) return;
  source = value;
  $('file-mode').setAttribute('aria-pressed', value === 'file');
  $('camera-mode').setAttribute('aria-pressed', value === 'camera');
  $('row-label').hidden = value === 'camera';
  if (value === 'file') await loadSample();
  else {
    video.removeAttribute('src');
    video.load();
    $('sample-id').textContent = 'Camera';
    $('duration').textContent = '';
    $('references').replaceChildren();
  }
}
function bytesBase64(bytes) {
  let result = '';
  for (let i = 0; i < bytes.length; i += 8192) result += String.fromCharCode(...bytes.subarray(i, i + 8192));
  return btoa(result);
}
async function prepareCamera() {
  if (!navigator.mediaDevices) throw new Error('Camera access requires localhost or HTTPS');
  stream = await navigator.mediaDevices.getUserMedia({ video: { width: 1280, height: 720 }, audio: true });
  video.srcObject = stream;
  video.muted = true;
  video.controls = false;
  await video.play();
  audioContext = new AudioContext({ sampleRate: 16000 });
  await audioContext.audioWorklet.addModule('/static/capture-worklet.js');
  capture = new AudioWorkletNode(audioContext, 'tilestream-capture');
  audioContext.createMediaStreamSource(stream).connect(capture);
  capture.connect(audioContext.destination);
  await audioContext.resume();
}
function startCamera(fps) {
  capturing = true;
  cameraSecond = 0;
  cameraFrames = [];
  captureOrigin = performance.now();
  const canvas = document.createElement('canvas');
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  const ctx = canvas.getContext('2d');
  function snapshot() {
    if (!capturing) return;
    const timestamp = (performance.now() - captureOrigin) / 1000;
    const existing = cameraFrames.filter(frame => Math.floor(frame.timestamp) === Math.floor(timestamp)).length;
    if (existing >= Math.ceil(fps)) return;
    ctx.drawImage(video, 0, 0);
    cameraFrames.push({ timestamp, jpeg: canvas.toDataURL('image/jpeg', .8).split(',')[1] });
  }
  snapshot();
  frameTimer = setInterval(snapshot, 1000 / fps);
  capture.port.onmessage = event => {
    if (!capturing || socket?.readyState !== WebSocket.OPEN) return;
    const frames = cameraFrames.filter(frame => frame.timestamp >= cameraSecond && frame.timestamp < cameraSecond + 1);
    cameraFrames = cameraFrames.filter(frame => frame.timestamp >= cameraSecond + 1);
    if (socket.bufferedAmount > 8 * 1024 * 1024) {
      error('Connection cannot keep up with capture');
      stop();
      return;
    }
    socket.send(JSON.stringify({ type: 'input.window', second: cameraSecond++, frames, audio: bytesBase64(new Uint8Array(event.data)) }));
  };
  capture.port.postMessage('start');
}
async function stopCapture() {
  capturing = false;
  clearInterval(frameTimer);
  frameTimer = null;
  if (stream) for (const track of stream.getTracks()) track.stop();
  stream = null;
  const context = audioContext;
  audioContext = null;
  if (context && context.state !== 'closed') await context.close();
  capture = null;
  video.pause();
}
async function stop() {
  $('stop').disabled = true;
  $('text').disabled = true;
  $('send').disabled = true;
  await stopCapture();
  if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify({ type: 'input.done' }));
  status('Finishing');
}
async function start() {
  $('error').hidden = true;
  $('generated').replaceChildren();
  $('caption').textContent = '';
  liveRows.clear();
  $('context').textContent = `0 / ${config.max_model_len.toLocaleString()}`;
  $('budget').value = 0;
  $('window').textContent = '0';
  $('lag').textContent = '0.00 s';
  $('decision').textContent = 'Silent';
  setRunning(true);
  status('Connecting');
  try {
    if (source === 'camera') await prepareCamera();
    else {
      video.currentTime = 0;
      video.muted = false;
      await video.play();
      video.pause();
    }
    socket = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/v1/tilestream/realtime`);
    const connection = socket;
    socket.onmessage = async message => {
      if (socket !== connection) return;
      const event = JSON.parse(message.data);
      if (event.type === 'session.created') {
        socket.send(JSON.stringify({ type: 'session.start', source, row: Number($('row').value), fps: Number($('fps').value) }));
      } else if (event.type === 'session.ready') {
        status('Listening');
        if (source === 'file') { video.currentTime = 0; video.controls = false; await video.play(); }
        else startCamera(event.fps);
      } else if (event.type === 'input.ack') {
        $('window').textContent = String(event.second + 1);
      } else if (event.type === 'window.decision') {
        $('decision').textContent = event.speaking ? `${event.rate} tokens/s` : 'Silent';
        status(event.speaking ? 'Speaking' : 'Listening');
        $('caption').textContent = '';
      } else if (event.type === 'response.text.delta') {
        let item = liveRows.get(event.second);
        if (!item) { item = captionRow(event.second, '', $('generated')); liveRows.set(event.second, item); }
        item.content.textContent += event.delta;
        $('caption').textContent = item.content.textContent;
        $('generated').scrollTop = $('generated').scrollHeight;
      } else if (event.type === 'window.done') {
        let item = liveRows.get(event.second);
        if (event.text) {
          if (!item) { item = captionRow(event.second, event.text, $('generated')); liveRows.set(event.second, item); }
          item.content.textContent = event.text;
          $('caption').textContent = event.text;
        }
        $('context').textContent = `${event.context_tokens.toLocaleString()} / ${event.max_model_len.toLocaleString()}`;
        $('budget').value = event.context_tokens;
        $('lag').textContent = `${event.lag_seconds.toFixed(2)} s`;
      } else if (event.type === 'input.stopped') {
        await stopCapture();
        status('Context limit');
      } else if (event.type === 'session.done') {
        status(event.reason === 'context_limit' ? 'Context limit reached' : 'Finished');
        await stopCapture();
        video.controls = source === 'file';
        setRunning(false);
      } else if (event.type === 'error') {
        error(event.message);
        status('Stopped');
        await stopCapture();
        setRunning(false);
      }
    };
    socket.onerror = () => error('WebSocket connection failed');
    socket.onclose = async () => {
      if (socket !== connection) return;
      if (running) { status('Disconnected'); await stopCapture(); setRunning(false); }
    };
  } catch (exc) {
    error(exc.message);
    await stopCapture();
    setRunning(false);
    status('Stopped');
  }
}
$('start').onclick = start;
$('stop').onclick = stop;
$('row').onchange = () => loadSample().catch(exc => error(exc.message));
$('file-mode').onclick = () => setSource('file').catch(exc => error(exc.message));
$('camera-mode').onclick = () => setSource('camera').catch(exc => error(exc.message));
$('text-form').onsubmit = event => {
  event.preventDefault();
  const text = $('text').value.trim();
  if (text && socket?.readyState === WebSocket.OPEN) {
    socket.send(JSON.stringify({ type: 'input.text', text }));
    $('text').value = '';
  }
};
for (const [tab, panel] of [['generated-tab', 'generated'], ['reference-tab', 'references']]) {
  $(tab).onclick = () => {
    $('generated').hidden = panel !== 'generated';
    $('references').hidden = panel !== 'references';
    $('generated-tab').setAttribute('aria-selected', panel === 'generated');
    $('reference-tab').setAttribute('aria-selected', panel === 'references');
  };
}
video.ontimeupdate = () => {
  for (const row of $('references').children) row.classList.remove('active');
  if (sample) {
    let index = -1;
    for (let i = 0; i < sample.references.length; i++) if (sample.references[i].time <= video.currentTime) index = i;
    if (index >= 0) $('references').children[index]?.classList.add('active');
  }
};
window.addEventListener('beforeunload', () => { socket?.close(); if (stream) for (const track of stream.getTracks()) track.stop(); });
(async () => {
  try {
    config = await (await fetch('/api/config')).json();
    $('model').textContent = config.model;
    $('fps').value = config.fps;
    $('row').max = config.rows - 1;
    $('budget').max = config.max_model_len;
    $('context').textContent = `0 / ${config.max_model_len.toLocaleString()}`;
    await loadSample();
    icons();
  } catch (exc) { error(exc.message); $('start').disabled = true; }
})();
