/**
 * app.js - Deep Generator
 * Plain page wiring: prompt -> translate (if Arabic) -> ONNX Runtime Web
 * (WebGPU) -> image on a canvas -> download.
 */
import { MODELS, DEFAULT_MODEL, fileUrl } from './models.js';
import { buildTokenizer, generateImage } from './sd-pipeline.js';

const $ = (id) => document.getElementById(id);
const CACHE_NAME = 'deep-generator-models-v1';

// ONNX Runtime Web comes from the classic <script> tag in index.html.
const ort = window.ort;
const ORT_BASE = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';
if (ort) {
  // Be explicit about where the wasm runtime lives (it sits next to the script
  // on the CDN) and keep it single threaded: the page is served by a plain
  // static server with no cross-origin isolation, so threads are not available.
  ort.env.wasm.wasmPaths = ORT_BASE;
  ort.env.wasm.numThreads = 1;
}

const state = { tokenizer: null, sessions: null, model: null, busy: false };

function setStatus(text) {
  $('status').textContent = text;
}

function setProgress(value, max) {
  const bar = $('bar');
  bar.hidden = false;
  bar.max = max;
  bar.value = value;
}

function warn(text) {
  const box = $('gpu');
  box.hidden = false;
  box.textContent = text;
}

/* ------------------------------------------------------------ WebGPU check */
async function probeWebGPU() {
  const ua = navigator.userAgent || '';
  const mobile = /Android|iPhone|iPad|iPod|Mobile/i.test(ua) || (navigator.maxTouchPoints > 1 && /Mac/.test(ua));
  const ram = navigator.deviceMemory || 0; // GB, Chrome only, capped at 8
  if (!navigator.gpu) return { ok: false, mobile, ram, reason: mobile ? 'متصفح الموبايل ده مش بيدعم WebGPU (محتاج Chrome على أندرويد 12 أو أحدث، أو Safari 26 على آيفون).' : 'المتصفح ده مش بيدعم WebGPU.' };
  try {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) return { ok: false, mobile, ram, reason: 'مالقيتش كارت شاشة متاح لـ WebGPU.' };
    const info = adapter.info || {};
    const maxBuffer = adapter.limits.maxBufferSize || 0;
    const strong = !mobile && maxBuffer >= 2 ** 31 && (ram === 0 || ram >= 8);
    return {
      ok: true,
      mobile,
      ram,
      maxBuffer,
      strong,
      shaderF16: adapter.features.has('shader-f16'),
      label: [info.vendor, info.architecture].filter(Boolean).join(' ') || 'WebGPU',
    };
  } catch (err) {
    return { ok: false, mobile, ram, reason: `WebGPU مش شغال: ${err.message}` };
  }
}

function friendlyError(err, model) {
  const m = String(err && err.message || err);
  if (/memory|alloc|buffer|OOM|out of/i.test(m) || err instanceof RangeError)
    return `الذاكرة خلصت وإحنا بنحمّل الموديل. ${model.id === 'sd-turbo' ? 'جرّب موديل Tiny-SD Lite الأخف، وأقفل التابات التانية.' : 'أقفل التابات والتطبيقات التانية وحاول تاني.'} (${m})`;
  if (/Failed to fetch|NetworkError|part missing|manifest/i.test(m)) return `فشل تنزيل ملفات الموديل. اتأكد من النت وحاول تاني. (${m})`;
  return `حصل خطأ: ${m}`;
}

/* --------------------------------------------------- model file downloading */
async function fetchWithProgress(url, onBytes) {
  const cache = await caches.open(CACHE_NAME).catch(() => null);
  if (cache) {
    const hit = await cache.match(url);
    if (hit) {
      const buf = await hit.arrayBuffer();
      onBytes(buf.byteLength, buf.byteLength, true);
      return buf;
    }
  }

  const res = await fetch(url, { mode: 'cors' });
  if (!res.ok) throw new Error(`${url} -> HTTP ${res.status}`);
  const total = Number(res.headers.get('content-length') || 0);

  // Store a copy in Cache Storage while we read it, so a reload is instant.
  let store = null;
  if (cache) {
    const [mine, copy] = res.body.tee();
    store = cache.put(url, new Response(copy)).catch(() => {});
    return await readStream(mine, total, onBytes);
  }
  return await readStream(res.body, total, onBytes);

  async function readStream(stream, size, report) {
    const reader = stream.getReader();
    const chunks = [];
    let received = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      received += value.length;
      report(received, size, false);
    }
    if (store) await store;
    const out = new Uint8Array(received);
    let offset = 0;
    for (const chunk of chunks) {
      out.set(chunk, offset);
      offset += chunk.length;
    }
    return out.buffer;
  }
}

/* ---- weights hosted in this repo: models/<name>.onnx.partNNN, joined automatically ---- */
const REPO_RAW = 'https://raw.githubusercontent.com/xdeebx1/deep-generator/main/models/';
const KEY_TO_FILE = { textEncoder: 'text_encoder', unet: 'unet', vaeDecoder: 'vae_decoder', vocab: 'vocab.json', merges: 'merges.txt' };

async function getJson(urls) {
  for (const u of urls) {
    try {
      const r = await fetch(u);
      if (r.ok) return { json: await r.json(), base: u.replace(/manifest\.json$/, '') };
    } catch {}
  }
  return null;
}

const manifestPromises = {};
async function repoBuffer(model, key, onBytes) {
  const mf = model.manifest || 'manifest.json';
  manifestPromises[mf] ||= getJson(['./models/' + mf, REPO_RAW + mf]);
  const found = await manifestPromises[mf];
  if (!found) throw new Error('manifest not found');
  const entry = found.json.files[KEY_TO_FILE[key]];
  const parts = entry.parts || [{ name: KEY_TO_FILE[key], size: entry.size }];
  const out = new Uint8Array(entry.size);
  let offset = 0;
  for (const part of parts) {
    let buf = null;
    for (const base of [found.base, REPO_RAW]) {
      try {
        const cache = await caches.open(CACHE_NAME).catch(() => null);
        const url = base + part.name;
        const hit = cache && (await cache.match(url));
        const res = hit || (await fetch(url));
        if (!res.ok) continue;
        if (!hit && cache) cache.put(url, res.clone()).catch(() => {});
        buf = new Uint8Array(await res.arrayBuffer());
        if (buf.length === part.size) break;
        buf = null;
      } catch {}
    }
    if (!buf) throw new Error('part missing: ' + part.name);
    out.set(buf, offset);
    offset += buf.length;
    onBytes(buf.length);
  }
  return out.buffer;
}

async function loadModel(model, onProgress) {
  if (state.model === model.id && state.sessions) return;

  const keys = ['vocab', 'merges', 'textEncoder', 'unet', 'vaeDecoder'];
  const sizes = {};
  const buffers = {};
  let loaded = 0;
  let totalKnown = model.downloadBytes;

  for (const key of keys) {
    const url = fileUrl(model, key);
    if (model.id === 'sd-turbo' || model.manifest) {
      try {
        buffers[key] = await repoBuffer(model, key, (n) => {
          onProgress(loaded + n, totalKnown);
          loaded += n;
        });
        loaded -= buffers[key].byteLength;
        loaded += buffers[key].byteLength;
        continue;
      } catch (err) {
        console.warn('repo copy failed, falling back to Hugging Face:', err.message);
      }
    }
    buffers[key] = await fetchWithProgress(url, (received, total) => {
      if (total) sizes[key] = total;
      const done = loaded + received;
      const totalBytes = Object.values(sizes).reduce((a, b) => a + b, 0) || totalKnown;
      onProgress(done, Math.max(totalBytes, done));
    });
    loaded += buffers[key].byteLength;
  }

  const tokenizer = buildTokenizer(
    JSON.parse(new TextDecoder().decode(buffers.vocab)),
    new TextDecoder().decode(buffers.merges),
  );

  const sessionOptions = {
    executionProviders: ['webgpu'],
    graphOptimizationLevel: 'all',
  };

  onProgress(0, 1, 'تحميل الموديل في الذاكرة...');
  const textEncoder = await ort.InferenceSession.create(buffers.textEncoder, sessionOptions);
  buffers.textEncoder = null;
  const unet = await ort.InferenceSession.create(buffers.unet, sessionOptions);
  buffers.unet = null;
  const vaeDecoder = await ort.InferenceSession.create(buffers.vaeDecoder, sessionOptions);
  buffers.vaeDecoder = null;

  state.tokenizer = tokenizer;
  state.sessions = { textEncoder, unet, vaeDecoder };
  state.model = model.id;
}

/* ------------------------------------------------------------------ drawing */
function draw(pixels, width, height) {
  const canvas = $('out');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  const image = ctx.createImageData(width, height);
  for (let i = 0, j = 0; i < pixels.length; i += 3, j += 4) {
    image.data[j] = pixels[i];
    image.data[j + 1] = pixels[i + 1];
    image.data[j + 2] = pixels[i + 2];
    image.data[j + 3] = 255;
  }
  ctx.putImageData(image, 0, 0);
  canvas.style.display = 'block';
  $('save').hidden = false;
}

/* -------------------------------------------------------------------- run it */
async function onGenerate() {
  if (state.busy) return;
  const model = MODELS[$('model').value] || MODELS[DEFAULT_MODEL];
  const rawPrompt = $('prompt').value.trim();
  if (!rawPrompt) {
    setStatus('اكتب وصف الأول.');
    return;
  }

  state.busy = true;
  $('go').disabled = true;
  $('save').hidden = true;

  try {
    let prompt = rawPrompt;
    if (/[\u0600-\u06FF]/.test(rawPrompt)) {
      setStatus('ترجمة الوصف للإنجليزي (الموديل بيفهم إنجليزي بس)...');
      try {
        const { translateToEnglish } = await import('./translate.js');
        const english = await translateToEnglish(rawPrompt);
        if (english) {
          prompt = english;
          setStatus(`الوصف بالإنجليزي: ${english}`);
        }
      } catch (err) {
        setStatus(`الترجمة مش متاحة (${err.message})، هنكمل بالوصف زي ما هو.`);
      }
    }

    const t0 = performance.now();
    await loadModel(model, (done, total, label) => {
      if (typeof label === 'string') setStatus(label);
      else setStatus(`تنزيل الموديل: ${(done / 1e6).toFixed(0)} / ${(total / 1e6).toFixed(0)} ميجا`);
      setProgress(done, total || 1);
    });

    const steps = Math.max(1, Math.min(50, Number($('steps').value) || model.defaults.steps));
    const seed = Number($('seed').value) || 0;

    const result = await generateImage({
      ort,
      sessions: state.sessions,
      tokenizer: state.tokenizer,
      model,
      prompt,
      steps,
      guidance: model.defaults.guidance,
      seed,
      size: state.mobile && model.id !== 'sd-turbo' ? 384 : model.defaults.size,
      onProgress: ({ stage, step, steps: total }) => {
        if (stage === 'text') setStatus('ترميز الوصف...');
        else if (stage === 'denoise') {
          setStatus(`الخطوة ${step} من ${total}`);
          setProgress(step, total);
        } else setStatus('فك الصورة...');
      },
    });

    draw(result.pixels, result.width, result.height);
    const seconds = ((performance.now() - t0) / 1000).toFixed(1);
    setStatus(`تم في ${seconds} ثانية. الوصف المرسل للموديل: ${prompt}`);
    setProgress(1, 1);
  } catch (err) {
    console.error(err);
    setStatus(friendlyError(err, model));
  } finally {
    state.busy = false;
    $('go').disabled = false;
  }
}

/* --------------------------------------------------------------------- boot */
(async function boot() {
  if (!ort) {
    warn('مكتبة ONNX Runtime مش اتحملت. اتأكد إن النت شغال وحدّث الصفحة.');
    setStatus('مكتبة ONNX Runtime مش موجودة.');
    return;
  }
  const select = $('model');
  for (const model of Object.values(MODELS)) {
    const option = document.createElement('option');
    option.value = model.id;
    option.textContent = `${model.label} — ${model.note}`;
    select.append(option);
  }

  select.addEventListener('change', () => {
    const model = MODELS[select.value];
    $('steps').value = model.defaults.steps;
  });

  const gpu = await probeWebGPU();
  state.mobile = gpu.mobile;
  const pick = gpu.ok && gpu.strong ? 'sd-turbo' : 'tiny-sd-lite';
  select.value = pick;
  $('steps').value = MODELS[pick].defaults.steps;
  if (gpu.ok) {
    const gb = gpu.maxBuffer ? (gpu.maxBuffer / 2 ** 30).toFixed(1) : '?';
    setStatus(`فحص الجهاز: ${gpu.mobile ? 'موبايل' : 'كمبيوتر'}، ${gpu.label}، رام ${gpu.ram || 'غير معروف'} جيجا، أكبر بفر ${gb} جيجا. الموديل المختار: ${MODELS[pick].label}.`);
    if (!gpu.strong) warn(gpu.mobile
      ? 'جهازك موبايل: اخترنا الموديل الخفيف (~600 ميجا بدل 2.5 جيجا) وصورة أصغر (384). متصفحات الموبايل بتحدد الذاكرة، فلو الصفحة قفلت وحدها جرّب تقفل التابات التانية. SD-Turbo غالباً مش هيشتغل على الموبايل.'
      : 'كارت الشاشة أو الرام مش كفاية لـ SD-Turbo غالباً، اخترنا الموديل الخفيف. تقدر تجرّب SD-Turbo بنفسك من القايمة.');
  }
  select.addEventListener('change', () => { if (select.value === 'sd-turbo' && gpu.ok && !gpu.strong) warn('SD-Turbo محتاج كارت شاشة قوي ورام 8 جيجا أو أكتر. ممكن يفشل على جهازك.'); });
  if (!gpu.ok) {
    warn(`${gpu.reason} جرّب Chrome أو Edge حديث على ويندوز، أو Chrome على أندرويد 12+.`);
    $('go').disabled = true;
    setStatus('WebGPU مش متاح، التوليد متوقف.');
    return;
  }
  if (!gpu.shaderF16) {
    warn('كارت الشاشة مش بيدعم shader-f16، التوليد هيكون بطيء جداً أو هيفشل.');
  }
  $('go').addEventListener('click', onGenerate);
  $('save').addEventListener('click', () => {
    $('out').toBlob((blob) => {
      const link = document.createElement('a');
      link.href = URL.createObjectURL(blob);
      link.download = `deep-generator-${Date.now()}.png`;
      link.click();
      URL.revokeObjectURL(link.href);
    }, 'image/png');
  });
})();
