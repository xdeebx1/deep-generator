#!/usr/bin/env node
/**
 * tools/verify-pipeline.mjs
 * ---------------------------------------------------------------------------
 * Runs the exact same pipeline module the browser page uses (assets/js/
 * sd-pipeline.js), but on onnxruntime-node, and writes a PNG.
 *
 * It is a development aid, not part of the web app:
 *
 *   npm i onnxruntime-node@1.31.1
 *   node tools/verify-pipeline.mjs --model tiny-sd --prompt "a red apple" \
 *        --steps 8 --guidance 7.5 --seed 7 --out /tmp/sample.png
 *
 * It downloads the ONNX files once into .cache/models/<id>/ (git-ignored).
 * ---------------------------------------------------------------------------
 */
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';
import * as ort from 'onnxruntime-node';
import { buildTokenizer, generateImage } from '../assets/js/sd-pipeline.js';
import { MODELS, fileUrl } from '../assets/js/models.js';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

function args() {
  const out = {};
  const argv = process.argv.slice(2);
  for (let i = 0; i < argv.length; i += 2) out[argv[i].replace(/^--/, '')] = argv[i + 1];
  return out;
}

/**
 * Extra fixtures used only by this CPU script. They are quantised (int8)
 * builds that are fast on a CPU but unsupported by the WebGPU backend, so
 * they are deliberately kept out of the shipped registry in models.js.
 */
const TEST_MODELS = {
  'tiny-sd-q4-taesd': {
    id: 'tiny-sd-q4-taesd',
    repo: 'vikasghodke/tiny-sd-webgpu-500mb',
    downloadBytes: 595000000,
    vaeScaleFactor: 0.18215,
    latentChannels: 4,
    outputRange: 'unit', // TAESD decoder outputs 0..1
    cfgMode: 'split', // the q4 unet has a fixed batch of 1
    io: {
      embeds: 'float32',
      sample: 'float32',
      timestep: 'int64',
      timestepDims: [1],
      latent: 'float32',
      inputIds: 'int32',
    },
    scheduler: {
      num_train_timesteps: 1000,
      beta_start: 0.00085,
      beta_end: 0.012,
      timestep_spacing: 'trailing',
      final_sigmas_type: 'zero',
    },
    defaults: { steps: 8, guidance: 1, size: 512 },
    files: {
      textEncoder: 'text_encoder_q4.onnx',
      unet: 'unet_q4.onnx',
      vaeDecoder: 'taesd_decoder_fp16.onnx',
      vocab: 'https://huggingface.co/RanaLLC/tiny-sd-onnx-fp16/resolve/main/tokenizer/vocab.json',
      merges: 'https://huggingface.co/RanaLLC/tiny-sd-onnx-fp16/resolve/main/tokenizer/merges.txt',
    },
  },

  'tiny-sd-int8': {
    id: 'tiny-sd-int8',
    repo: 'szFangshi/tiny-sd-int8',
    downloadBytes: 648148000,
    vaeScaleFactor: 0.18215,
    latentChannels: 4,
    io: {
      embeds: 'float32',
      sample: 'float32',
      timestep: 'float32',
      timestepDims: [],
      latent: 'float32',
      inputIds: 'int64',
    },
    scheduler: {
      num_train_timesteps: 1000,
      beta_start: 0.00085,
      beta_end: 0.012,
      timestep_spacing: 'trailing',
      final_sigmas_type: 'zero',
    },
    defaults: { steps: 8, guidance: 7.5, size: 512 },
    files: {
      textEncoder: 'text_encoder/model_int8.onnx',
      unet: 'unet/model_int8.onnx',
      vaeDecoder: 'vae_decoder/model.onnx',
      vocab: 'tokenizer/vocab.json',
      merges: 'tokenizer/merges.txt',
    },
  },
};

const a = args();
const model = MODELS[a.model] || TEST_MODELS[a.model] || MODELS['tiny-sd'];
if (!model) throw new Error(`unknown model ${a.model}`);

const prompt = a.prompt || 'a photo of a cat sitting on a wooden chair';
const steps = Number(a.steps ?? model.defaults.steps);
const guidance = Number(a.guidance ?? model.defaults.guidance);
const seed = Number(a.seed ?? 1);
const size = Number(a.size ?? model.defaults.size);
const outPath = a.out || path.join(ROOT, 'sample.png');

const cacheDir = path.join(ROOT, '.cache', 'models', model.id);
fs.mkdirSync(cacheDir, { recursive: true });

async function localFile(key) {
  const dest = path.join(cacheDir, model.files[key].replaceAll('/', '__'));
  if (fs.existsSync(dest) && fs.statSync(dest).size > 1024) return dest;
  const rel = model.files[key];
  const url = /^https?:/.test(rel) ? rel : fileUrl(model, key);
  process.stderr.write(`downloading ${key} <- ${url}\n`);
  const res = await fetch(url, { redirect: 'follow' });
  if (!res.ok) throw new Error(`${url} -> HTTP ${res.status}`);
  const buf = Buffer.from(await res.arrayBuffer());
  fs.writeFileSync(dest, buf);
  process.stderr.write(`  ${(buf.length / 1e6).toFixed(1)} MB\n`);
  return dest;
}

/* ---------------------------------------------------------------- PNG out */
const CRC_TABLE = (() => {
  const t = new Int32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c;
  }
  return t;
})();
function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}
function chunk(type, data) {
  const len = Buffer.alloc(4);
  len.writeUInt32BE(data.length);
  const body = Buffer.concat([Buffer.from(type, 'ascii'), data]);
  const crc = Buffer.alloc(4);
  crc.writeUInt32BE(crc32(body));
  return Buffer.concat([len, body, crc]);
}
function writePng(file, rgb, width, height) {
  const stride = width * 3;
  const raw = Buffer.alloc((stride + 1) * height);
  for (let y = 0; y < height; y++) {
    raw[y * (stride + 1)] = 0; // filter type 0
    Buffer.from(rgb.buffer, rgb.byteOffset + y * stride, stride).copy(raw, y * (stride + 1) + 1);
  }
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 2; // truecolour
  const png = Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    chunk('IHDR', ihdr),
    chunk('IDAT', zlib.deflateSync(raw, { level: 6 })),
    chunk('IEND', Buffer.alloc(0)),
  ]);
  fs.writeFileSync(file, png);
}

/* ------------------------------------------------------------------- run */
const t0 = Date.now();
const tokFiles = { vocab: await localFile('vocab'), merges: await localFile('merges') };
const tokenizer = buildTokenizer(
  JSON.parse(fs.readFileSync(tokFiles.vocab, 'utf8')),
  fs.readFileSync(tokFiles.merges, 'utf8'),
);
const ids = tokenizer.encode(prompt).ids;
process.stderr.write(`token ids: ${Array.from(ids.slice(0, 24)).join(',')} ...\n`);

const tokCache = {
  textEncoder: await localFile('textEncoder'),
  unet: await localFile('unet'),
  vaeDecoder: await localFile('vaeDecoder'),
};
const opts = {
  executionProviders: ['cpu'],
  graphOptimizationLevel: 'all',
  // Keep the memory arenas small: this script is also used on machines with
  // very little RAM (a 2 GB sandbox), where the default arenas push a 512x512
  // run over the limit.
  enableCpuMemArena: false,
  enableMemPattern: false,
  intraOpNumThreads: Number(a.threads || 0) || undefined,
};

/** Load a component on first use, free it when the stage is done (low memory mode). */
function lazy(loader) {
  let sess = null;
  return {
    get inputNames() {
      return sess ? sess.inputNames : [];
    },
    async run(feeds) {
      if (!sess) {
        const t = Date.now();
        sess = await loader();
        process.stderr.write(`  session ready in ${((Date.now() - t) / 1000).toFixed(1)}s (rss ${(process.memoryUsage().rss / 1e6).toFixed(0)}MB)\n`);
      }
      return sess.run(feeds);
    },
    free() {
      if (sess) {
        try {
          sess.release?.();
        } catch {}
        sess = null;
        global.gc?.();
        process.stderr.write(`  freed (rss ${(process.memoryUsage().rss / 1e6).toFixed(0)}MB)\n`);
      }
    },
  };
}

const lowmem = a.lowmem === '1';
/** Load the .onnx into a Buffer first, then drop it: lets the OS reclaim the
 *  file pages instead of keeping a 400+ MB mmap resident during inference. */
async function createSession(file) {
  if (a.buffer === '1') {
    let buf = await fs.promises.readFile(file);
    const sess = await ort.InferenceSession.create(buf, opts);
    buf = null;
    global.gc?.();
    return sess;
  }
  return ort.InferenceSession.create(file, opts);
}
const sessions = {
  textEncoder: lazy(() => createSession(tokCache.textEncoder)),
  unet: lazy(() => createSession(tokCache.unet)),
  vaeDecoder: lazy(() => createSession(tokCache.vaeDecoder)),
};
if (!lowmem) {
  // Eager mode: everything resident, like the browser page.
  for (const k of ['textEncoder', 'unet', 'vaeDecoder']) {
    const t = Date.now();
    await sessions[k].run ? null : null;
  }
}

const tGen = Date.now();
const res = await generateImage({
  ort,
  sessions,
  tokenizer,
  model,
  prompt,
  steps,
  guidance,
  seed,
  size,
  onStageEnd: (stage) => {
    if (lowmem) {
      if (stage === 'text') sessions.textEncoder.free();
      if (stage === 'denoise') sessions.unet.free();
    }
  },
  onProgress: (p) => {
    if (p.stage !== 'denoise') process.stderr.write(`[${p.stage}] `);
    else {
      process.stderr.write(`${p.step}/${p.steps} `);
      global.gc?.();
    }
  },
});
process.stderr.write('\n');
writePng(outPath, res.pixels, res.width, res.height);
console.log(
  JSON.stringify(
    {
      model: model.id,
      prompt,
      steps,
      guidance,
      seed,
      size,
      image: `${res.width}x${res.height}`,
      out: outPath,
      generate_ms: Date.now() - tGen,
      total_ms: Date.now() - t0,
    },
    null,
    2,
  ),
);
