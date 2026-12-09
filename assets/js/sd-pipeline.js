/**
 * sd-pipeline.js
 * ---------------------------------------------------------------------------
 * A small, dependency-free Stable-Diffusion-family text-to-image pipeline
 * that runs on ONNX Runtime (Web in the browser, Node in the CLI test).
 *
 * It contains:
 *   1. CLIP byte-pair tokenizer (same vocabulary as SD 1.x / 2.x / Turbo)
 *   2. Euler-discrete noise schedule (matches diffusers' EulerDiscreteScheduler)
 *   3. The denoise loop, with optional classifier-free guidance
 *   4. VAE decode + RGB conversion
 *
 * The runtime (`ort`) is injected, so the exact same code path is used by
 * index.html (onnxruntime-web) and tools/verify-pipeline.mjs (onnxruntime-node).
 * ---------------------------------------------------------------------------
 */

/* ========================================================================== *
 * 1. CLIP tokenizer
 * ========================================================================== */

/** GPT-2 / CLIP byte -> printable unicode map. */
const BYTES_TO_UNICODE = (() => {
  const bs = [];
  for (let i = 33; i <= 126; i++) bs.push(i);
  for (let i = 161; i <= 172; i++) bs.push(i);
  for (let i = 174; i <= 255; i++) bs.push(i);
  const cs = bs.slice();
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n);
      n += 1;
    }
  }
  const map = new Array(256);
  for (let i = 0; i < bs.length; i++) map[bs[i]] = String.fromCodePoint(cs[i]);
  return map;
})();

const UNICODE_TO_BYTES = (() => {
  const map = new Map();
  for (let b = 0; b < 256; b++) map.set(BYTES_TO_UNICODE[b], b);
  return map;
})();

/** CLIP's pre-tokenizer regex (the `\p{N}` class is deliberately single-digit). */
const CLIP_PATTERN =
  /<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+/giu;

export const CLIP_BOS = 49406;
export const CLIP_EOS = 49407;

/**
 * Build a tokenizer from the two files CLIP ships (vocab.json + merges.txt).
 * @param {Record<string, number>} vocab
 * @param {string} mergesText
 */
export function buildTokenizer(vocab, mergesText) {
  // Merge ranks: "a b" -> index. transformers skips the "#version" header line.
  const ranks = new Map();
  const lines = mergesText.split('\n');
  let rank = 0;
  for (const raw of lines) {
    const line = raw.trim();
    if (!line || line.startsWith('#')) continue;
    ranks.set(line, rank++);
  }

  const cache = new Map();

  function bpe(token) {
    const hit = cache.get(token);
    if (hit) return hit;
    let word = token.split('');
    word[word.length - 1] += '</w>';
    while (word.length > 1) {
      let bestRank = Infinity;
      let bestIdx = -1;
      for (let i = 0; i < word.length - 1; i++) {
        const r = ranks.get(word[i] + ' ' + word[i + 1]);
        if (r !== undefined && r < bestRank) {
          bestRank = r;
          bestIdx = i;
        }
      }
      if (bestIdx === -1) break;
      word = word
        .slice(0, bestIdx)
        .concat([word[bestIdx] + word[bestIdx + 1]])
        .concat(word.slice(bestIdx + 2));
    }
    const out = [];
    for (const w of word) {
      const id = vocab[w];
      if (id !== undefined) out.push(id);
    }
    cache.set(token, out);
    return out;
  }

  /** Basic whitespace clean + lowercase (what CLIPTokenizer does by default). */
  function normalize(text) {
    return text.normalize('NFKC').replace(/\s+/g, ' ').trim().toLowerCase();
  }

  /**
   * @param {string} text
   * @param {number} maxLength usually 77
   * @returns {{ ids: Int32Array, tokens: string[] }}
   */
  function encode(text, maxLength = 77) {
    const ids = [CLIP_BOS];
    const pieces = normalize(text).match(CLIP_PATTERN) || [];
    for (const piece of pieces) {
      // Byte-encode the piece, then BPE over the printable form.
      let printable = '';
      for (const byte of new TextEncoder().encode(piece)) {
        printable += BYTES_TO_UNICODE[byte];
      }
      for (const id of bpe(printable)) ids.push(id);
      if (ids.length >= maxLength - 1) break;
    }
    ids.push(CLIP_EOS);
    const tokens = ids.slice(0, maxLength);
    while (tokens.length < maxLength) tokens.push(0); // pad token "!" = 0 in these exports
    return { ids: Int32Array.from(tokens), tokens: pieces };
  }

  return { encode, normalize, vocab };
}

/* ========================================================================== *
 * 2. Euler-discrete scheduler (mirrors diffusers EulerDiscreteScheduler)
 * ========================================================================== */

/**
 * @param {object} cfg scheduler_config.json of the exported model
 * @param {number} steps number of inference steps
 */
export function eulerSchedule(cfg, steps) {
  const trainSteps = cfg.num_train_timesteps ?? 1000;
  const betaStart = cfg.beta_start ?? 0.00085;
  const betaEnd = cfg.beta_end ?? 0.012;
  // scaled_linear schedule
  const betas = new Float64Array(trainSteps);
  for (let i = 0; i < trainSteps; i++) {
    const t = i / (trainSteps - 1);
    const s = Math.sqrt(betaStart) + t * (Math.sqrt(betaEnd) - Math.sqrt(betaStart));
    betas[i] = s * s;
  }
  // cumulative product of alphas
  const alphasCumprod = new Float64Array(trainSteps);
  let acc = 1;
  for (let i = 0; i < trainSteps; i++) {
    acc *= 1 - betas[i];
    alphasCumprod[i] = acc;
  }
  const sigmaAt = (i) => Math.sqrt((1 - alphasCumprod[i]) / alphasCumprod[i]);

  // timesteps: "trailing" spacing
  const stepRatio = trainSteps / steps;
  const timesteps = [];
  for (let t = trainSteps; t > 0; t -= stepRatio) timesteps.push(Math.round(t) - 1);
  timesteps.length = steps;

  // sigmas: linear interpolation of the sigma table at those timesteps, plus 0
  const sigmas = timesteps.map((t) => sigmaAt(t));
  const finalSigma = cfg.final_sigmas_type === 'sigma_min' ? sigmaAt(0) : 0;
  sigmas.push(finalSigma);

  const initNoiseSigma = Math.max(...Array.from({ length: trainSteps }, (_, i) => sigmaAt(i)));
  return { timesteps, sigmas, initNoiseSigma };
}

/* ========================================================================== *
 * 3. Tiny deterministic RNG (seeded, so a prompt+seed reproduces an image)
 * ========================================================================== */

export function makeRng(seed) {
  let s = (seed >>> 0) || 1;
  const next = () => {
    // mulberry32
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  /** Box-Muller gaussian, cached second value. */
  let spare = null;
  const gauss = () => {
    if (spare !== null) {
      const v = spare;
      spare = null;
      return v;
    }
    let u = 0;
    let v = 0;
    while (u === 0) u = next();
    while (v === 0) v = next();
    const mag = Math.sqrt(-2 * Math.log(u));
    spare = mag * Math.sin(2 * Math.PI * v);
    return mag * Math.cos(2 * Math.PI * v);
  };
  return { next, gauss };
}

/* ========================================================================== *
 * 4. float16 helpers (only used by models exported with fp16 I/O)
 * ========================================================================== */

export function f32ToF16(value) {
  const f32 = new Float32Array(1);
  const i32 = new Int32Array(f32.buffer);
  f32[0] = value;
  const x = i32[0];
  const sign = (x >>> 16) & 0x8000;
  let exp = (x >>> 23) & 0xff;
  let mant = x & 0x7fffff;
  if (exp === 0xff) return sign | 0x7c00 | (mant ? 0x200 : 0);
  let e = exp - 127 + 15;
  if (e >= 0x1f) return sign | 0x7c00;
  if (e <= 0) {
    if (e < -10) return sign;
    mant |= 0x800000;
    const shift = 14 - e;
    const half = 1 << (shift - 1);
    let m = (mant + half) >> shift;
    return sign | m;
  }
  const half = 1 << 12;
  mant = (mant + half) >> 13;
  if (mant === 0x400) {
    mant = 0;
    e += 1;
    if (e >= 0x1f) return sign | 0x7c00;
  }
  return sign | (e << 10) | mant;
}

export function f16BitsToF32(h) {
  const sign = h & 0x8000 ? -1 : 1;
  const exp = (h >> 10) & 0x1f;
  const mant = h & 0x3ff;
  if (exp === 0) return sign * mant * 2 ** -24;
  if (exp === 0x1f) return mant ? NaN : sign * Infinity;
  return sign * (1 + mant / 1024) * 2 ** (exp - 15);
}

function toF16Array(f32) {
  const out = new Uint16Array(f32.length);
  for (let i = 0; i < f32.length; i++) out[i] = f32ToF16(f32[i]);
  return out;
}

function fromF16Array(u16) {
  const out = new Float32Array(u16.length);
  for (let i = 0; i < u16.length; i++) out[i] = f16BitsToF32(u16[i]);
  return out;
}

/* ========================================================================== *
 * 5. The pipeline
 * ========================================================================== */

/** Sensible defaults per exported model family. */
export const DEFAULT_GUIDANCE = 0;

/**
 * @param {object} o
 * @param {any} o.ort onnxruntime-web or onnxruntime-node namespace
 * @param {{textEncoder:any, unet:any, vaeDecoder:any}} o.sessions
 * @param {ReturnType<typeof buildTokenizer>} o.tokenizer
 * @param {object} o.model entry from models.js
 * @param {string} o.prompt english prompt
 * @param {string} [o.negativePrompt]
 * @param {number} [o.steps]
 * @param {number} [o.guidance]
 * @param {number} [o.seed]
 * @param {number} [o.size] square output size (multiple of 8)
 * @param {(p:{stage:string,step:number,steps:number})=>void} [o.onProgress]
 */
export async function generateImage(o) {
  const {
    ort,
    sessions,
    tokenizer,
    model,
    prompt,
    negativePrompt = '',
    steps = model.defaults?.steps ?? 1,
    guidance = model.defaults?.guidance ?? 0,
    seed = 0,
    size = model.defaults?.size ?? 512,
    onProgress = () => {},
    onStageEnd = () => {},
  } = o;

  const io = model.io || {};
  const latentSize = size / 8;
  const channels = model.latentChannels ?? 4;

  const tensor = (type, data, dims) => new ort.Tensor(type, data, dims);
  const inputIdsType = io.inputIds || 'int32';
  const embedsType = io.embeds || 'float32';
  const sampleType = io.sample || 'float32';
  const timestepType = io.timestep || 'int64';

  // ---- text encoding -----------------------------------------------------
  onProgress({ stage: 'text', step: 0, steps });
  const condIds = tokenizer.encode(prompt).ids;
  const useCfg = guidance > 1;
  const uncondIds = useCfg ? tokenizer.encode(negativePrompt || '').ids : null;

  const encodeOne = async (ids) => {
    const out = await sessions.textEncoder.run({
      input_ids: tensor(
        inputIdsType,
        inputIdsType === 'int64' ? BigInt64Array.from(ids, (v) => BigInt(v)) : ids,
        [1, ids.length],
      ),
    });
    const raw = out.last_hidden_state;
    const hidden = raw.type === 'float16' ? fromF16Array(raw.data) : raw.data;
    const dims = raw.dims; // [1, 77, C]
    return { data: hidden, dims };
  };

  const cond = await encodeOne(condIds);
  const seqLen = cond.dims[1];
  const hiddenDim = cond.dims[2];
  let embeds;
  if (useCfg) {
    const uncond = await encodeOne(uncondIds);
    embeds = new Float32Array(2 * seqLen * hiddenDim);
    embeds.set(uncond.data.subarray(0, seqLen * hiddenDim), 0);
    embeds.set(cond.data.subarray(0, seqLen * hiddenDim), seqLen * hiddenDim);
  } else {
    embeds = new Float32Array(seqLen * hiddenDim);
    embeds.set(cond.data.subarray(0, seqLen * hiddenDim), 0);
  }
  onStageEnd('text');
  const embedDims = [useCfg ? 2 : 1, seqLen, hiddenDim];
  const embedsTensor = tensor(
    embedsType,
    embedsType === 'float16' ? toF16Array(embeds) : embeds,
    embedDims,
  );

  // ---- latents -----------------------------------------------------------
  const sched = eulerSchedule(model.scheduler || {}, steps);
  const rng = makeRng(seed);
  const latentCount = channels * latentSize * latentSize; // always batch 1
  const latents = new Float32Array(latentCount);
  for (let i = 0; i < latentCount; i++) latents[i] = rng.gauss() * sched.initNoiseSigma;

  // ---- denoise loop ------------------------------------------------------
  const unetInputNames = sessions.unet.inputNames || [];
  const hasNegativeEmbeds = Array.from(unetInputNames).includes('negative_encoder_hidden_states');
  const splitCfg = useCfg && model.cfgMode === 'split'; // one batch-1 pass per branch
  const perSample = channels * latentSize * latentSize;
  const uncondEmbeds = embeds.subarray(0, seqLen * hiddenDim);
  const condEmbeds = useCfg ? embeds.subarray(seqLen * hiddenDim, 2 * seqLen * hiddenDim) : uncondEmbeds;

  const embedsTensorFor = (data, batch) =>
    tensor(embedsType, embedsType === 'float16' ? toF16Array(data) : data, [batch, seqLen, hiddenDim]);

  const runUnet = async (stepIndex, sampleData, batch, embedsTensor) => {
    const feeds = {
      sample: tensor(
        sampleType,
        sampleType === 'float16' ? toF16Array(sampleData) : sampleData,
        [batch, channels, latentSize, latentSize],
      ),
      timestep: tensor(
        timestepType,
        timestepType === 'int64'
          ? BigInt64Array.from([BigInt(sched.timesteps[stepIndex])])
          : timestepType === 'float16'
            ? Uint16Array.from([f32ToF16(sched.timesteps[stepIndex])])
            : Float32Array.from([sched.timesteps[stepIndex]]),
        io.timestepDims || [1],
      ),
      encoder_hidden_states: embedsTensor,
    };
    if (hasNegativeEmbeds) {
      feeds.negative_encoder_hidden_states = embedsTensorFor(uncondEmbeds, 1);
    }
    const out = await sessions.unet.run(feeds);
    const pred = out.out_sample;
    return pred.type === 'float16' ? fromF16Array(pred.data) : pred.data;
  };

  for (let i = 0; i < steps; i++) {
    const sigma = sched.sigmas[i];
    const sigmaNext = sched.sigmas[i + 1];
    const scale = 1 / Math.sqrt(sigma * sigma + 1);
    const scaled = new Float32Array(perSample);
    for (let k = 0; k < perSample; k++) scaled[k] = latents[k] * scale;

    let eps;
    if (splitCfg) {
      const epsCond = await runUnet(i, scaled, 1, embedsTensorFor(condEmbeds, 1));
      const epsUncond = await runUnet(i, scaled, 1, embedsTensorFor(uncondEmbeds, 1));
      eps = new Float32Array(perSample);
      for (let k = 0; k < perSample; k++) eps[k] = epsUncond[k] + guidance * (epsCond[k] - epsUncond[k]);
    } else if (useCfg) {
      // duplicate the latent for the unconditional + conditional branches
      const scaled2 = new Float32Array(2 * perSample);
      scaled2.set(scaled, 0);
      scaled2.set(scaled, perSample);
      const out = await runUnet(i, scaled2, 2, embedsTensor);
      eps = new Float32Array(perSample);
      for (let k = 0; k < perSample; k++) eps[k] = out[perSample + k] + guidance * (out[perSample + k] - out[k]);
    } else {
      eps = await runUnet(i, scaled, 1, embedsTensor);
    }

    for (let k = 0; k < perSample; k++) latents[k] += eps[k] * (sigmaNext - sigma);
    onProgress({ stage: 'denoise', step: i + 1, steps });
  }

  onStageEnd('denoise');
  // ---- VAE decode --------------------------------------------------------
  onProgress({ stage: 'decode', step: 0, steps });
  const scaleFactor = model.vaeScaleFactor ?? 0.18215;
  const scaledLatents = new Float32Array(latents.length);
  for (let i = 0; i < latents.length; i++) scaledLatents[i] = latents[i] / scaleFactor;

  const dec = await sessions.vaeDecoder.run({
    latent_sample: tensor(
      io.latent || 'float32',
      (io.latent || 'float32') === 'float16' ? toF16Array(scaledLatents) : scaledLatents,
      [1, channels, latentSize, latentSize],
    ),
  });
  const img = dec.sample;
  const rgb = img.type === 'float16' ? fromF16Array(img.data) : img.data;
  const [, c, h, w] = img.dims;
  const pixels = new Uint8ClampedArray(w * h * 3);
  const plane = w * h;
  const unit = model.outputRange === 'unit'; // TAESD-style decoders output 0..1
  for (let i = 0; i < plane; i++) {
    for (let ch = 0; ch < 3; ch++) {
      const v = unit ? rgb[ch * plane + i] : rgb[ch * plane + i] / 2 + 0.5;
      pixels[i * 3 + ch] = v <= 0 ? 0 : v >= 1 ? 255 : Math.round(v * 255);
    }
  }
  onStageEnd('decode');
  return { pixels, width: w, height: h, channels: c };
}
