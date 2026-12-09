/**
 * models.js
 * ---------------------------------------------------------------------------
 * Registry of the ONNX exports Deep Generator can run.
 *
 * Every entry is a public Hugging Face repository with a single-file ONNX
 * graph per component (no external weights), served over the HF CDN with CORS
 * enabled, so the browser can fetch it directly. No account, no token, no key.
 *
 * `io` describes the dtypes the exported graphs declare on their inputs; the
 * pipeline builds tensors to match. Verified against the graph metadata of each
 * export (see tools/verify-pipeline.mjs).
 * ---------------------------------------------------------------------------
 */

const HF = 'https://huggingface.co';

/** Euler-discrete config shared by every SD 1.x / 2.x family export. */
const SD_EULER = {
  num_train_timesteps: 1000,
  beta_start: 0.00085,
  beta_end: 0.012,
  beta_schedule: 'scaled_linear',
  prediction_type: 'epsilon',
  timestep_spacing: 'trailing',
  final_sigmas_type: 'zero',
};

export const MODELS = {
  'sd-turbo': {
    id: 'sd-turbo',
    label: 'SD-Turbo',
    labelAr: 'إس دي تيربو',
    note: 'أفضل جودة، خطوة واحدة',
    noteEn: '1 step, best quality, 2.5 GB download',
    repo: 'schmuell/sd-turbo-ort-web',
    source: 'stabilityai/sd-turbo',
    downloadBytes: 2505367681,
    vaeScaleFactor: 0.18215,
    latentChannels: 4,
    io: { embeds: 'float32', sample: 'float32', timestep: 'int64', latent: 'float32' },
    scheduler: SD_EULER,
    defaults: { steps: 1, guidance: 0, size: 512 },
    files: {
      textEncoder: 'text_encoder/model.onnx',
      unet: 'unet/model.onnx',
      vaeDecoder: 'vae_decoder/model.onnx',
      vocab: 'tokenizer/vocab.json',
      merges: 'tokenizer/merges.txt',
    },
    licence: 'Stability AI Non-Commercial Research Community Licence',
    licenceUrl: 'https://huggingface.co/stabilityai/sd-turbo/blob/main/LICENSE.md',
  },

  'tiny-sd-lite': {
    id: 'tiny-sd-lite',
    label: 'Tiny-SD Lite',
    labelAr: 'تايني لايت',
    note: 'للموبايل واللابتوب الضعيف (~600 ميجا)',
    noteEn: 'q4 Tiny-SD + TAESD, ~600 MB, 8 steps',
    repo: 'vikasghodke/tiny-sd-webgpu-500mb',
    source: 'segmind/tiny-sd',
    manifest: 'manifest-lite.json',
    downloadBytes: 595000000,
    vaeScaleFactor: 0.18215,
    latentChannels: 4,
    outputRange: 'unit',
    cfgMode: 'split',
    io: { embeds: 'float32', sample: 'float32', timestep: 'int64', timestepDims: [1], latent: 'float32', inputIds: 'int32' },
    scheduler: SD_EULER,
    defaults: { steps: 8, guidance: 1, size: 512 },
    files: {
      textEncoder: 'text_encoder_q4.onnx',
      unet: 'unet_q4.onnx',
      vaeDecoder: 'taesd_decoder_fp16.onnx',
      vocab: `${HF}/RanaLLC/tiny-sd-onnx-fp16/resolve/main/tokenizer/vocab.json`,
      merges: `${HF}/RanaLLC/tiny-sd-onnx-fp16/resolve/main/tokenizer/merges.txt`,
    },
    licence: 'CreativeML OpenRAIL-M',
    licenceUrl: 'https://huggingface.co/spaces/CompVis/stable-diffusion-license',
  },

  'tiny-sd': {
    id: 'tiny-sd',
    label: 'Tiny-SD',
    labelAr: 'تايني إس دي',
    note: 'أخف في الرام، أبطأ وأقل جودة',
    noteEn: 'Lighter download, slower, lower quality',
    repo: 'RanaLLC/tiny-sd-onnx-fp16',
    source: 'segmind/tiny-sd',
    downloadBytes: 992835000,
    vaeScaleFactor: 0.18215,
    latentChannels: 4,
    io: { embeds: 'float16', sample: 'float16', timestep: 'float16', latent: 'float16' },
    scheduler: SD_EULER,
    defaults: { steps: 12, guidance: 7.5, size: 512 },
    files: {
      textEncoder: 'text_encoder/model.onnx',
      unet: 'unet/model.onnx',
      vaeDecoder: 'vae_decoder/model.onnx',
      vocab: 'tokenizer/vocab.json',
      merges: 'tokenizer/merges.txt',
    },
    licence: 'CreativeML OpenRAIL-M',
    licenceUrl: 'https://huggingface.co/spaces/CompVis/stable-diffusion-license',
  },
};

export const DEFAULT_MODEL = 'sd-turbo';

export function fileUrl(model, key) {
  if (/^https?:/.test(model.files[key])) return model.files[key];
  return `${HF}/${model.repo}/resolve/main/${model.files[key]}`;
}
