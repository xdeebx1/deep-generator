/**
 * translate.js
 * ---------------------------------------------------------------------------
 * Optional Arabic -> English prompt translation.
 *
 * The image model only understands English, so an Arabic prompt is translated
 * locally with a small Marian model (opus-mt-ar-en, ~111 MB quantised) through
 * transformers.js. Nothing leaves the machine and no account is needed.
 *
 * If this fails for any reason the app keeps going with the raw prompt.
 * ---------------------------------------------------------------------------
 */

const TRANSFORMERS = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.web.min.js';

let translatorPromise = null;

export function looksArabic(text) {
  return /[\u0600-\u06FF]/.test(text);
}

export async function translateToEnglish(text) {
  if (!translatorPromise) {
    translatorPromise = (async () => {
      const { pipeline, env } = await import(TRANSFORMERS);
      env.allowLocalModels = false;
      return pipeline('translation', 'Xenova/opus-mt-ar-en', { dtype: 'q8' });
    })();
  }
  const translator = await translatorPromise;
  const out = await translator(text, { max_new_tokens: 128 });
  const english = Array.isArray(out) ? out[0]?.translation_text : out?.translation_text;
  return (english || '').trim();
}
