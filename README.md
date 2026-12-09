# Deep Generator

توليد صور من وصف مكتوب، بالكامل على جهازك. مفيش سيرفر، مفيش حساب، مفيش مفتاح API، مفيش فلوس.
الموديل بينزل من Hugging Face أول مرة بس، وبعد كده كل حاجة بتشتغل من الكمبيوتر.

- تكتب وصف بالعربي أو الإنجليزي.
- الصفحة بتولّد الصورة على كارت الشاشة بتاعك (WebGPU) عن طريق ONNX Runtime Web.
- تقدر تنزّل الصورة PNG.

![نموذج من التوليد](samples/tiny-sd-cpu-8steps.png)

> الصورة فوق مش من المتصفح: دي صورة حقيقية مولّدة بنفس كود المشروع (`assets/js/sd-pipeline.js`)
> على معالج CPU في سيرفر اختبار، بموديل Tiny-SD بخطوات قليلة، عشان نتأكد إن المسار كله شغال.

## إيه اللي محتاجه

| المطلوب | التفاصيل |
| --- | --- |
| ويندوز 10 أو 11 | أي لابتوب حديث |
| Chrome أو Edge حديث | نسخة 113 أو أحدث (WebGPU). الأفضل آخر نسخة. |
| مساحة فاضية | حوالي 3 جيجا للموديل الأساسي |
| إنترنت | أول تشغيل بس (تنزيل الموديل) |
| Python أو Node | أي واحد فيهم، لتشغيل سيرفر محلي بسيط |

الصفحة **لازم** تتفتح من سيرفر محلي. لو دبل كليك على `index.html` المتصفح هيمنع تحميل ملفات
الموديل وهتلاقي الصفحة مش شغالة.

## التشغيل

من داخل فولدر المشروع:

**لو عندك Python:**

```bat
python -m http.server 8000
```

**لو عندك Node:**

```bat
npx --yes http-server -p 8000 -c-1
```

بعد كده افتح المتصفح على:

```
http://localhost:8000
```

أو ببساطة دبل كليك على `start.bat` وهو بيجرب الاتنين لوحده.

### أول صورة

1. اكتب وصف، مثلاً: `قطة تجلس على كرسي خشبي بجانب النافذة، ضوء ناعم`
2. سيب الخطوات على 1 مع موديل SD-Turbo.
3. اضغط "توليد الصورة".
4. أول مرة هينزل الموديل (~2.5 جيجا) وتشوف شريط تقدّم. بعد كده الصفحة بتخزّن الملفات
   في الكاش، فالمرة الجاية بتبدأ على طول.

## الموديلات والترخيص

| الموديل | المصدر | الترخيص | الحجم |
| --- | --- | --- | --- |
| SD-Turbo (الافتراضي) | [schmuell/sd-turbo-ort-web](https://huggingface.co/schmuell/sd-turbo-ort-web) — تحويل ONNX للأصل [stabilityai/sd-turbo](https://huggingface.co/stabilityai/sd-turbo) | Stability AI Non-Commercial Research Community Licence | ~2.5 جيجا |
| Tiny-SD (أخف) | [RanaLLC/tiny-sd-onnx-fp16](https://huggingface.co/RanaLLC/tiny-sd-onnx-fp16) — الأصل [segmind/tiny-sd](https://huggingface.co/segmind/tiny-sd) | CreativeML OpenRAIL-M | ~1 جيجا |

- ملفات SD-Turbo موجودة جوه الريبو نفسه في فولدر `models/` (مقسّمة أجزاء كل جزء أقل من 100 ميجا عشان حد GitHub). الصفحة بتنزّل الأجزاء وتلصقها أوتوماتيك في المتصفح، ومفيش تحميل من Hugging Face غير لو مسار الريبو فشل. الأوزان نفسها متغيّرتش.
- الموديل ده جاهز (متدرّب من Stability AI)، المشروع مبيعملش تدريب.

### بصمات الملفات (sha256)

الملف الكامل بعد اللصق، وبعده كل جزء. نفس القيم في `models/manifest.json`.


**text_encoder.onnx** (681,393,168 بايت) كامل: `5d1f5bd3286abf26313a9e87db6fd32e47d8b1b2a84ffdf470884c3fe89497c4`

| الجزء | الحجم | sha256 |
| --- | --- | --- |
| `text_encoder.onnx.part000` | 88,000,000 | `c8889d9c355f72d5d33df3fb3802cd66ccf92bbe2e9d2f425105d02040ab711f` |
| `text_encoder.onnx.part001` | 88,000,000 | `6877986adf98ea0eb3a87970d8aac6df1ffcdd015c8ddada9919550b09265974` |
| `text_encoder.onnx.part002` | 88,000,000 | `947f7f3308bd4a25a3a3c1143a96cb574ab24e565f32a4c8516044d25d54c40f` |
| `text_encoder.onnx.part003` | 88,000,000 | `e184c9eb7d9de2eeabd8c0191a645d558d786c7d3e2b729d02ceab47fa9ba89a` |
| `text_encoder.onnx.part004` | 88,000,000 | `deb42b644411cc2594d1f4aa59d79d9de7ccc15ebe4e1a7c3e97f7e57d248a21` |
| `text_encoder.onnx.part005` | 88,000,000 | `2cfcc50ca81761f09e90088db02299dcd3414059aaf0ba6b16c790a3978c5891` |
| `text_encoder.onnx.part006` | 88,000,000 | `40e7edc5808ad7c86fb8537c9325acbaa77477d5e1d06df9864f7e3f6bad73d5` |
| `text_encoder.onnx.part007` | 65,393,168 | `8feb59fc01c65a73905e0c28f432324a6b2017b54729d88efc6a0b0e80170d9d` |

**unet.onnx** (1,733,430,199 بايت) كامل: `7468133d9f7babec9cf6636e160188fe25aad206792c0abdaa722edc676963c4`

| الجزء | الحجم | sha256 |
| --- | --- | --- |
| `unet.onnx.part000` | 88,000,000 | `7ed98e019ff618f1e80c1aa7ec58e34ab4648c9c4a65b9d3ef303e48a7547284` |
| `unet.onnx.part001` | 88,000,000 | `372e0e65b1a9fea2041c9129177aa4bb05023b928145107da6c59f6d91e386dc` |
| `unet.onnx.part002` | 88,000,000 | `b142887669858aab9e303d05e145e438741846b1e4531538060e794111863601` |
| `unet.onnx.part003` | 88,000,000 | `fcf8ca47c35729451874337609dd734e348a7107b9c10427fc9efb4f2ca41d80` |
| `unet.onnx.part004` | 88,000,000 | `f4b1d70e53512a4a0e090d4d0ae9513d7cc5ea3c8f8f901fe6c102744aa7e1ed` |
| `unet.onnx.part005` | 88,000,000 | `633695dfefdbee441bfba610c1796495b73c3422a6902e4549eb2d74206414c1` |
| `unet.onnx.part006` | 88,000,000 | `56784e957e0ed089217c89989e272a58de8656e2497bfef7d041083c38f22853` |
| `unet.onnx.part007` | 88,000,000 | `413cbd46bbf989eacf57f2a7e5502fdb9fc7c040fcd81ac96e6659d4c46b1e94` |
| `unet.onnx.part008` | 88,000,000 | `ad75adb295dcaab2ae1a624f756026a157bfe5f723ec00b67580f89aa514426c` |
| `unet.onnx.part009` | 88,000,000 | `2484b2128661457c10b520c9931b053e55c6539653b46b189280fcaf20adb290` |
| `unet.onnx.part010` | 88,000,000 | `a6f7d4cb54a52ec0ded510959c4524f31090978cc8935f7a4d3689cec03ee393` |
| `unet.onnx.part011` | 88,000,000 | `b489f0191b7b854d6b597b45dcedaecdbf2b45ffcefe5ba441434c143e0a79f6` |
| `unet.onnx.part012` | 88,000,000 | `65b53b5804ab85982aad163f32f74fc296e040d39cdc0bd5557598a2a56d553a` |
| `unet.onnx.part013` | 88,000,000 | `4d40552c3141682e30dc1ea43dcdfc9f0eafa381cb032c11da9b871be812eb92` |
| `unet.onnx.part014` | 88,000,000 | `04b7b358c92fbad6b3e2233f6a76f1e90b7cbca853d90ad756b10cf8642a8ccc` |
| `unet.onnx.part015` | 88,000,000 | `78b0e95c530fd1d8ec0ea3c6b74fb9fec417be21f79702aa7c798395555bc776` |
| `unet.onnx.part016` | 88,000,000 | `f9b35151d5195d1deb76538b1afe79245b22aa15959f6d848985d91e1fa7fe21` |
| `unet.onnx.part017` | 88,000,000 | `689269b20a3d44ced64d415e0d1f2fe5b4d3b6c7e37274aa4b9c9a26372f5fc4` |
| `unet.onnx.part018` | 88,000,000 | `b9c0924155578e5d8acb95b610f4a067e3e3c9f8bb0bd3ac204b379ca62c5f5f` |
| `unet.onnx.part019` | 61,430,199 | `fc0628415042ce2c331848616fae6eebf196b9642a625a8d6eea149c7e940eb3` |

**vae_decoder.onnx** (99,094,314 بايت) كامل: `b37a85f91a982811957abd6cfb617499742309f7b8e253240da3132e533a7605`

| الجزء | الحجم | sha256 |
| --- | --- | --- |
| `vae_decoder.onnx.part000` | 88,000,000 | `af88f607e600dd5a0fe589c41ba9b9712c6568430fde74297b62f6475efe5fdf` |
| `vae_decoder.onnx.part001` | 11,094,314 | `7e10cb3886cc952501245a9c8c8c0fc493ba7ae20a2c9949caaf01eac08b59fd` |
- `vocab.json`: `e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349`
- `merges.txt`: `9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a`


### Tiny-SD Lite (للموبايل واللابتوب الضعيف) — `models/manifest-lite.json`

q4 Tiny-SD + TAESD، حوالي 600 ميجا، ترخيص CreativeML OpenRAIL-M. الصفحة بتختاره أوتوماتيك لو الجهاز موبايل أو كارت الشاشة ضعيف.

**text_encoder** (124,458,576 بايت) كامل: `29684c90c22ced25340dec92842b24d929f0b9b9d4f7d74906d5a4ee45fcdc91`

| الجزء | الحجم | sha256 |
| --- | --- | --- |
| `lite_text_encoder.onnx.part000` | 88,000,000 | `dbe0842ecfee5850bdae9679e9a17e2a56e0f7c937f3be047f4f5b1a99ee7352` |
| `lite_text_encoder.onnx.part001` | 36,458,576 | `edb5cf440c5552ce07cf886e7306bd2d725b91183c5f974cf7cf3001564dfa61` |

**unet** (465,898,384 بايت) كامل: `e18af251c9bb02ce1542e0b9741d1082aacab5b9746f9643610d0c5fb8384c03`

| الجزء | الحجم | sha256 |
| --- | --- | --- |
| `lite_unet.onnx.part000` | 88,000,000 | `752e09a4250acd3be0fa6e7bdbc1b58edbbf1f9c4b1ae04f444863bf80cac5dd` |
| `lite_unet.onnx.part001` | 88,000,000 | `f4d5c79af08bedc64cb589991a32cabc52338aa91628d8b84fe1e2cde5bb7b2e` |
| `lite_unet.onnx.part002` | 88,000,000 | `c7c76d4927b345c95d96e1aa4c5d211a126b8a16d30973f3f798a88285183d9a` |
| `lite_unet.onnx.part003` | 88,000,000 | `4500e2e2f1fdc462d78e4a8bb35beb25c92b1a687ac74f90f3ae6a6ee331fd36` |
| `lite_unet.onnx.part004` | 88,000,000 | `6119341078fc578ef2ab1ba4502557aec80ae80a80076ccaa8907cfca7fff1e0` |
| `lite_unet.onnx.part005` | 25,898,384 | `4b4a8e3a488e865faf2508e902c223b5e37b643f462c45a0a62ecd5e1e13f402` |

**vae_decoder** (4,912,790 بايت) كامل: `6cd8bd0c8bdc748ff40b407033a1d1c5a3c6381a135505f0bb919e2c3d8e47bb`

| الجزء | الحجم | sha256 |
| --- | --- | --- |
| `lite_vae_decoder.onnx.part000` | 4,912,790 | `6cd8bd0c8bdc748ff40b407033a1d1c5a3c6381a135505f0bb919e2c3d8e47bb` |

### ترخيص

SD-Turbo ترخيصه غير تجاري (Stability AI Non-Commercial Research Community Licence): للاستخدام الشخصي بس.
- **SD-Turbo ترخيصه غير تجاري.** استخدام شخصي وتجارب وأبحاث: تمام. استخدام تجاري: لأ،
  إلا لو اشتريت ترخيص من Stability AI.
- كود المشروع نفسه تحت ترخيص MIT (شوف `LICENSE`).
- الترجمة من العربي للإنجليزي بتستخدم [Xenova/opus-mt-ar-en](https://huggingface.co/Xenova/opus-mt-ar-en) (~111 ميجا، بتنزل أول مرة بس).

## حدود حقيقية

- **الموديل بيفهم إنجليزي بس.** لو كتبت عربي، الصفحة بتترجم الوصف محلياً الأول، وبتوريك
  الترجمة اللي اتبعتت. لو الترجمة فشلت، الوصف بيتبعت زي ما هو والنتيجة هتكون ضعيفة.
- **السرعة على كارت شاشة مدمج:** خطوة واحدة لموديل SD-Turbo معناها مرور واحد على شبكة كبيرة.
  توقّع من 20 ثانية لدقيقتين للصورة الواحدة على لابتوب عادي، وأول تحميل بياخد وقت حسب النت.
  الأرقام دي تقديرية ومحصلتش على كارت مدمج؛ اتقاست بس على CPU بطيء جداً.
- **الذاكرة:** الموديل بياخد حوالي 2.5 جيجا في الذاكرة وقت التحميل. الأفضل تقفل التابات
  التانية وقت أول تشغيل. لو المتصفح قال "out of memory"، جرّب موديل Tiny-SD.
- **الجودة:** SD-Turbo بخطوة واحدة كويس للصور السريعة، مش للتفاصيل الدقيقة والنصوص
  (الموديلات دي مش بتكتب كلام صح داخل الصورة).
- **العربي في الصورة:** مفيش. الموديل مش بيعرف يكتب عربي.

## لو حصلت مشكلة

| المشكلة | الحل |
| --- | --- |
| الصفحة فاضية أو الأزرار مش شغالة | مش مفتوحة من سيرفر محلي. شوف قسم التشغيل. |
| "WebGPU مش متاح" | افتح `chrome://gpu` وشوف WebGPU. حدّث المتصفح، أو جرّب Edge. |
| خطأ في التحميل | اتأكد إن النت شغال وإن `huggingface.co` مش محجوب. |
| بطيء جداً | جرّب موديل Tiny-SD، أو اقفل التابات التانية، أو وصّل اللابتوب بالكهرباء. |
| خطأ ذاكرة | نفس اللي فوق، أو جرّب Tiny-SD. |

## بنية المشروع

```
index.html                  الصفحة
assets/js/app.js            ربط الصفحة بالـ pipeline
assets/js/sd-pipeline.js    التوكنايزر + الـ scheduler + حلقة التوليد + فك الصورة
assets/js/models.js         إعدادات الموديلات وعناوين ملفاتها
assets/js/translate.js      ترجمة الوصف من العربي (اختياري)
tools/verify-pipeline.mjs   تشغيل نفس الـ pipeline على CPU في Node (للاختبار)
samples/                    صور مولّدة فعلاً بالكود ده
start.bat                   تشغيل سيرفر محلي بضغطة
```

## تطوير

```bat
npm install
npm run verify
```

`npm run verify` بيشغّل التوليد على CPU في Node ويكتب `sample.png`. ده أسهل طريقة تتأكد إن
الكود سليم من غير ما تفتح المتصفح.
