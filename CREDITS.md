# Credits and licenses

Every outside model, tool and dataset the Verax project uses, with its license. Checked 18 Dec 2026, updated 19 Dec 2026. Licenses can change, so check again before selling anything or making the app public.

Verax has two parts:

- **This repo** (public): the from-scratch research code (`tiny-mark.py`, `tiny-grow-runner.py`, and the talker and judge in `talker/`). Apache 2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE).
- **The Verax phone app** (private, not in this repo): runs the same ideas inside an Android app, with borrowed models as talkers and teachers. Those models are listed below so it is clear what is mine and what is borrowed.

**Rule of thumb:** the runner, the bank, the hands, growing, the heart and the OK pile are my own work. The models below are borrowed tools. None of their weights are copied into this repo.

Status key: ✅ open license, fine to use and ship with credit. ⚠️ usable, but has extra terms. Read before shipping or selling.

## This repo's code

| Thing | Used for | License | Status |
|---|---|---|---|
| Python | runs the scripts | PSF License | ✅ |
| NumPy | all the maths in the tiny runner (no ML libraries) | BSD 3-Clause | ✅ |

## The talker and judge (`talker/`, trained on Kaggle)

My own models, from random weights. These are the tools used to train them. No outside weights are copied in.

| Thing | Used for | License | Status |
|---|---|---|---|
| PyTorch | training the talker and judge | BSD 3-Clause | ✅ |
| SentencePiece (Google) | the talker's word list | Apache 2.0 | ✅ |
| Hugging Face transformers, accelerate | model shape, loading the optional teacher | Apache 2.0 | ✅ |
| bitsandbytes | loading the optional teacher in 4-bit | MIT | ✅ |
| gguf / llama.cpp converter | exporting to the phone | MIT | ✅ |
| Kaggle notebooks (free GPU) | where training runs | Kaggle terms of use (a service, not a license on the model) | ✅ |

## Models in the phone app

| Model | Used for | License | Status |
|---|---|---|---|
| Gemma 4 E2B / E4B (Google, LiteRT-LM builds) | everyday talker, photos, teacher | Apache 2.0 | ✅ |
| Gemma 4 12B (GGUF) | bigger talker | Apache 2.0 | ✅ |
| Qwen 3.5 9B (Alibaba) | write-ups, teacher-written chats | Apache 2.0 | ✅ |
| Qwen 2.5 Coder 7B and 1.5B | coding in team mode | Apache 2.0 | ✅ (the 3B is NOT: Qwen research license, not used) |
| Qwen 3 0.6B | small talker test; scribe coding test (off the phone) | Apache 2.0 | ✅ |
| Qwen 3 1.7B and Qwen 2.5 1.5B Instruct | stand-in coders for the scribe coding test, off the phone only (19 Dec) | Apache 2.0 | ✅ |
| SmolLM2 135M / 360M (Hugging Face) | small talker test | Apache 2.0 | ✅ |
| Ministral 3 8B Instruct 2512 (Mistral) | bigger talker | Apache 2.0 | ✅ |
| Gemma 3 270M | small talker test | Gemma Terms of Use | ⚠️ not Apache; has a use policy. Drop it before any public or paid release |
| ConstructionAI v4 (Strata Software Group, on Llama 3.1 8B) | construction talk, optional download | Llama 3.1 Community License + maker's terms: proprietary, no commercial redistribution | ⚠️ personal use only. Never bundle, share or train Verax on its output for sale |
| Supertonic 3 TTS (Supertone, via sherpa-onnx) | natural voice | BigScience OpenRAIL-M (weights), MIT (code) | ⚠️ keep the license with it; no impersonating people; say speech is machine-made |
| CAM++ speaker model (Alibaba 3D-Speaker, via sherpa-onnx), added 19 Dec | voice ID in calls | Apache 2.0 (trained on VoxCeleb) | ✅ |
| Moonshine tiny English (Moonshine AI / Useful Sensors, via sherpa-onnx), added 19 Dec | quick ears for short turns | MIT (the English models are MIT; only some older non-English models have a non-commercial license, not used) | ✅ |
| Zipformer keyword spotter, GigaSpeech 3.3M (k2-fsa / icefall, via sherpa-onnx), added 19 Dec | "Hey Verax" wake word | Apache 2.0 | ✅ |
| MediaPipe gesture recognizer (Google), added 19 Dec | open-palm stop on calls | Apache 2.0 | ✅ |
| Claude (Anthropic API), optional, added 18 Dec | online second opinion on cards and benchmark grading, only when I switch it on | Anthropic's commercial terms (a paid online service, not open weights) | ⚠️ online and paid; Verax works without it |
| Hunyuan3D-2mini turbo (Tencent, ONNX by creador) | picture to 3D shape | Tencent Hunyuan 3D 2.0 Community License | ⚠️ does not cover the EU, UK or South Korea; has its own use rules |
| MV-Adapter on Stable Diffusion 2.1 (ONNX by creador) | painting 3D models | MV-Adapter: Apache 2.0. SD 2.1 base: CreativeML Open RAIL++-M | ⚠️ keep the RAIL license and its use rules |

## Engines in the phone app

| Thing | Used for | License | Status |
|---|---|---|---|
| llama.cpp | runs GGUF models | MIT | ✅ |
| LiteRT-LM (Google) | runs Gemma 4 E2B/E4B | Apache 2.0 | ✅ |
| sherpa-onnx (k2-fsa) | voice | Apache 2.0 | ✅ |
| ONNX Runtime (Microsoft) | 3D models, quick ears | MIT | ✅ |
| MediaPipe Tasks Vision (Google) | runs the gesture recognizer | Apache 2.0 | ✅ |

## Libraries in the phone app

| Thing | Used for | License | Status |
|---|---|---|---|
| PdfBox-Android (Tom Roush, port of Apache PDFBox) | reading PDFs in Load a document, PDF drawings | Apache 2.0 | ✅ |
| Apache Commons Compress | unpacking voice model downloads | Apache 2.0 | ✅ |
| AndroidX / Jetpack Compose, CameraX, WorkManager, DocumentFile | the app itself, camera, night training, USB backup | Apache 2.0 | ✅ |
| Kotlin, kotlinx coroutines and serialization | the app's language and libraries | Apache 2.0 | ✅ |

## Data

| Data | Used for | License | Status |
|---|---|---|---|
| My own chats, notes and job estimates | lessons, bank cards | mine (kept private, not in this repo) | ✅ |
| Hand-written and generated question templates in this repo | training the runner | mine, Apache 2.0 | ✅ |
| Wikidata | fact sets (elements, minerals, countries, planets, mountains, rivers) | CC0 (public domain) | ✅ |
| NIST CODATA physical constants | science zone | US government work, public domain in the US | ✅ |
| PubChem compounds (NCBI) | science zone | mostly public domain; some depositor data has its own terms | ✅ cite PubChem |
| Teacher-written chats and lessons (Gemma 4, Qwen 3.5) | wordings and lessons, behind my OK | output of Apache 2.0 models | ✅ (keep the on/off switch so a "pure" run is possible) |
| TinyStories (Eldan and Li, Hugging Face `roneneldan/TinyStories`), in use since 18 Dec | English for the from-scratch talker and judge | CDLA-Sharing 1.0 | ⚠️ share-alike for the data itself, not for a model trained on it. The data is downloaded during training, not kept in this repo |

## Rules I follow

1. Only Apache 2.0 or MIT models for anything Verax is built on or trained from. Skip "research only" and "non-commercial".
2. Only train on data I own or that is openly licensed.
3. Keep LICENSE, NOTICE and this file with anything I share, and call it Verax, not by a borrowed model's name.
4. Before going public or selling, re-check this list and drop every ⚠️ row that doesn't fit.
