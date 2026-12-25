# دف

بياخد أغنية، يشيل المزيكا، يسيب الصوت، ويحط دف مكان كل ضربة درمز.

الدف بيمشي ورا الدرمز الأصلي ضربة بضربة: يقف مكان ما بيقف، ويغيّر لما الإيقاع يتغيّر.

## بيشتغل إزاي

1. **فصل الصوت:** [Demucs](https://github.com/adefossez/demucs) بيطلّع الصوت والدرمز والباص.
2. **التمبو:** [beat_this](https://github.com/CPJKU/beat_this) بيحدد المازورات.
3. **قراية الضربات:** كل كيك بيبقى «دم»، وكل سنير «تك»، والهاتس ضربات خفيفة. لو الكيك 808 ومستخبي في الباص بيتقري من هناك.
4. **الدف:** عينات دف حقيقية بتتعزف في نفس وقت كل ضربة وبنفس قوتها.

## التشغيل

محتاج Python 3.12 و ffmpeg. متجرب على ماك Apple Silicon.

```bash
python3.12 -m venv program/.venv
```

```bash
program/.venv/bin/pip install -r program/requirements.txt
```

```bash
program/.venv/bin/python program/server.py --open
```

الموقع بيفتح على `http://localhost:8737`، وشغال على جهازك بس.

من غير الموقع، الناتج بينزل في فولدر `done`:

```bash
program/.venv/bin/python program/daf.py song.mp3
```

## الملفات

| الملف | بيعمل إيه |
|---|---|
| `program/daf.py` | المحرك |
| `program/server.py` | الموقع المحلي: رفع، دور، تحميل |
| `program/site/index.html` | الصفحة |
| `program/publish.py` | نسخة للعرض من الأغاني الجاهزة، تترفع على استضافة ملفات عادية |
| `program/samples/` | عينات الدف |

## الحقوق

- مفيش أغاني في الريبو. استخدمه مع أغاني ليك حق تستخدمها.
- عينات الدف CC0 من Freesound، والمصادر في `program/samples/SOURCE.txt`.
- `program/site/lame.js` هو [@breezystack/lamejs](https://www.npmjs.com/package/@breezystack/lamejs) 1.2.7 برخصة LGPL-3.0.
