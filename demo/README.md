---
title: parsi-speech
emoji: 🗣️
colorFrom: green
colorTo: red
sdk: gradio
sdk_version: 6.34.0
app_file: app.py
license: apache-2.0
short_description: Persian text-to-speech and speech recognition on CPU
---

# parsi-speech demo

Persian text-to-speech (with and without the text front-end, side by side) and
speech recognition, on a plain CPU.

Run it locally:

```bash
pip install "parsi-speech[audio]" gradio
python demo/app.py
```

To publish it, create a Gradio Space on Hugging Face and upload the files of
this folder. `requirements.txt` installs parsi-speech from PyPI, so the package
has to be released first.
