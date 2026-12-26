# Data

Only this file is committed.

- `open-mantra/`: test set, CC BY-NC 4.0. **Never train on it.**
- `Manga109s_released_2026_05_21/`: Manga109-s, main training source, Japanese only, access by request at
  https://huggingface.co/datasets/hal-utokyo/Manga109-s. **Never share it, or any pairs made from it.**
- `scenes.jsonl`: Japanese pages, one per line: `{"split": "train", "book": "...", "page": "012R", "ja": ["line 1", "line 2"]}`.
  Made by `teacher/make_scenes.py`
- `train.jsonl`, `dev.jsonl`: pairs: `{"book", "page", "teacher", "ja": [...], "en": [...]}`, same number of lines.
  Made by `teacher/make_pairs.py`. Pages that fail its checks go to `rejected.jsonl`

Rules
- No scanlations or official translations. One exception: Say Hello to Black Jack, once its terms are checked.
- No page from the five OpenMantra series.
- Use Manga109-s, not the full Manga109, which is for academic use only.
- A model trained on Manga109-s must say so when published.
- Write down where each batch came from.
