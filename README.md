# PaletteForge — Image Palette & CSS Generator

A neat, demo-friendly Python web app you can post for **BuiltWithTRAE: Weekly Show & Tell**.

Upload an image → get:
- a clean color palette (3–12 colors)
- **CSS variables** you can paste into any project
- **JSON** export for tooling/design handoff

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy (Streamlit Community Cloud)

1. Push this repo to GitHub
2. Go to https://share.streamlit.io
3. Pick your repo + branch
4. Set:
   - **Main file path**: `app.py`
   - **Python deps**: `requirements.txt`

You’ll get a shareable live URL for your submission.

## Quick demo idea (for GIF/video)

1. Open the app
2. Upload a nice screenshot/photo
3. Change “Number of colors” from 6 → 4
4. Show the palette and download the CSS

## What to post (copy/paste template)

See: `post_template.md`

