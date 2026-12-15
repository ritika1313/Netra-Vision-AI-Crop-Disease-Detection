# Problem Statement: Netra Vision
A pune-based AgriTech startup needs a crop diseases API. Farmers uploads photos of their crops, and the system uses AI vision to identify diseases, assess serverity, and recommend treatment. The goal is to help framers catch crop problems early.

# What we will Build:
- image upload endpoints with validation and resizing.
- AI-powered crop diseases detection using Gemini Vision (multimodel)
- Batch analysis for multiple images at once.
- Analysis history.

## Run locally on Windows

From the project root, create and install the project environment:

```powershell
py -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

Set `GEMINI_API_KEY` in a `.env` file in the project root, then start the API:

```powershell
Set-Location app
..\venv\Scripts\python.exe -m uvicorn main:app --reload
```

Use the project environment's Python for both installation and startup. Running
Uvicorn from a different Python environment (such as Conda base) can fail to
find dependencies such as Pillow, even though they are listed in
`requirements.txt`.

Gemini requests have a 20-second request timeout and a 75-second overall
analysis deadline. On transient failures, the API tries other configured models
before revisiting an earlier model, with exponential backoff and jitter.
Batch uploads are processed sequentially, support up to five images, and
return an individual status for each image so one failure does not hide other
results. The API reports provider failures instead of fabricating diagnoses.
WebP uploads are normalized to JPEG or PNG before analysis; supported JPEG and
PNG uploads retain their format.

Run the unit tests from the project root with:

```powershell
Set-Location app
..\venv\Scripts\python.exe -m unittest discover -s tests
```


