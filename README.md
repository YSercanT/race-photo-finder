# Race Photo Finder

A small tool that finds you in race photos by bib number, by face, or both.

[Türkçe](README.tr.md)

It's still a work in progress. Everything from the Drive link to the search results works, but I haven't done a proper evaluation yet, so you won't find accuracy numbers here. That's what I'm working on next.

## Why I built it

I run trail races and half marathons. After every race the organisers dump a few thousand photos into a Google Drive folder, and finding yourself means scrolling through all of them. Each race also organises its folders in its own way. The ones I tested with looked like this:

- a single folder with about 1,400 photos
- one race split across three links (expo, half marathon, mixed), around 1,200 photos
- photographer / day / checkpoint folders nested inside each other, about 19,500 photos in 79 folders

So the tool had to handle several links, folders of any depth, and let you pick only the folders you care about, like your distance or the finish line.

The bib number alone isn't enough. It ends up under a hydration vest or a rain jacket, it folds, or it's just too far away to read. The face alone isn't enough either, with sunglasses, caps and everyone looking at the ground while running. I use both, and a photo shows up if either one matches.

## How it works

```mermaid
flowchart LR
    A["Public Drive links"] --> B["List folder tree<br/>(Drive API)"]
    B --> C["Pick folders"]
    C --> D["Download 2048px version<br/>into memory"]
    D --> E["EasyOCR<br/>bib numbers"]
    D --> F["InsightFace<br/>faces + embeddings"]
    E --> G[("SQLite")]
    F --> G
    H["Bib number"] --> I["Search"]
    J["Selfie"] --> I
    G --> I --> K["Results"]
```

There are two parts. Scanning is the slow one and runs once per photo: the photo is pulled into memory, bib numbers and faces are extracted and saved to SQLite, then the photo is dropped. Nothing is written to disk.

Searching is quick and you can do it as often as you like. Looking up a bib is a SQL query. For faces, the app turns your selfie into an embedding and compares it with every stored face in one numpy matrix multiplication.

## Features

There are two modes. Race mode uses bib numbers and faces. Normal mode only uses faces, which is handy for weddings, trips or any event album, and since it skips OCR it scans about 2-3x faster.

You can search for several people at once, say a group of friends or a running club. Each person gets their own tab, and there's a "Together" tab for the photos where everyone shows up. Results can be downloaded as a ZIP of the original photos.

Other things it does:

- takes more than one Drive link for the same event
- groups folders by photographer and lets you select them by keyword. Turkish characters, spaces and dashes don't matter, so `odul` finds `ÖDÜL TÖRENİ` and `21k` finds `21 K`
- shows why each photo matched (bib, face with its score, or both)
- finds you in the background of someone else's photo
- never scans the same photo twice. You can change the folder selection or stop a scan halfway and it picks up where it left off. If a photo was scanned in normal mode, switching to race mode only runs OCR on it
- applies the threshold settings instantly, without a rescan
- can strengthen the search with the photos it is already sure about (query expansion): when both the bib and the face match, or the face score is very high, that face goes into the reference next to the selfie. Race photos look more like other race photos than a selfie does, so photos with a different angle or light get picked up too. It's off by default until I've measured it
- shows progress, remaining time and errors while scanning
- light and dark theme, following your system setting

## Design decisions

No training. My first idea was to collect two datasets and train a face model and a digit model. That turned out to be the wrong approach. Face recognition here is an open-set problem: the model has never seen me, and nobody has labelled thousands of runners. ArcFace embeddings plus a similarity threshold handle that directly. A digit classifier (MNIST style) doesn't help either, because the bib has to be found in a crowded photo before it can be read at all. In the end the only things to tune are a few thresholds.

InsightFace and EasyOCR. InsightFace (ArcFace, `buffalo_l`) copes with side views and motion blur better than dlib's `face_recognition`. EasyOCR is told to read digits only, so it stops confusing O with 0, I with 1 and S with 5.

SQLite, not PostgreSQL. One user, running locally, around 15k faces per race. The similarity search is done in numpy anyway. All the database code lives in `database.py`, so if this ever became a multi-user service, switching to PostgreSQL with pgvector would mean changing one file.

A Drive API key. It can read any public folder and only the person running the app needs to set it up. OAuth is only needed for private files, and Google wants a security review for public apps using it. Scraping with `gdown` gets stuck at around 50 files per folder.

The 2048px version instead of the original. The models never look at more than 2048px. Drive already has a smaller version of each photo, and I measured it at about 6x less data (0.82 MB vs 5.15 MB). If it's not available, the original is downloaded.

Keep the raw results. OCR readings are stored without a confidence cutoff and faces down to 20px. The thresholds are only applied at search time, so tweaking them never needs a rescan.

OR, not AND. Missing one of your own photos is worse than seeing an extra stranger, so recall wins over precision here. Photos that match on both bib and face are listed first.

When I do the evaluation, the dev/test split will be by race. Photos from the same race share light, outfits and burst shots, and a random split would leak.

## Problems I ran into

Slow downloads. When I timed each step, downloading one photo at a time (about 1.2 s each) turned out to be the slowest part. A thread pool now downloads the next photos while the current one is being processed, which brought it down to about 0.15 s. There's a cap on how many photos wait in memory so a fast connection can't fill up the RAM.

`database is locked`, only in Streamlit. At one point a scan was crawling at 6.7 s per photo and not saving anything. Python's `sqlite3` quietly opens a transaction before a write and holds the lock until commit. Streamlit opens a new connection on every rerun while the old ones stay open, so a forgotten transaction from an earlier rerun was blocking every write until the 5 second timeout. The errors were only shown at the end of the scan, so nobody noticed for a while. My test scripts never hit it because they used a single connection. The fix was autocommit mode with explicit transactions around the writes, plus WAL. There's a test that reproduces the lock now, and errors show up while the scan is running.

Fixing one thing broke another. I raised the face detector's input size from 640 to 1024 to catch small faces in the background, and then it couldn't find faces in close-up selfies anymore, because they were too big for that scale. It now looks at two scales (128 for close-ups, 1024 for distant faces), and a test runs the real model on a close-up so this doesn't come back.

SQLite's parameter limit. `WHERE id IN (...)` stops working somewhere past 32k values, and one race alone had about 20k photos. The selected IDs now go into a temporary table that gets joined instead. I tested it with 40k IDs.

A few smaller ones: a Streamlit expander kept closing on every click because its title contained a counter, and Streamlit identifies widgets by their label. The same thing came back later with a text box whose placeholder changed with the mode, so switching modes wiped what you'd typed. A fixed `key` solved both. The remaining time showed 4 hours at the start because model loading was counted in; now the models load before the timer starts and the estimate uses the last 30 photos. And two Unicode surprises: `str.lower()` gets Turkish İ and ı wrong, and Drive returns some file names in NFD form.

## Privacy

Selfies are never saved. They're processed in memory and dropped after the search.

Face embeddings count as biometric data under KVKK and GDPR, so the index stays on my machine and is in `.gitignore`. This repo doesn't contain any runner's photo or embedding.

The app only reads public Drive folders, and the API key is restricted to the Drive API.

## Setup

You need Python 3.12 and a Google Cloud API key with the Drive API enabled. An NVIDIA GPU helps with OCR but isn't required.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-local.txt     # includes PyTorch, a few GB

mkdir -p .streamlit
echo 'GOOGLE_API_KEY = "your-key"' > .streamlit/secrets.toml   # ignored by git

streamlit run app.py
```

To get a key, create a project in the [Google Cloud Console](https://console.cloud.google.com), enable the Google Drive API, then go to Credentials and create an API key. It's a good idea to restrict the key to the Drive API.

The OCR and face models (about 400 MB) are downloaded the first time you run a scan.

To run the tests:

```bash
pytest    # tests that need the real face model are skipped if it isn't downloaded yet
```

### Command line

Long scans don't need the browser open. The CLI uses the same index as the app, so whatever you scan in the terminal shows up as scanned in the app.

```bash
python -m photo_finder scan <drive link> [<link> ...] --mode race --folders 21k,finish
python -m photo_finder search --bib 1234 --selfie me.jpg --download results/
python -m photo_finder stats --selfie me.jpg --source efes
python -m photo_finder sources
```

Every Drive link is saved the moment it's listed, in the app or with `scan`, along with which photos came from it. `sources` lists the saved links and how much of each has been scanned, and the app shows them under the link box so they can be added again with one click. `--source` limits `search` and `stats` to one race. That matters for bib numbers, since the same number belongs to a different runner in every race.

`search` and `stats` work on the index directly and don't need the Drive links again. `stats` shows how many faces and bib readings there are, the bib numbers that show up in the most photos (usually a banner, not a runner), and, given a selfie, how the similarity scores are spread out, which helps when picking a threshold. A scan can be stopped with Ctrl+C and picks up where it left off. To keep it running in the background: `nohup python -m photo_finder scan <link> > scan.log 2>&1 &`.

## Project structure

```
app.py                  Streamlit UI
pages/1_Etiketle.py     labelling page for the evaluation
photo_finder/
├── config.py           paths, thresholds, model settings
├── download.py         Drive folder listing and in-memory download
├── images.py           image loading (EXIF rotation, resizing)
├── bibs.py             bib reading with EasyOCR
├── faces.py            face detection, embeddings, similarity
├── database.py         SQLite index
├── indexer.py          scan pipeline with prefetching
├── search.py           bib / face search and ranking
├── folders.py          folder grouping and keyword matching
├── cli.py              scan / search / stats from the terminal
├── stats.py            index and score statistics
├── labels.py           label files and the pool of photos to label
├── ui.py               Streamlit helpers shared by both pages
└── evaluate.py         precision/recall and threshold selection (not written yet)
tests/
```

## Making it faster

On my laptop (RTX 5060, 32 cores) a scan takes about 1.5 s per photo in race mode and 0.6 s in normal mode. That's roughly two hours for 5,000 race photos, which is a lot, so I spent some time measuring before changing anything.

Two things helped. Listing the Drive folders in parallel took 79 folders from about 65 seconds down to 12, and skipping OCR when it isn't needed is what makes normal mode fast.

Most of what I tried didn't. Running OCR on the GPU and face detection on the CPU at the same time looked good in isolation but made no difference in the real pipeline. Processing two or three photos in parallel, each with its own OCR model, didn't help at all (1.63 s per photo before, 1.70-1.77 after). The GPU sat at 10-20% while all 32 CPU cores were busy, so the bottleneck is CPU work around the models, not the GPU. Playing with ONNX Runtime and PyTorch thread counts stayed within noise. Shrinking the image OCR uses to find text (`canvas_size`) made OCR 2-4x faster but missed 20-35% of the bib numbers, and I'd rather wait longer than lose photos.


## Built with

Python, Streamlit, InsightFace, ONNX Runtime, EasyOCR, PyTorch, OpenCV, NumPy, SQLite, Google Drive API, pytest

## License

[MIT](LICENSE)
