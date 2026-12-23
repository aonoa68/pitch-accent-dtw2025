"""Intake of the 2026 online recordings (Tokyo-type / Kansai-type / Kagoshima end-point groups).

Raw files from participants (smartphone m4a/mp3/wav, named "<ID>-文章.*"; "<ID>-単語.*" word-list
files are skipped) are converted to 16 kHz mono WAV and force-aligned to the 29-item passage
with torchaudio MMS_FA, exactly as `align_mms.py` does for the Kashiwabara data. Participants
read the passage twice; the script aligns both readings (58 tokens), writes the SECOND reading
as `<out_root>/alignments/<ID>.csv` (the file `place_items.py` consumes) and the first as
`<out_root>/alignments_r1/<ID>.csv`. If a single-reading alignment scores better the file is
treated as read once and flagged in the summary.

Usage (geoenv has torch/torchaudio/librosa):
  KMP_DUPLICATE_LIB_OK=TRUE ~/.pyenv/versions/miniforge3/envs/geoenv/bin/python intake_new_recordings.py \
      --raw_dir "<folder with participant files>" --out_root "<ROOT>/新規収録2026"
Then:
  python place_items.py --center mean --distinct_only \
      --audio_dir "<out_root>/16000convert" --align_dir "<out_root>/alignments" --out_dir results_endpoint
Output summary: <out_root>/_intake_summary.csv (one row per file; check `flag`).
"""
import os, sys, re, glob, json, argparse, subprocess, shutil
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")   # conda libomp vs pip-torch libomp
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = "."
ap = argparse.ArgumentParser()
ap.add_argument("--raw_dir", required=True)
ap.add_argument("--out_root", default=f"{ROOT}/新規収録2026")
ap.add_argument("--readings", type=int, default=0, help="2 (default: auto), or force 1/2")
ap.add_argument("--skip_pattern", default="単語|word", help="regex; raw files matching it are skipped")
ap.add_argument("--overwrite", action="store_true")
args = ap.parse_args()

SR = 16000
AUDIO_EXT = (".wav", ".WAV", ".m4a", ".mp3", ".aac", ".mp4", ".ogg", ".flac", ".caf", ".3gp", ".amr", ".wma", ".opus")
wav_dir, al_dir, al1_dir = (f"{args.out_root}/{d}" for d in ("16000convert", "alignments", "alignments_r1"))
for d in (wav_dir, al_dir, al1_dir): os.makedirs(d, exist_ok=True)

def participant_id(path):
    base = os.path.splitext(os.path.basename(path))[0]
    return re.split(r"[-_ 　]", base)[0].strip().upper()

def to_wav16k(src, dst):
    ff = shutil.which("ffmpeg")
    if ff:
        r = subprocess.run([ff, "-y", "-loglevel", "error", "-i", src, "-ac", "1", "-ar", str(SR), "-c:a", "pcm_s16le", dst])
        if r.returncode == 0 and os.path.exists(dst): return "ffmpeg"
    import librosa, soundfile as sf
    y, _ = librosa.load(src, sr=SR, mono=True); sf.write(dst, y, SR, subtype="PCM_16"); return "librosa"

# ---------------- aligner ----------------
import torch, torchaudio, librosa
items = json.load(open(f"{HERE}/items.json"))["items"]
words = [it["romaji"] for it in items]
bundle = torchaudio.pipelines.MMS_FA
model = bundle.get_model(with_star=False).eval(); tokenizer = bundle.get_tokenizer(); aligner = bundle.get_aligner()
assert bundle.sample_rate == SR

def align(emission, n_frames, n_readings):
    toks = tokenizer(words * n_readings)
    spans = aligner(emission[0], toks)
    ratio = n_frames / emission.size(1) / SR
    out = []
    for r in range(n_readings):
        rows = []
        for it, sp in zip(items, spans[r * len(items):(r + 1) * len(items)]):
            rows.append(dict(i=it["i"], romaji=it["romaji"], start=round(sp[0].start * ratio, 3), end=round(sp[-1].end * ratio, 3),
                             score=round(float(np.mean([t.score for t in sp])), 3)))
        out.append(pd.DataFrame(rows))
    return out

summary = []
raw = sorted(f for f in glob.glob(f"{args.raw_dir}/*") if f.endswith(AUDIO_EXT))
for src in raw:
    name = os.path.basename(src)
    if re.search(args.skip_pattern, name): print("skip (word list):", name); continue
    pid = participant_id(src); dst = f"{wav_dir}/{pid}.wav"
    if os.path.exists(dst) and not args.overwrite: print("exists, skip:", pid); continue
    how = to_wav16k(src, dst)
    y, _ = librosa.load(dst, sr=SR, mono=True)
    peak = float(np.abs(y).max()); clip = float((np.abs(y) > 0.99).mean())
    with torch.inference_mode():
        emission, _ = model(torch.from_numpy(y).unsqueeze(0))
    cands = {}
    for n in ([args.readings] if args.readings in (1, 2) else [2, 1]):
        try: cands[n] = align(emission, len(y), n)
        except Exception as e: print(f"  align with {n} reading(s) failed: {e}")
    if not cands: summary.append(dict(id=pid, file=name, flag="ALIGN_FAILED")); continue
    score = {n: float(np.mean([df.score.mean() for df in dfs])) for n, dfs in cands.items()}
    # Two readings of a single-reading file score very low (~0.2); two readings of a two-reading
    # file score about as well as one reading (the one-reading fit silently stretches an item over
    # the pause), so prefer 2 unless its score is clearly worse or the readings are not separated.
    n_best = max(score, key=score.get)
    if 2 in cands and 1 in cands:
        gap = cands[2][1].start.iloc[0] - cands[2][0].end.iloc[-1]
        n_best = 2 if (score[2] >= score[1] - 0.10 and score[2] > 0.35 and gap > 0.3) else 1
    dfs = cands[n_best]
    dfs[-1].to_csv(f"{al_dir}/{pid}.csv", index=False)
    if n_best == 2: dfs[0].to_csv(f"{al1_dir}/{pid}.csv", index=False)
    used = dfs[-1]; dur = used.end - used.start
    flags = []
    if n_best == 1: flags.append("SINGLE_READING")
    if used.score.min() < 0.2: flags.append("LOW_SCORE")
    if clip > 0.001: flags.append("CLIPPING")
    if peak < 0.05: flags.append("QUIET")
    if dur.max() > 1.5 or dur.min() < 0.1: flags.append("ODD_ITEM_DUR")
    row = dict(id=pid, file=name, converted_by=how, total_s=round(len(y) / SR, 1), readings=n_best,
               score_r2=round(score.get(2, np.nan), 3), score_r1=round(score.get(1, np.nan), 3),
               gap_between_readings_s=(round(float(cands[2][1].start.iloc[0] - cands[2][0].end.iloc[-1]), 2) if 2 in cands else np.nan),
               used_mean_score=round(float(used.score.mean()), 3), used_min_score=round(float(used.score.min()), 3),
               used_start_s=float(used.start.iloc[0]), used_end_s=float(used.end.iloc[-1]), min_item_dur=round(float(dur.min()), 3), max_item_dur=round(float(dur.max()), 3),
               peak=round(peak, 3), clip_frac=round(clip, 5), flag=";".join(flags))
    summary.append(row); print(row)
pd.DataFrame(summary).to_csv(f"{args.out_root}/_intake_summary.csv", index=False)
print("DONE", len(summary), "->", f"{args.out_root}/_intake_summary.csv")
