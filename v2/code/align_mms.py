"""Forced alignment of the 29-item passage with torchaudio MMS_FA.
Output: alignments/<file>.csv with columns i,romaji,start,end,score
Usage: python align_mms.py [audio_dir] [out_dir]
"""
import os, sys, json, glob
import numpy as np, pandas as pd, torch, torchaudio, librosa
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = "."
AUD = sys.argv[1] if len(sys.argv) > 1 else f"{ROOT}/音声praat/16000convert"
OUT = sys.argv[2] if len(sys.argv) > 2 else f"{HERE}/alignments"
os.makedirs(OUT, exist_ok=True)
items = json.load(open(f"{HERE}/items.json"))["items"]
words = [it["romaji"] for it in items]

bundle = torchaudio.pipelines.MMS_FA
model = bundle.get_model(with_star=False).eval()
tokenizer = bundle.get_tokenizer()
aligner = bundle.get_aligner()
SR = bundle.sample_rate

summary = []
for f in sorted(glob.glob(f"{AUD}/*.WAV") + glob.glob(f"{AUD}/*.wav")):
    name = os.path.basename(f)
    y, _ = librosa.load(f, sr=SR, mono=True)
    wav = torch.from_numpy(y).unsqueeze(0)
    with torch.inference_mode():
        emission, _ = model(wav)
    tokens = tokenizer(words)
    spans = aligner(emission[0], tokens)
    ratio = wav.size(1) / emission.size(1) / SR
    rows = []
    for it, sp in zip(items, spans):
        s, e = sp[0].start * ratio, sp[-1].end * ratio
        sc = float(np.mean([t.score for t in sp]))
        rows.append(dict(i=it["i"], romaji=it["romaji"], start=round(s, 3), end=round(e, 3), score=round(sc, 3)))
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/{os.path.splitext(name)[0]}.csv", index=False)
    dur = df.end - df.start
    summary.append(dict(file=name, total_s=round(wav.size(1) / SR, 1), mean_score=round(df.score.mean(), 3),
                        min_score=round(df.score.min(), 3), min_dur=round(dur.min(), 3), max_dur=round(dur.max(), 3)))
    print(summary[-1])
pd.DataFrame(summary).to_csv(f"{OUT}/_summary.csv", index=False)
print("DONE", len(summary))
