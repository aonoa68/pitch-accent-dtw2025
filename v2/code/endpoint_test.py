"""End-point test (resubmission plan §0, 3-stage test) for the 2026 recordings.

Joins
  (1) the Google Form responses (CSV/TSV exported from the linked response sheet, or
      downloaded from the form; header = 'タイムスタンプ' + question titles),
  (2) `speaker_scores.csv` of the new recordings written by znorm_new.py (reference-wise Z-norm
      scores, the measure reported in the paper; long format, one row per file x method),
  (3) `kashiwabara_scores.csv` written by znorm_new.py (the 68 Kashiwabara speakers, same methods),
      plus, when present, `speaker_scores_rec.csv` / `kashiwabara_scores_rec.csv` written by
      baselines_recorded_new.py (recorded-reference F0 DTW and wav2vec baselines),
  (4) optionally `_intake_summary.csv` written by intake_new_recordings.py,
      and manual decisions from the ledger (--force_exclude / --force_include),
screens the responses against the recruitment criteria (automatic flags; the final decision
is made by hand in the ledger), and reports

  stage 1  end-point reproduction: Tokyo group -> Tokyo pole, Kansai group -> Kansai pole
           (median z_dT-dK per group with bootstrap CI, Mann-Whitney U Tokyo vs Kansai,
           proportion placed at own variety with bootstrap CI; same for the symbolic-reference
           baselines mean level and EMD, Z-normalized with the same pool),
  stage 2  Kashiwabara between the poles (restated from the paper run),
  stage 3  ordering Tokyo < Kashiwabara < Kansai on dT-dK (pairwise MW, Jonckheere-Terpstra
           permutation test, Cliff's delta).

Usage
  ~/venvs/accent2026/bin/python endpoint_test.py --form_csv <responses.csv> \
      [--new_dir results_endpoint] \
      [--intake <新規収録2026/_intake_summary.csv>] [--out_dir results_endpoint] \
      [--include_flagged] [--n_boot 10000] [--seed 0]

Outputs (in --out_dir)
  endpoint_screening.csv   one row per form response: parsed fields + screening flags + decision
  endpoint_speakers.csv    speakers used in the test (form fields joined to f0dtw_sym scores)
  endpoint_summary.csv     group table (n, medians, CI, proportions) for DTW / meanF0 / EMD
  endpoint_report.md       human-readable report (numbers to paste into the \todo{} slots)
"""
import os, re, sys, argparse, unicodedata
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--form_csv", required=True)
ap.add_argument("--new_dir", default=f"{HERE}/results_endpoint", help="dir with speaker_scores.csv + kashiwabara_scores.csv from znorm_new.py")
ap.add_argument("--intake", default=None, help="_intake_summary.csv from intake_new_recordings.py (optional)")
ap.add_argument("--out_dir", default=None, help="default: --new_dir")
ap.add_argument("--include_flagged", action="store_true", help="keep speakers with hard-exclusion flags")
ap.add_argument("--force_exclude", default="", help="comma-separated participant IDs to exclude by manual decision (ledger)")
ap.add_argument("--force_include", default="", help="comma-separated participant IDs to include despite automatic flags")
ap.add_argument("--n_boot", type=int, default=10000)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
OUT = args.out_dir or args.new_dir
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(args.seed)

# ---------------- 1. form responses ----------------
# key -> leading part of the question title (titles in the export are the full question text)
FORM_KEYS = {
    "consent_final": "上記をすべて理解したうえで",
    "participant_id": "参加者番号",
    "age": "年齢",
    "sex": "性別",
    "group": "応募した区分",
    "route": "ご参加の経路",
    "hometown": "0〜15 歳を主に過ごした市区町村",
    "hometown_years": "そこで過ごした期間",
    "out_residency": "0〜15 歳の間に、上記以外の土地で",
    "out_residency_where": "（「ある」場合）",
    "adult_residency": "16 歳以降に",
    "current_residence": "現在お住まいの都道府県",
    "father_origin": "お父さんが",
    "mother_origin": "お母さんが",
    "spouse_origin": "配偶者・パートナー",
    "cohabit_grandparents": "15 歳までの間に、祖父母",
    "media_tv": "ふだん主に見るテレビ",
    "media_time": "1 日にテレビ",
    "dial_polite": "丁寧に聞こえる",
    "dial_friendly": "親しみやすく聞こえる",
    "dial_self": "ご自身のアクセントは",
    "dial_self_confidence": "ふだん、ご自身の話し方を",
    "rec_device": "録音に使った機器",
    "rec_app": "録音に使ったアプリ",
    "rec_env": "録音した場所の様子",
    "rec_notes": "録音時に気になったこと",
    "rec_upload": "録音ファイル 2 つ",
}

def nfkc(s):
    return unicodedata.normalize("NFKC", str(s)).strip() if pd.notna(s) else ""

def sq(s):  # for comparing choice values: NFKC + all whitespace removed ('15 年すべて' == '15年すべて')
    return re.sub(r"\s+", "", nfkc(s))

def read_form(path):
    sep = "\t" if path.lower().endswith(".tsv") else ","
    f = pd.read_csv(path, sep=sep, dtype=str, encoding="utf-8-sig")
    cols = {}
    for key, head in FORM_KEYS.items():
        h = nfkc(head).replace(" ", "")
        hit = [c for c in f.columns if nfkc(c).replace(" ", "").startswith(h)]
        if len(hit) != 1:
            print(f"[warn] form column for '{key}' matched {len(hit)}: {hit}", file=sys.stderr)
            if not hit: continue
        cols[key] = hit[0]
    ts = [c for c in f.columns if "タイムスタンプ" in c or c.lower().startswith("timestamp")]
    out = pd.DataFrame({k: f[c].map(nfkc) for k, c in cols.items()})
    out["timestamp"] = f[ts[0]] if ts else np.arange(len(f))
    out["participant_id"] = out.participant_id.str.upper().str.replace(r"[\s\-_]", "", regex=True)
    out["age_num"] = pd.to_numeric(out.age.str.extract(r"(\d+)")[0], errors="coerce")
    # keep the last response per participant (re-submissions overwrite)
    dup = out.participant_id.duplicated(keep="last")
    if dup.any(): print("[info] duplicate responses dropped (kept last):", out.participant_id[dup].tolist())
    return out[~dup].reset_index(drop=True)

# ---------------- 2. screening ----------------
PREF_TOKYO = ["東京都", "神奈川県", "埼玉県", "千葉県"]
PREF_KANSAI = ["京都府", "大阪府", "滋賀県", "奈良県", "兵庫県"]
PREF_KAGO = ["鹿児島県"]
PREFS = PREF_TOKYO + PREF_KANSAI + PREF_KAGO + [
    "北海道", "青森県", "岩手県", "宮城県", "秋田県", "山形県", "福島県", "茨城県", "栃木県", "群馬県", "新潟県",
    "富山県", "石川県", "福井県", "山梨県", "長野県", "岐阜県", "静岡県", "愛知県", "三重県", "和歌山県", "鳥取県",
    "島根県", "岡山県", "広島県", "山口県", "徳島県", "香川県", "愛媛県", "高知県", "福岡県", "佐賀県", "長崎県",
    "熊本県", "大分県", "宮崎県", "沖縄県"]
# a few city names that respondents may write without the prefecture
CITY2PREF = {"東京": "東京都", "横浜": "神奈川県", "川崎": "神奈川県", "相模原": "神奈川県", "さいたま": "埼玉県", "千葉": "千葉県",
             "京都": "京都府", "大阪": "大阪府", "堺": "大阪府", "神戸": "兵庫県", "奈良": "奈良県", "大津": "滋賀県",
             "鹿児島": "鹿児島県", "名古屋": "愛知県", "岐阜": "岐阜県"}
BOUNDARY = ["米原", "関ケ原", "関ヶ原", "垂井", "不破郡", "長浜", "彦根", "大垣", "揖斐", "養老", "伊吹"]
GROUP_PREFS = {"東京圏": PREF_TOKYO, "京阪圏": PREF_KANSAI, "鹿児島": PREF_KAGO}
GROUP_EN = {"東京圏": "tokyo", "京阪圏": "kansai", "鹿児島": "kagoshima"}
ID_PREFIX = {"東京圏": "TK", "京阪圏": "KS", "鹿児島": "KG"}
MANUAL_NOTE = {"京阪圏": "京都府南部・滋賀県南部・奈良県北部・兵庫県南東部か手動確認"}

def pref_of(text):
    t = nfkc(text)
    for p in PREFS:
        if p in t or p[:-1] in t: return p
    for c, p in CITY2PREF.items():
        if c in t: return p
    return ""

def screen(r):
    hard, soft = [], []
    g = r.group
    if sq(r.consent_final) and "参加しない" in sq(r.consent_final): hard.append("NO_CONSENT")
    if not (20 <= (r.age_num if pd.notna(r.age_num) else -1) <= 70): hard.append("AGE")
    if g not in GROUP_PREFS: hard.append("GROUP_UNKNOWN")
    if g in ID_PREFIX and not r.participant_id.startswith(ID_PREFIX[g]): soft.append("ID_GROUP_MISMATCH")
    if sq(r.hometown_years) and sq(r.hometown_years) != "15年すべて": hard.append("HOMETOWN_LT15Y")
    if sq(r.out_residency) == "ある": hard.append("OUT_RESIDENCY_0_15")
    for fld in ["hometown", "father_origin", "mother_origin"]:
        txt = getattr(r, fld)
        if any(b in txt for b in BOUNDARY): hard.append(f"BOUNDARY_{fld.upper()}")
        p = pref_of(txt)
        if not p: soft.append(f"PREF_UNKNOWN_{fld.upper()}")
        elif g in GROUP_PREFS and p not in GROUP_PREFS[g]: hard.append(f"OUTSIDE_REGION_{fld.upper()}")
    if g in MANUAL_NOTE: soft.append("CHECK_SUBREGION")
    if sq(r.adult_residency) not in ("なし", "ない", "無し", "特になし", ""): soft.append("ADULT_RESIDENCY")
    return ";".join(hard), ";".join(soft)

form = read_form(args.form_csv)
form[["flag_hard", "flag_soft"]] = form.apply(lambda r: pd.Series(screen(r)), axis=1)
form["group_en"] = form.group.map(GROUP_EN)
form["decision_auto"] = np.where(form.flag_hard == "", "include", "exclude")
form.to_csv(f"{OUT}/endpoint_screening.csv", index=False)
print(f"form responses: {len(form)}  auto-include {int((form.decision_auto=='include').sum())}  auto-exclude {int((form.decision_auto=='exclude').sum())}")

# ---------------- 3. scores (Z-norm, from znorm_new.py) ----------------
MAIN = "f0dtw_sym"
def read_scores(path):
    p = pd.read_csv(path)
    p["participant_id"] = p.file.str.replace(r"\.[^.]+$", "", regex=True).str.upper()
    return p

new = read_scores(f"{args.new_dir}/speaker_scores.csv")
kashi = read_scores(f"{args.new_dir}/kashiwabara_scores.csv")
# recorded-reference baselines (baselines_recorded_new.py) are optional
if os.path.exists(f"{args.new_dir}/speaker_scores_rec.csv") and os.path.exists(f"{args.new_dir}/kashiwabara_scores_rec.csv"):
    new = pd.concat([new, read_scores(f"{args.new_dir}/speaker_scores_rec.csv")], ignore_index=True)
    kashi = pd.concat([kashi, read_scores(f"{args.new_dir}/kashiwabara_scores_rec.csv")], ignore_index=True)
    print("[info] recorded-reference baselines included")
kashi = kashi[kashi.role == "kashiwabara"].copy(); kashi["group_en"] = "kashiwabara"; kashi["group"] = "柏原"
METHOD_ORDER = ["f0dtw_sym", "meanlevel_sym", "emd_sym", "f0dtw_rec", "meanlevel_rec", "emd_rec", "w2v_L24_mean", "w2v_L24_dtw", "w2v_L9_dtw", "w2v_L9_mean"]
METHODS = [m for m in METHOD_ORDER if m in set(new.method)]
j = form.merge(new[new.method == MAIN].drop(columns="method"), on="participant_id", how="outer", indicator=True)
no_audio = j[j._merge == "left_only"].participant_id.tolist()
no_form = j[j._merge == "right_only"].participant_id.tolist()
if no_audio: print("[info] form response without scores (audio not yet processed?):", no_audio)
if no_form: print("[warn] scores without form response (dropped):", no_form)
j = j[j._merge == "both"].drop(columns="_merge").copy()
if args.intake:
    it = pd.read_csv(args.intake, dtype={"id": str})
    it["participant_id"] = it.id.str.upper()
    j = j.merge(it[["participant_id", "readings", "used_mean_score", "flag"]].rename(columns={"flag": "flag_intake"}), on="participant_id", how="left")
fx = {x.strip().upper() for x in args.force_exclude.split(",") if x.strip()}
fi = {x.strip().upper() for x in args.force_include.split(",") if x.strip()}
j["decision"] = np.where(j.participant_id.isin(fx), "exclude(manual)",
                np.where(j.participant_id.isin(fi), "include(manual)",
                np.where((j.flag_hard == "") | args.include_flagged, "include", "exclude")))
used = j[j.decision.str.startswith("include")]
excl = j[j.decision.str.startswith("exclude")]
print(f"joined {len(j)}; used {len(used)}; excluded by screening {len(excl)}")
for _, r in excl.iterrows(): print(f"   excluded {r.participant_id} ({r.group}): {r.decision} {r.flag_hard}")
used.to_csv(f"{OUT}/endpoint_speakers.csv", index=False)
# long table of all speakers x methods used in the statistics
meta = used[["participant_id", "group", "group_en"]]
all_spk = pd.concat([new[new.participant_id.isin(used.participant_id)].merge(meta, on="participant_id").assign(source="new2026"),
                     kashi.assign(source="kashiwabara2018")], ignore_index=True)

# ---------------- 4. statistics ----------------
def boot_ci(x, stat=np.median, n=args.n_boot):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 2: return (np.nan, np.nan)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    b = stat(x[idx], axis=1)
    return tuple(np.percentile(b, [2.5, 97.5]))

def prop_ci(k, n, nb=args.n_boot):
    if n == 0: return (np.nan, np.nan)
    b = rng.binomial(n, k / n, size=nb) / n
    return tuple(np.percentile(b, [2.5, 97.5]))

def cliffs_delta(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float((np.sign(a[:, None] - b[None, :])).mean())

def mw(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) == 0 or len(b) == 0: return np.nan, np.nan, np.nan
    u, p = mannwhitneyu(a, b, alternative="two-sided")
    return float(u), float(p), cliffs_delta(a, b)

def jonckheere(groups, n_perm=args.n_boot):
    """Jonckheere-Terpstra statistic for an a-priori increasing order; permutation p (one-sided)."""
    groups = [np.asarray(g, float) for g in groups]
    groups = [g[np.isfinite(g)] for g in groups]
    if any(len(g) == 0 for g in groups): return np.nan, np.nan
    def JT(gs):
        s = 0.0
        for i in range(len(gs)):
            for k in range(i + 1, len(gs)):
                d = gs[k][None, :] - gs[i][:, None]
                s += (d > 0).sum() + 0.5 * (d == 0).sum()
        return s
    obs = JT(groups)
    pooled = np.concatenate(groups); sizes = [len(g) for g in groups]
    cnt = 0
    for _ in range(n_perm):
        rng.shuffle(pooled); parts = np.split(pooled, np.cumsum(sizes)[:-1])
        if JT(parts) >= obs: cnt += 1
    return float(obs), (cnt + 1) / (n_perm + 1)

AX, NR = "z_dT_minus_dK", "z_nearest"
ORDER = ["tokyo", "kashiwabara", "kansai"]
OWN = {"tokyo": "tokyo", "kansai": "kansai", "kagoshima": "kagoshima", "kashiwabara": "tarui"}
rows, rep, tests = [], [], []
rep.append(f"# End-point test report\n\nform: `{args.form_csv}`  scores: `{args.new_dir}` (znorm_new.py)  "
           f"n_boot={args.n_boot}  seed={args.seed}  include_flagged={args.include_flagged}\n")
rep.append(f"Form responses {len(form)}; joined with audio {len(j)}; excluded by screening {len(excl)}; used {len(used)}.")
if len(excl):
    rep.append("Exclusions: " + "; ".join(f"{r.participant_id} [{r.decision}] {r.flag_hard}" for _, r in excl.iterrows()))
if no_audio: rep.append(f"Responses still without audio: {', '.join(no_audio)}")
rep.append("")
for meth in METHODS:
    ax, nr = AX, NR
    M = all_spk[all_spk.method == meth]
    rep.append(f"## {meth}  (axis = {ax}, reference-wise Z-norm)\n")
    rep.append("| group | n | median z_dT−dK | 95% CI | IQR | nearest own (%) | 95% CI | nearest counts |")
    rep.append("|---|---|---|---|---|---|---|---|")
    for g in ["tokyo", "kashiwabara", "kansai", "kagoshima"]:
        s = M[M.group_en == g]
        if len(s) == 0: continue
        x = s[ax].astype(float); lo, hi = boot_ci(x)
        own = int((s[nr] == OWN[g]).sum()); n = len(s); plo, phi = prop_ci(own, n)
        counts = s[nr].value_counts().to_dict()
        rows.append(dict(method=meth, group=g, n=n, median=x.median(), ci_lo=lo, ci_hi=hi, q25=x.quantile(.25), q75=x.quantile(.75),
                         own_variety=OWN[g], n_own=own, prop_own=own / n, prop_lo=plo, prop_hi=phi, **{f"near_{k}": v for k, v in counts.items()}))
        rep.append(f"| {g} | {n} | {x.median():+.4f} | [{lo:+.4f}, {hi:+.4f}] | [{x.quantile(.25):+.4f}, {x.quantile(.75):+.4f}] | "
                   f"{own}/{n} = {100*own/n:.0f}% | [{100*plo:.0f}, {100*phi:.0f}] | {counts} |")
    T = M[M.group_en == "tokyo"][ax]; K = M[M.group_en == "kansai"][ax]; C = M[M.group_en == "kashiwabara"][ax]
    rep.append("")
    u, p, d = mw(T, K); s1 = bool(np.isfinite(p) and p < 0.05 and T.median() < K.median())
    tests.append(dict(method=meth, test="MW_tokyo_vs_kansai", stat=u, p=p, delta=d, passed=s1))
    rep.append(f"- Stage 1  Tokyo vs Kansai: Mann–Whitney U = {u:.1f}, p = {p:.4g}, Cliff's δ = {d:+.3f}  "
               f"({'PASS' if s1 else 'FAIL'}: need Tokyo median < Kansai median, p < .05)")
    u, p, d = mw(T, C); tests.append(dict(method=meth, test="MW_tokyo_vs_kashiwabara", stat=u, p=p, delta=d, passed=np.nan))
    rep.append(f"- Stage 3  Tokyo vs Kashiwabara: U = {u:.1f}, p = {p:.4g}, δ = {d:+.3f}")
    u, p, d = mw(C, K); tests.append(dict(method=meth, test="MW_kashiwabara_vs_kansai", stat=u, p=p, delta=d, passed=np.nan))
    rep.append(f"- Stage 3  Kashiwabara vs Kansai: U = {u:.1f}, p = {p:.4g}, δ = {d:+.3f}")
    jt, pj = jonckheere([T, C, K])
    order_ok = (T.median() < C.median() < K.median()) if all(len(z) for z in (T, C, K)) else False
    tests.append(dict(method=meth, test="JT_tokyo<kashiwabara<kansai", stat=jt, p=pj, delta=np.nan, passed=bool(order_ok and np.isfinite(pj) and pj < 0.05)))
    rep.append(f"- Stage 3  Jonckheere–Terpstra (Tokyo < Kashiwabara < Kansai): JT = {jt:.1f}, permutation p = {pj:.4g}; "
               f"medians ordered: {'yes' if order_ok else 'no'}")
    rep.append("")
summ = pd.DataFrame(rows); summ.to_csv(f"{OUT}/endpoint_summary.csv", index=False)
pd.DataFrame(tests).to_csv(f"{OUT}/endpoint_tests.csv", index=False)
open(f"{OUT}/endpoint_report.md", "w").write("\n".join(rep) + "\n")
print("\n".join(rep))
print("written:", f"{OUT}/endpoint_screening.csv", f"{OUT}/endpoint_speakers.csv", f"{OUT}/endpoint_summary.csv", f"{OUT}/endpoint_tests.csv", f"{OUT}/endpoint_report.md")
