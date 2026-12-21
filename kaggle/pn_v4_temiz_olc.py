# Phobetor v4 PN: uzun3 modeli (egitimsiz) temiz alt kumelerde. Esik dogrulamada (tum veri) secilir, testte yalniz olculur.
# Kusursuz goruntu: mozaik kusuru yok (kusur_orani 0), bant kaymasi yok, dar serit yok (ek_kusur), NaN/verisiz piksel yok.
# Net bulutsu: A etiketi SNR >= 20 ve cap <= 50" (125 px); kalan A etiketleri yok sayilir (bulunursa da yanlis sayilmaz).
import glob, json, os, shutil, subprocess, sys
import numpy as np, pandas as pd
subprocess.run(["git", "clone", "-q", "-b", "claude/project-thread-mfa8jz",
                "https://github.com/ufuksagcan927-star/Phobetor", "/kaggle/temp/Phobetor"], check=True)
K = "/kaggle/temp/Phobetor/model"; W = "/kaggle/working"; T = "/kaggle/temp"
V = [d for d in glob.glob("/kaggle/input/**/pn_pilot/hedefler.csv", recursive=True)][0].rsplit("/", 1)[0]
ES = [d for d in glob.glob("/kaggle/input/**/pn_uzun3/en_iyi.pt", recursive=True)][0].rsplit("/", 1)[0]
C = f"{T}/cache"; R = f"{W}/run"
r = subprocess.run([sys.executable, "-W", "ignore", "pn_hazirla.py", "--veri", V, "--config", "configs/pn_v4.json", "--cache", C,
                    "--workers", "4", "--ek-kusur", "--yok-say", K.replace("model", "data") + "/pn_v4_elle_yoksay.csv"],
                   cwd=K, capture_output=True, text=True)
print(r.stdout[-1200:], r.stderr[-800:], flush=True)
# --ek-kusur seritleri KUSUR bayragi yapar ve ustlerindeki etiketleri yok sayar: olcumu degistirmesin diye onbellek
# seritsiz yeniden kurulur; serit bilgisi yalniz alan secmek icin kullanilir
E = pd.concat([pd.read_csv(f, keep_default_na=False) for f in glob.glob(f"{C}/*/ek_kusur.csv")])
serit = set(E[E.serit.astype(int) > 0].alan)
shutil.rmtree(C)
r = subprocess.run([sys.executable, "-W", "ignore", "pn_hazirla.py", "--veri", V, "--config", "configs/pn_v4.json", "--cache", C,
                    "--workers", "4", "--yok-say", K.replace("model", "data") + "/pn_v4_elle_yoksay.csv"], cwd=K, capture_output=True, text=True)
print(r.stdout[-600:], r.stderr[-800:], flush=True)
shutil.copytree(ES, R, dirs_exist_ok=True)
for f in ("dogrulama.json", "test.json"):
    if os.path.exists(f"{R}/{f}"): os.remove(f"{R}/{f}")
r = subprocess.run([sys.executable, "-W", "ignore", "pn_yeniden_olc.py", "--cache", C, "--run", R, "--test"], cwd=K, capture_output=True, text=True)
print(r.stdout[-3000:], r.stderr[-1500:], flush=True)
os.chdir(K); sys.path.insert(0, K)
import torch
from common import summarize, match
from evaluate import load_model, thresholds
from train import CacheSplit, evaluate_split
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, cfg, s = load_model(f"{R}/en_iyi.pt", dev)
cc = json.load(open(f"{C}/config.json"))
for k in ("buyuk_nesne_esleme", "ignore_radius_px", "match_radius_px", "match_size_frac", "nms_px"):
    if k in cc: cfg[k] = cc[k]
thr = thresholds(R, cfg, s)
print("ESIK (dogrulamadan)", thr, flush=True)
al = pd.read_csv(f"{V}/hedefler.csv").set_index("alan")
sp = CacheSplit(C, "test")
res = evaluate_split(model, sp, cfg, dev)
names = [it["name"] for it in sp.items]
def kusursuz(ad, v):
    q = al.loc[ad]
    return (float(q.get("kusur_orani", 0) or 0) == 0 and float(q.get("bant_kaymasi_px", 0) or 0) == 0
            and ad not in serit and (np.asarray(v) == 1).all())
temiz = []
for i, ad in enumerate(names):
    _, v, _ = sp.get(i); temiz.append(kusursuz(ad, v))
temiz = np.array(temiz)
def net(det, m, lab):
    lab = dict(lab); cls = lab["cls"].copy()
    sz = np.where(np.isfinite(lab["size"]), lab["size"], 0)
    cls[(cls == 1) & ((lab["mag"] < 20) | (sz > 125))] = -1
    lab["cls"] = cls
    m2 = match(det, lab, cfg)
    if len(det):
        ix = np.clip(np.floor(det[:, 0] + 0.5).astype(int), 0, 511); iy = np.clip(np.floor(det[:, 1] + 0.5).astype(int), 0, 511)
        m2["ign"] |= m["ign"] & (m2["tgt"] < 0)
    return det, m2, lab
def ozet(rs, ad):
    sm = summarize(rs, cfg, thr=thr)
    c = sm["sinif"]["gezegenimsi_bulutsu"]
    print(f"TEMIZ {ad}: goruntu {len(rs)}, bulutsu {c['sayi']}, bulunan {c['dogru']}, yanlis alarm {c['yanlis']}, "
          f"kesinlik {c['kesinlik']:.3f}, duyarlilik {c['duyarlilik']:.3f}, F1 {c['f1']:.3f}", flush=True)
ozet(res, "tum test")
ozet([r for r, t in zip(res, temiz) if t], "kusursuz goruntu")
rn = [net(*r) for r in res]
ozet(rn, "net bulutsu (SNR>=20, cap<=50\")")
ozet([r for r, t in zip(rn, temiz) if t], "kusursuz goruntu + net bulutsu")
# kusursuz + net altinda kalan hatalar
for i, ((det, m, lab), t) in enumerate(zip(rn, temiz)):
    if not t: continue
    keep = det[:, 2] >= thr[0] if len(det) else np.zeros(0, bool)
    bul = set(m["tgt"][keep & (m["tgt"] >= 0)].tolist())
    et = pd.read_csv(f"{C}/test/etiket/{names[i]}.csv")
    for k in np.nonzero(lab["cls"] == 1)[0]:
        if k not in bul: print(f"HATA kacan {names[i]} {et.ad.iloc[k]} snr {lab['mag'][k]:.0f} cap {lab['size'][k]:.0f}px")
    for j in np.nonzero(keep & (m["tgt"] < 0) & ~m["ign"])[0]:
        print(f"HATA yanlis {names[i]} x {det[j,0]:.0f} y {det[j,1]:.0f} skor {det[j,2]:.2f}")
for p in glob.glob(f"{R}/*.pt"): os.remove(p)
