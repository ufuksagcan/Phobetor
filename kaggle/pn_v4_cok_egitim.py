# Phobetor v4 PN cok olcekli egitim (Kaggle GPU). Colab defteriyle ayni: pn_v4_cok.json, uzun3 agirliklarindan baslar,
# 8000 adim, her 500 adimda son.pt, her 1000 adimda dogrulama ve en_iyi.pt. Sure siniri 8 saat (Kaggle 12 saatte keser).
import base64, glob, io, json, os, subprocess, sys, time
ADIM = os.environ.get("ADIM", "8000")
subprocess.run(["git", "clone", "-q", "-b", "claude/project-thread-mfa8jz",
                "https://github.com/ufuksagcan927-star/Phobetor", "/kaggle/temp/Phobetor"], check=True)
K = "/kaggle/temp/Phobetor/model"; W = "/kaggle/working"; T = "/kaggle/temp"
subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv", shell=True)
V = [d for d in glob.glob("/kaggle/input/**/pn_pilot/hedefler.csv", recursive=True)][0].rsplit("/", 1)[0]
ES = [d for d in glob.glob("/kaggle/input/**/pn_uzun3/en_iyi.pt", recursive=True)][0]

def calis(arg, kuyruk=4000):
    t0 = time.time()
    r = subprocess.run([sys.executable, "-W", "ignore"] + arg, cwd=K, capture_output=True, text=True)
    print(r.stdout[-kuyruk:], r.stderr[-3000:], f"[{time.time() - t0:.0f} s]", flush=True)

C = f"{T}/cache"; R = f"{W}/pn_cok"; os.makedirs(R, exist_ok=True)
calis(["pn_hazirla.py", "--veri", V, "--config", "configs/pn_v4_cok.json", "--cache", C, "--workers", "4",
       "--yok-say", K.replace("model", "data") + "/pn_v4_elle_yoksay.csv"], kuyruk=1500)
print("===== egitim", flush=True)
calis(["train.py", "--cache", C, "--out", R, "--steps", ADIM, "--batch", "16", "--crop", "384", "--val-every", "1000",
       "--val-images", "0", "--workers", "4", "--save-every", "500", "--sure-saat", "8", "--lr", "3e-4", "--init", ES], kuyruk=6000)
print(open(f"{R}/log.csv").read()[-3000:] if os.path.exists(f"{R}/log.csv") else "log yok", flush=True)
print("===== test", flush=True)
calis(["evaluate.py", "--cache", C, "--run", R, "--figures", "0"], kuyruk=3000)
try:
    v = json.load(open(f"{R}/dogrulama.json")); t = json.load(open(f"{R}/test.json"))
    print("SONUC " + json.dumps({"val": v["ozet"]["sinif"], "test": t["ozet"]["sinif"], "esik": v["ozet"]["esik"], "adim": v["adim"]}), flush=True)
except Exception as e:
    print("SONUC hata", e)
for s in ("val", "test"):
    calis(["pn_hata_galerisi.py", "--cache", C, "--run", R, "--veri", V, "--split", s], kuyruk=2000)
from PIL import Image
for p in sorted(glob.glob(f"{R}/*.jpg")):
    im = Image.open(p).convert("RGB"); im.thumbnail((1100, 1100)); b = io.BytesIO(); im.save(b, "JPEG", quality=72)
    s = base64.b64encode(b.getvalue()).decode()
    for i in range(0, len(s), 4000): print(f"IMG {os.path.basename(p)} {i // 4000} {s[i:i + 4000]}", flush=True)
