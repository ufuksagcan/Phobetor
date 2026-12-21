# Colab defterini yerelde uctan uca calistirir: google.colab ve kagglehub indirmesi taklit, GPU kontrolu atlanir.
import json, sys, types, os
nb = json.load(open(sys.argv[1]))
VERI, MODEL = sys.argv[2], sys.argv[3]
import kagglehub, torch, google
g = google; c = types.ModuleType("google.colab")
ud = types.ModuleType("google.colab.userdata"); ud.get = lambda k: (_ for _ in ()).throw(TimeoutError("secrets"))
fl = types.ModuleType("google.colab.files"); fl.download = lambda p: print("[indirme taklidi]", p)
c.userdata, c.files = ud, fl; g.colab = c
sys.modules.update({"google.colab": c, "google.colab.userdata": ud, "google.colab.files": fl})
import kagglehub
kagglehub.notebook_output_download = lambda h: VERI if "tur5c" in h else MODEL
import torch
torch.cuda.is_available = lambda: True; torch.cuda.get_device_name = lambda i: "sahte"
ns = {}
for i, cell in enumerate(nb["cells"]):
    if cell["cell_type"] != "code":
        continue
    src = "".join(cell["source"])
    src = src.replace('KAGGLE_ANAHTAR = ""', 'KAGGLE_ANAHTAR = os.environ.get("TEST_ANAHTAR", "")', 1).replace("ADIM = 8000", "ADIM = 30", 1)
    src = src.replace('calis("pip -q install -U kagglehub")', 'pass')
    src = src.replace("--batch 16", "--batch 2")
    src = src.replace('OUT = "/content/phobetor_pn_cok"', 'OUT = "/tmp/nbtest/out"').replace('"/content/', '"/tmp/nbtest/')
    src = src.replace("/content/Phobetor", "/tmp/nbtest/Phobetor").replace('C = "/content/cache"', 'C = "/tmp/nbtest/cache"')
    print(f"\n######## hucre {i}", flush=True)
    exec(compile("import os\n" + src, f"hucre{i}", "exec"), ns)
print("\nDEFTER BASARIYLA BITTI")
