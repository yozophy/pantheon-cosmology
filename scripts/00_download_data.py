from pathlib import Path
import requests

BASE_URL = (
    "https://raw.githubusercontent.com/PantheonPlusSH0ES/DataRelease/"
    "main/Pantheon%2B_Data/4_DISTANCES_AND_COVAR"
)

FILES = {
    "Pantheon+SH0ES.dat": f"{BASE_URL}/Pantheon%2BSH0ES.dat",
    "Pantheon+SH0ES_STAT+SYS.cov": f"{BASE_URL}/Pantheon%2BSH0ES_STAT%2BSYS.cov",
}

data_dir = Path("data")
data_dir.mkdir(exist_ok=True)

for filename, url in FILES.items():
    target = data_dir / filename
    print(f"Mengunduh {filename}...")
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    target.write_bytes(resp.content)
    print(f"Tersimpan: {target} ({target.stat().st_size / 1024:.1f} KB)")