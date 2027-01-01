from pathlib import Path
import io, zipfile, requests

URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"

out_dir = Path("data/raw")
out_dir.mkdir(parents=True, exist_ok=True)
zip_path = out_dir / "ml-1m.zip"

print(f"Downloading {URL}")
r = requests.get(URL, timeout=60)
r.raise_for_status()
zip_path.write_bytes(r.content)

with zipfile.ZipFile(io.BytesIO(r.content)) as z:
    z.extractall(out_dir)

print("Done.")
print("Dataset directory:", out_dir / "ml-1m")
print("IMPORTANT: read data/raw/ml-1m/README before using the dataset.")
