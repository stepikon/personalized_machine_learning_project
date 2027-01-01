from pathlib import Path
import argparse
import urllib.request
import zipfile

URL = "https://files.grouplens.org/datasets/hetrec2011/hetrec2011-lastfm-2k.zip"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data/raw/lastfm-2k")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    zip_path = out / "hetrec2011-lastfm-2k.zip"

    if not zip_path.exists():
        print("Downloading:", URL)
        urllib.request.urlretrieve(URL, zip_path)
    else:
        print("Archive already exists:", zip_path)

    print("Extracting to:", out)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out)

    print("Done.")
    print("Expected files include user_artists.dat, artists.dat, tags.dat,")
    print("user_taggedartists.dat, and user_taggedartists-timestamps.dat.")

if __name__ == "__main__":
    main()
