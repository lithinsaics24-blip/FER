"""Download the dlib 68-point landmark model (~100 MB uncompressed) into models/.

    python download_models.py
If the download is blocked, fetch the file manually from
http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2,
extract it and place shape_predictor_68_face_landmarks.dat in models/.
"""
import bz2
import shutil
import urllib.request

import config

URL = "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"


def main():
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    dst = config.DLIB_PREDICTOR
    if dst.is_file():
        print("Already present:", dst)
        return
    tmp = dst.with_suffix(".dat.bz2")
    print("Downloading", URL)
    urllib.request.urlretrieve(URL, tmp)
    print("Extracting ...")
    with bz2.open(tmp, "rb") as src, open(dst, "wb") as out:
        shutil.copyfileobj(src, out)
    tmp.unlink()
    print("Saved", dst)


if __name__ == "__main__":
    main()
