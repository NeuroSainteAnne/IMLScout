"""Diagnostic IML-Scout : compare deux installations (ex. serveur Orthanc et poste local).

Lancez-le sur chaque machine avec LES MÊMES fichiers, puis comparez les sorties :

    python scripts/diagnostic.py --model /chemin/iml-scout-model.pth face.dcm profil.dcm

Il affiche les versions des bibliothèques, l'empreinte SHA-256 du modèle, les
caractéristiques DICOM et une empreinte des pixels de chaque scout, et les sorties
brutes du réseau. Il ne dépend que de numpy, scikit-image, pydicom et torch (+ timm),
et fonctionne avec Python >= 3.8 et pydicom 2 ou 3, sans installer IML-Scout.
"""

import argparse
import hashlib
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.simplefilter("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from imlscout.preprocessing import preprocess_scout  # noqa: E402  (numpy + scikit-image only)

GLOBAL_MEAN = -0.3948318362236023
GLOBAL_STD = 0.7056387066841125


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def short_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()[:16]


def tag_value(ds, tag):
    return ds[tag].value if tag in ds else None


def version(name):
    try:
        module = __import__(name)
        return getattr(module, "__version__", "?")
    except ImportError:
        return "absent"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("frontal")
    parser.add_argument("lateral")
    parser.add_argument("--model", required=True, help="iml-scout-model.pth")
    args = parser.parse_args()

    print("== Versions")
    print("python", sys.version.split()[0])
    for name in ("numpy", "skimage", "pydicom", "torch", "timm"):
        print(f"{name:8s}", version(name))

    print("\n== Modèle")
    print("sha256", sha256_file(args.model))

    import pydicom

    inputs = []
    for label, path in (("face", args.frontal), ("profil", args.lateral)):
        ds = pydicom.dcmread(path)
        pixels = ds.pixel_array
        prep = preprocess_scout(pixels, GLOBAL_MEAN, GLOBAL_STD)
        inputs.append(prep)
        meta = getattr(ds, "file_meta", None)
        print(f"\n== Scout {label} : {path}")
        print("fichier sha256      ", sha256_file(path))
        print("SOPInstanceUID      ", ds.get("SOPInstanceUID"))
        print("Series nb / desc    ", ds.get("SeriesNumber"), "/", ds.get("SeriesDescription"))
        print("TransferSyntax      ", getattr(meta, "TransferSyntaxUID", "?"))
        print("Rows x Columns      ", ds.get("Rows"), "x", ds.get("Columns"))
        print("Bits stored / signé ", ds.get("BitsStored"), "/", ds.get("PixelRepresentation"))
        print("Photometric         ", ds.get("PhotometricInterpretation"))
        print("Orientation         ", list(ds.get("ImageOrientationPatient", [])))
        print("PixelSpacing        ", list(ds.get("PixelSpacing", [])))
        print("Instance / acq. time", ds.get("InstanceNumber"), "/", ds.get("AcquisitionTime"))
        print("GE début / fin scout", tag_value(ds, 0x00271050), "/", tag_value(ds, 0x00271051))
        print("pixels dtype / shape", pixels.dtype, pixels.shape)
        print("pixels min / max    ", pixels.min(), pixels.max())
        print("pixels p5 / p95     ", np.percentile(pixels, 5), np.percentile(pixels, 95))
        print("pixels empreinte    ", short_hash(pixels.astype(np.float64)))
        print("prétraité empreinte ", short_hash(prep))

    import torch

    print("\n== Réseau")
    try:
        net = torch.load(args.model, map_location="cpu", weights_only=False)
    except TypeError:  # very old torch
        net = torch.load(args.model, map_location="cpu")
    net = getattr(net, "module", net).eval()
    with torch.no_grad():
        out = net(torch.from_numpy(np.stack(inputs)[:, None])).numpy()
    print(f"âge  face {out[0, 0]:.3f}  profil {out[1, 0]:.3f}")
    print(f"sexe face {out[0, 1]:.4f}  profil {out[1, 1]:.4f}")


if __name__ == "__main__":
    main()
