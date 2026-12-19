"""Command line interface: ``imlscout --frontal F.dcm --lateral L.dcm``."""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path

from . import __version__
from .config import load_config
from .loading import find_scouts, read_scout

log = logging.getLogger("imlscout")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="imlscout",
        description="Estimate age and sex from a frontal and a lateral CT scout, "
                    "and produce a JPEG synthesis image.",
    )
    src = parser.add_argument_group("input (either --frontal and --lateral, or --dicom-dir)")
    src.add_argument("--frontal", "-f", help="frontal scout (DICOM, PNG, TIFF, JPEG or .npy)")
    src.add_argument("--lateral", "-l", help="lateral scout (DICOM, PNG, TIFF, JPEG or .npy)")
    src.add_argument("--dicom-dir", "-d",
                     help="folder of DICOM files of one study: scouts are selected automatically")

    out = parser.add_argument_group("output")
    out.add_argument("--output", "-o", default=".", help="output folder (default: current folder)")
    out.add_argument("--prefix", help="output file name prefix (default: PatientID or input file name)")
    out.add_argument("--dicom", action="store_true",
                     help="also write the synthesis as a DICOM Secondary Capture (DICOM inputs only)")
    out.add_argument("--no-gradcam", action="store_true",
                     help="do not compute the Grad-CAM maps (faster)")
    out.add_argument("--json", action="store_true", help="print the result as JSON on stdout")

    cfg = parser.add_argument_group("configuration")
    cfg.add_argument("--config", "-c", help="JSON configuration file (oai_imlscout.json accepted)")
    cfg.add_argument("--model", help="path of iml-scout-model.pth")
    cfg.add_argument("--quantile-model", help="path of iml-scout-quantilemodel.pkl")
    cfg.add_argument("--device", default="cpu", help="cpu, cuda, cuda:0... or auto (default: cpu)")

    parser.add_argument("--verbose", "-v", action="store_true", help="detailed logs")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def _safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_") or "imlscout"


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")

    if args.dicom_dir and (args.frontal or args.lateral):
        parser.error("use either --dicom-dir, or --frontal and --lateral")
    if not args.dicom_dir and not (args.frontal and args.lateral):
        parser.error("--frontal and --lateral are both required (or use --dicom-dir)")

    # Imported here so that --help stays fast (torch is slow to import)
    from .dicom_export import save_dicom, synthesis_to_dicom
    from .model import IMLScout
    from .synthesis import render_synthesis, save_jpeg

    try:
        if args.dicom_dir:
            frontal, lateral = find_scouts(args.dicom_dir)
        else:
            frontal, lateral = read_scout(args.frontal), read_scout(args.lateral)
        if args.dicom and frontal.dataset is None:
            parser.error("--dicom requires a DICOM frontal scout")

        config = load_config(args.config, {"imlscoutmodel": args.model,
                                           "quantilemodel": args.quantile_model})
        scout = IMLScout(config, device=args.device)
        analysis = scout.analyze(frontal, lateral, gradcam=not args.no_gradcam)
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    prediction = analysis.prediction
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = _safe_name(args.prefix or frontal.patient_id or Path(frontal.source).stem)

    outputs = {"jpeg": str(output_dir / f"{prefix}_imlscout.jpg")}
    image = render_synthesis(analysis)
    save_jpeg(image, outputs["jpeg"])
    if args.dicom:
        outputs["dicom"] = str(output_dir / f"{prefix}_imlscout.dcm")
        save_dicom(synthesis_to_dicom(image, frontal.dataset), outputs["dicom"])
    outputs["json"] = str(output_dir / f"{prefix}_imlscout.json")

    result = {
        "version": __version__,
        **prediction.to_dict(),
        "inputs": {"frontal": frontal.source, "lateral": lateral.source,
                   "patient_id": frontal.patient_id},
        "outputs": outputs,
    }
    with open(outputs["json"], "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(f"Age estimé : {round(prediction.age, 1) + 0.0:.1f} ans "
              f"(IC 95 % : {prediction.age_ci95_low:.0f} - {prediction.age_ci95_high:.0f})")
        print(f"Sexe estimé : {prediction.sex_text}")
        for kind, path in outputs.items():
            print(f"{kind.upper():5s} : {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
