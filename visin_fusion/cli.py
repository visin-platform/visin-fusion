#!/usr/bin/env python3
"""Run a config through its pipeline: train, test, visualize and benchmark.

Each stage is one implementation for every model; the model is the
config's CLI.backbone.
Stages run in order, each as its own process; the first one that fails stops the run
with its exit code.

    visin-fusion run -c config.json                          # all four stages
    visin-fusion run -c config.json --stages test,visualize  # some of them
    visin-fusion run -c config.json --upload                 # send visualizations to Visin
    visin-fusion quickstart                                  # the whole pipeline on a bundled sample
    visin-fusion predict --checkpoint model.pth --input camera/ --output out/   # masks for new images
    visin-fusion space --model hf://org/name --space org/name-demo   # a browser demo on Hugging Face

With --output-dir (or FUSION_OUTPUT_DIR), a relative Log.logdir is placed under it, so a
container can keep every run's logs and checkpoints on a mounted volume.
"""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

from visin_fusion._version import __version__
from visin_fusion.config.config_schema import ConfigError, export_schema
from visin_fusion.dataset_tools import dataset_stats, make_manifest, preview, project_lidar
from visin_fusion.export import ExportError, export_onnx
from visin_fusion.inference import Predictor, save_prediction
from visin_fusion.logging_setup import configure_logging
from visin_fusion.pipeline import STAGES, StageFailed
from visin_fusion.pipeline import run as run_pipeline
from visin_fusion.providers import HUB
from visin_fusion.sample import QUICKSTART_CONFIG
from visin_fusion.space import publish_space
from visin_fusion.stored_models import publish_export
from visin_fusion.utils.helpers import replace_camera_folder


def run(argv=None):
    """Parse the options of ``visin-fusion run`` and run the pipeline (visin_fusion/pipeline.py)."""
    parser = argparse.ArgumentParser(prog="visin-fusion run", description=__doc__.split("\n\n")[0])
    parser.add_argument("-c", "--config", required=True, help="config file")
    parser.add_argument(
        "--stages",
        default=",".join(STAGES),
        help=f"comma-separated stages to run, in order (default: {','.join(STAGES)})",
    )
    parser.add_argument("--upload", action="store_true", help="upload visualizations to Visin")
    parser.add_argument(
        "--benchmark-device",
        choices=["cpu", "cuda"],
        help="benchmark on this device only (default: CPU and GPU if available)",
    )
    parser.add_argument(
        "--output-dir",
        default=os.environ.get("FUSION_OUTPUT_DIR"),
        help="directory a relative Log.logdir is placed under (default: $FUSION_OUTPUT_DIR)",
    )
    args = parser.parse_args(argv)

    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    if not stages:
        parser.error("select at least one stage")
    unknown = [s for s in stages if s not in STAGES]
    if unknown:
        parser.error(f"unknown stages {unknown}; choose from {list(STAGES)}")

    configure_logging()
    try:
        run_pipeline(
            args.config,
            stages,
            upload=args.upload,
            benchmark_device=args.benchmark_device,
            output_dir=args.output_dir,
        )
    except (ConfigError, ValueError, FileNotFoundError) as e:
        sys.exit(f"{args.config}: {e}")
    except StageFailed as e:
        print(f"\n{e}", file=sys.stderr)
        sys.exit(e.returncode)


IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")


def predict(argv=None):
    """Write a mask and an overlay for every camera image in ``--input`` (an image or a folder).

    A LiDAR projection, when the model reads one, is the file of the same name in ``--lidar-dir``, or
    in the ``lidar_png`` folder beside the ``camera`` folder.
    """
    parser = argparse.ArgumentParser(prog="visin-fusion predict", description=predict.__doc__.split("\n\n")[0])
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="a local checkpoint, hf://org/name[@commit], or visin://<run UUID>/<model id>",
    )
    parser.add_argument("-c", "--config", help="the training config, for checkpoints from before model_info")
    parser.add_argument("--input", required=True, help="a camera image or a folder of them")
    parser.add_argument("--lidar-dir", help="folder of LiDAR projections named like the camera images")
    parser.add_argument("--output", required=True, help="folder for <name>_mask.png and <name>_overlay.png")
    parser.add_argument(
        "--confidence",
        action="store_true",
        help="also write <name>_confidence.png: the probability of the predicted class, 8-bit",
    )
    parser.add_argument("--device", help="torch device (default: cuda if available, else cpu)")
    args = parser.parse_args(argv)

    source, output = Path(args.input), Path(args.output)
    images = _camera_images(source, output)
    if not images:
        sys.exit(f"No images in {args.input}")
    try:
        if args.checkpoint.startswith((f"{HUB}:", "visin://")):
            predictor = Predictor.from_pretrained(args.checkpoint, config=args.config, device=args.device)
        else:
            predictor = Predictor.from_checkpoint(args.checkpoint, config=args.config, device=args.device)
    except (ValueError, FileNotFoundError, ImportError) as e:
        sys.exit(f"{args.checkpoint}: {e}")
    lidars = _lidar_paths(images, predictor, args.lidar_dir)

    for index, (image, lidar) in enumerate(zip(images, lidars, strict=True), 1):
        rgb = None if predictor.mode == "lidar" else image
        mask = predictor.predict(rgb, lidar)
        confidence = predictor.confidence(rgb, lidar) if args.confidence else None
        relative = image.relative_to(source).parent if source.is_dir() else Path()
        save_prediction(predictor, image, mask, output / relative, image.stem, confidence)
        print(f"{index}/{len(images)}: {image.name}", flush=True)
    print(f"Wrote {len(images)} masks to {args.output}; classes: {', '.join(predictor.class_names)}")


def _camera_images(source, output):
    """The images ``predict`` reads: ``source`` itself, or every image under it except earlier output."""
    if source.is_file():
        return [source]
    output = output.resolve()
    return sorted(
        p for p in source.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES and output not in p.resolve().parents
    )


def _lidar_paths(images, predictor, lidar_dir):
    """The LiDAR projection of each image (``None`` for a camera-only model); exits naming the first one missing."""
    if predictor.mode == "rgb":
        return [None] * len(images)
    layout = predictor.info.get("layout") or {}
    lidars = []
    for image in images:
        if lidar_dir:
            lidar = Path(lidar_dir) / image.name
        else:
            try:
                lidar = Path(
                    replace_camera_folder(str(image), layout.get("lidar", "lidar_png"), layout.get("camera", "camera"))
                )
            except ValueError:
                sys.exit(f"{image} is not in a 'camera' folder, so its LiDAR projection is unknown: use --lidar-dir")
        if not lidar.is_file():
            sys.exit(f"No LiDAR projection for {image} (looked for {lidar}); use --lidar-dir to say where they are")
        lidars.append(lidar)
    return lidars


def export(argv=None):
    """Export one checkpoint to ONNX and compare its probabilities with PyTorch before offering it.

    The result is the only thing on stdout, as JSON; progress goes to stderr.
    """
    parser = argparse.ArgumentParser(prog="visin-fusion export", description=export.__doc__)
    parser.add_argument("--checkpoint", required=True, help="the local checkpoint or inference copy to export")
    parser.add_argument("--format", choices=["onnx"], default="onnx")
    parser.add_argument("--output", help="output file (default: checkpoint path with .onnx)")
    parser.add_argument("--size", type=int, help="square input size (default: model_info.transforms.resize)")
    parser.add_argument(
        "--frames", type=Path, help="frame list used for parity; relative entries resolve under --dataset-root"
    )
    parser.add_argument("--dataset-root", type=Path, help="dataset folder (default: the frame list's folder)")
    parser.add_argument("--publish", action="store_true", help="save the ONNX export in the checkpoint's Visin run")
    parser.add_argument("--run", help="training UUID for --publish")
    parser.add_argument("--licence", help="model licence id for --publish")
    parser.add_argument("--credit", help="model attribution for --publish")
    args = parser.parse_args(argv)
    if args.size is not None and args.size < 1:
        parser.error("--size must be positive")
    if args.publish and (not args.run or not args.frames):
        parser.error("--publish requires --run and --frames for parity on actual sample frames")
    output = args.output or str(Path(args.checkpoint).with_suffix(".onnx"))
    configure_logging(stream=sys.stderr)
    try:
        frames = _export_frames(args.frames, args.dataset_root)
        result = export_onnx(args.checkpoint, output, frames=frames, size=args.size)
        if args.publish:
            publish_export(result, args.run, licence=args.licence, credit=args.credit)
    except (ExportError, ValueError, FileNotFoundError, ImportError) as exc:
        sys.exit(f"{args.checkpoint}: {exc}")
    print(json.dumps(result, indent=2))


def _export_frames(path, root):
    """Frame pairs for parity, using the dataset marker/layout's conventional camera and lidar folders."""
    if path is None:
        return []
    root = root or path.parent
    frames = []
    for line in path.read_text().splitlines():
        name = line.strip()
        if not name:
            continue
        camera = Path(name)
        if not camera.is_absolute():
            camera = root / camera
        try:
            lidar = Path(replace_camera_folder(str(camera), "lidar_png"))
        except ValueError:
            lidar = None
        frames.append((camera, lidar if lidar and lidar.is_file() else None))
    if not frames:
        raise ValueError("the parity frame list is empty")
    return frames


def quickstart(argv=None):
    """Train, test, visualize and benchmark CLFTv2 on the sample dataset shipped with the package.

    Takes the options of ``run`` except ``-c``; results go to ``logs/quickstart`` in the working directory.
    """
    with tempfile.TemporaryDirectory(prefix="quickstart-") as tmp:
        path = Path(tmp) / "quickstart.json"
        path.write_text(json.dumps(QUICKSTART_CONFIG))
        return run(["-c", str(path), *(argv or [])])


def dataset(argv=None):
    """Prepare your own dataset: ``manifest`` writes dataset.json, ``project-lidar`` makes lidar_png, ``stats``
    computes the LiDAR normalization and class weights, ``preview`` renders annotations in color."""
    tools = {
        "manifest": make_manifest.main,
        "project-lidar": project_lidar.main,
        "stats": dataset_stats.main,
        "preview": preview.main,
    }
    args = list(argv or [])
    if not args or args[0] not in tools:
        raise SystemExit(f"usage: visin-fusion dataset {'|'.join(tools)} [options]  (add -h for a tool's options)")
    return tools[args[0]](args[1:])


def space(argv=None):
    """Create a Hugging Face Space where anyone can try a published model in the browser."""
    parser = argparse.ArgumentParser(prog="visin-fusion space", description=space.__doc__)
    parser.add_argument("--model", required=True, help="the published model, hf://org/name[@commit]")
    parser.add_argument("--space", required=True, help="the Space to create, org/name")
    parser.add_argument("--private", action="store_true", help="make the Space private (default: public)")
    args = parser.parse_args(argv)
    try:
        url = publish_space(args.model, args.space, private=args.private)
    except (ValueError, ImportError) as e:
        sys.exit(f"{args.model}: {e}")
    print(url)


def schema(argv=None):
    """Print the JSON schema of a config file, for editors and validation."""
    if argv:
        raise SystemExit("usage: visin-fusion schema")
    print(json.dumps(export_schema(), indent=2))


COMMANDS = {
    "quickstart": (quickstart, "train, test, visualize and benchmark CLFTv2 on the bundled sample"),
    "run": (run, "run a config through its stages: train, test, visualize, benchmark"),
    "predict": (predict, "write a mask and an overlay for each camera image"),
    "export": (export, "export a checkpoint to ONNX, checked against PyTorch"),
    "space": (space, "create a Hugging Face Space to try a published model in the browser"),
    "dataset": (dataset, "prepare your own dataset: manifest, project-lidar, stats, preview"),
    "schema": (schema, "print the JSON schema of a config file"),
}


def usage():
    """The top-level help: every command with its line."""
    width = max(map(len, COMMANDS))
    return "\n".join(
        [
            "usage: visin-fusion <command> [options]",
            "",
            "Train, test, run and publish camera and LiDAR segmentation models.",
            "",
            "commands:",
            *(f"  {name:<{width}}  {line}" for name, (_, line) in COMMANDS.items()),
            "",
            "options:",
            "  -h, --help     show this help and exit",
            "  -V, --version  print the version and exit",
            "",
            "Run 'visin-fusion <command> -h' for a command's options.",
        ]
    )


def main(argv=None):
    """Dispatch ``visin-fusion <command>`` to one of COMMANDS (see ``--help``)."""
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print(usage())
        return None
    if args[0] in ("-V", "--version"):
        print(f"visin-fusion {__version__}")
        return None
    if args[0] not in COMMANDS:
        raise SystemExit(f"visin-fusion: unknown command {args[0]!r}\n\n{usage()}")
    command, _ = COMMANDS[args[0]]
    return command(args[1:])


if __name__ == "__main__":
    main()
