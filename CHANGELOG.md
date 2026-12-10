# Changelog

All notable changes to this package are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). Until 1.0, a minor version may change
the public API; a patch version never does.

The release workflow writes each version's entry from the conventional commits since the previous
one, together with anything written by hand under Unreleased.

## [Unreleased]

## [0.8.0] - 2026-12-10

### Breaking changes

- require Python 3.11 and visin 0.12, and drop thop, fvcore and GPUtil

### Changed

- Benchmarks count FLOPs with PyTorch's own counter (`torch.utils.flop_counter`) and read GPU details through
  torch, so `thop`, `fvcore` and `GPUtil` are no longer dependencies. `total_flops` keeps its unit
  (multiply-adds), but now includes the attention matmuls thop missed: transformer models report more than
  before (on the ZOD examples, CLFTv2 35.4 instead of 30.9 GMACs, MaskFormer 25.6 instead of 17.3, Mask2Former
  48.8 instead of 42.3; DeepLabV3+ unchanged at 44.5). `flops_method` is `torch (multiply-adds)`.
- ONNX export uses the `torch.export`-based exporter. MaskFormer, which the old exporter could not export, now
  does. The `onnx` extra needs torch 2.9 or later and installs `onnxscript`. The opset is torch's own (20 on
  torch 2.9) and is reported in the result.
- `visin-fusion export` writes only its JSON result to stdout; progress goes to stderr.
- `visin-fusion --help` lists every command with a line on what it does, and `visin-fusion --version` prints the
  version.
- Test, visualize and resumed training read checkpoints as data only (`weights_only=True`): a checkpoint that
  holds anything else is refused instead of unpickled.
- Lower bounds for every dependency, tested in CI at those versions: `numpy>=1.24`, `scipy>=1.10`,
  `pandas>=2.0`, `opencv-python>=4.8`, `tensorboard>=2.14`, `tqdm>=4.64`, `psutil>=5.9.4`, `Pillow>=9.2`,
  `nvidia-ml-py>=12.535`, and `torch>=2.4`, `torchvision>=0.19`. The `visin` extra needs `visin>=0.12` and no
  longer installs `requests`.
- Python 3.11 or newer is required: 3.10 reached end of life in October 2026. CI tests 3.11 to 3.15. The `onnx` extra
  needs 3.14 or older until onnxruntime publishes wheels for 3.15.
- A `visin:` dataset root no longer needs `VISIN_DATASET_URL` when `VISIN_URL` is set: the dataset service is the
  one that Visin names. `VISIN_DATASET_URL` still overrides it.

### Fixed

- The config schema loads on pydantic 2.0 (it refused the `model_` field names).
- raise the Pillow and psutil floors to releases with Python 3.11 wheels, and test 3.15 without the onnx extra

### Added

- require Python 3.11 and visin 0.12, and drop thop, fvcore and GPUtil

[Unreleased]: https://github.com/visin-platform/visin-fusion/compare/v0.8.0...HEAD
[0.8.0]: https://github.com/visin-platform/visin-fusion/compare/v0.7.0...v0.8.0
## [0.7.0] - 2026-10-14

### Added

- stop training when values go non-finite, and choose the precision

[0.7.0]: https://github.com/visin-platform/visin-fusion/compare/v0.6.0...v0.7.0

## [0.6.0] - 2026-10-12

### Added

- publish models to Visin and export them to ONNX with confidence maps

### Fixed

- type-check Visin model storage against SDKs that predate it

[0.6.0]: https://github.com/visin-platform/visin-fusion/compare/v0.5.0...v0.6.0
## [0.5.0] - 2026-10-04

### Added

- add evaluation leaderboards with unified verification and simplify public config

[0.5.0]: https://github.com/visin-platform/visin-fusion/compare/v0.4.0...v0.5.0
## [0.4.0] - 2026-10-03

### Added

- use latest visin package
- read and publish Hugging Face models and datasets

[0.4.0]: https://github.com/visin-platform/visin-fusion/compare/v0.3.0...v0.4.0
## [0.3.0] - 2026-10-02

### Added

- installable quickstart, inference, model registry and pipeline API

### Fixed

- set coverage precision to 2 decimal points

[0.3.0]: https://github.com/visin-platform/visin-fusion/compare/v0.2.0...v0.3.0
## [0.2.0] - 2026-10-01

### Added

- add examples to documentation

### Fixed

- config schema test

[0.2.0]: https://github.com/visin-platform/visin-fusion/compare/v0.1.1...v0.2.0
## [0.1.1] - 2026-09-30

No user-facing changes.

[0.1.1]: https://github.com/visin-platform/visin-fusion/compare/v0.1.0...v0.1.1
## [0.1.0] - 2026-09-28

- Packaged the code as `visin_fusion` with model, training and Visin extras, a console command,
  versioned JSON Schema, model-owned training defaults, and optional reporting callbacks.
- Existing `run.py` and legacy import paths remain available in a source checkout.

The training code became a generic tool: one implementation per stage for every model
(`visin_fusion/engine/stages/<stage>/common.py`, `visin_fusion/models/registry.py`), configs built from presets, datasets described by
`dataset.json` and downloadable from Visin. Results from earlier code differ in these ways:

### Changes to results

- **AP** is computed the same way for every model, over every stored pixel. CLFTv2, MaskFormer,
  Mask2Former and DeepLabV3+ used to rank a random, unseeded sample of 100,000 pixels, so their AP moved
  by up to about 0.02 between runs of one checkpoint. CLFT's AP is unchanged. How AP is computed:
  `docs/metrics.md`.
- **Testing** evaluates every frame of every test set. CLFT used to drop the last partial batch of each
  (at batch 8 on ZOD: 4 of 356 day-fair frames, 3 of 59 day-rain, 2 of 26 night-rain), so CLFT and the
  other models were not scored on the same frames.
- **Validation** during training uses every frame, in order. CLFT and CLFTv2 shuffled it and
  dropped the last partial batch; DeepLabV3+ dropped it. The best checkpoint and early stopping follow
  the validation mIoU, so they can change.
- **Labels** are resized and cropped with pixel-centre nearest sampling (`nearest-exact`). Plain
  `nearest` shifted labels against the image by up to a pixel, in opposite directions for flipped and
  unflipped samples. New training runs are not bit-comparable with earlier ones.
- **Mask2Former's validation loss** is its Hungarian loss, like its training loss (it was
  cross-entropy, so the two were not comparable). Only the logged loss changes.
- **Resuming** a CLFTv2, MaskFormer or Mask2Former run continues its learning-rate schedule;
  checkpoints now store it. The warmup and decay used to start over.
- **Training seeds** torch in every model (only CLFTv2 did), so CLFT, MaskFormer, Mask2Former and
  DeepLabV3+ runs of one config no longer start from different weights.

### Fixed

- CLFTv2 checkpoints loaded with `strict=False`: a checkpoint missing layers was tested with those layers
  random, without a warning. All checkpoints now load strictly.
- DeepLabV3+ could train one fusion strategy and test another (`fusion_strategy` vs `fusion_type`,
  different defaults).
- Visualizations of CLFTv2, MaskFormer and Mask2Former were uploaded to Visin as epoch 0.
- Label values above every mapped class (e.g. 255) crashed relabelling.
- Any dataset not named zod, waymo or iseauto crashed training, and CLFT scored it against the wrong
  classes.
- Test stages failed on machines without CUDA; TensorBoard logs went to `./runs`.
- A failing benchmark config was skipped and an empty result reported; benchmarks timed models in
  training mode after profiling.
- A missing annotation silently became an empty mask; it now prints a warning naming the file.

[0.1.0]: https://github.com/visin-platform/visin-fusion/releases/tag/v0.1.0
