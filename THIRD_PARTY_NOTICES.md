# Third-Party Notices

This repository does not vendor the HM-LD1 SDK, MediaPipe model files, Python
wheels, or OpenCV binaries by default.

- HM-LD1 SDK: used as an external dependency. Check the SDK repository for its
  license and redistribution terms.
- MediaPipe Tasks and HandLandmarker model: downloaded separately by
  `scripts/download_models.sh`. MediaPipe is distributed by Google under the
  Apache License 2.0.
- OpenCV, NumPy, and other Python packages: installed from Python package
  indexes according to `requirements.txt`; each package keeps its own license.

Review all third-party licenses before publishing a bundled release that
includes binary model files or dependency artifacts.

