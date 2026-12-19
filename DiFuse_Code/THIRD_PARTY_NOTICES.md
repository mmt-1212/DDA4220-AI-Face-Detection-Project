# Sources and third-party notices

This file credits third-party code and preserves its license terms, including the MIT license for OpenAI CLIP. The package includes selected trained heads and results. It excludes raw images, third-party pretrained weights and full feature caches.

- Project-specific preprocessing, cache checks, extraction and baseline training were consolidated from this group's `midterm/main` code. The plain MLP architecture was extracted from the group's later exploratory training code. Split manifests and selected trained heads are included.
- The TorchScript CLIP device/dtype patch in `face_detection/common.py` follows OpenAI CLIP's loader. OpenAI CLIP is MIT-licensed; its notice is retained below. No pretrained weights or tokenizer files are bundled.
- UnivFD provides the research basis and the separately obtained reference head: https://github.com/WisconsinAIVision/UniversalFakeDetect . Its training dataset and weights are not redistributed here.
- RINE (Koutlis and Papadopoulos, ECCV 2024) is adapted from https://github.com/mever-team/rine under Apache-2.0. The project uses cached ViT-L/14 features, keeps the DDA4220 augmentation and validation protocol, and specializes SupCon to one view per sample. The upstream license is retained in licenses/RINE-Apache-2.0.txt.

## OpenAI CLIP — MIT License

Copyright (c) 2021 OpenAI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
