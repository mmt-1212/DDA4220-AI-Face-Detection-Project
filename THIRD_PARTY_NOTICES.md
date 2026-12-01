# Sources and third-party notices

- Project-specific preprocessing, cache checks, extraction and baseline training were consolidated from this group's `midterm/main` code. The plain MLP architecture was extracted from the group's later exploratory training code. Experimental images, manifests, cached features, weights and results are not included.
- The TorchScript CLIP device/dtype patch in `face_detection/common.py` follows OpenAI CLIP's loader. OpenAI CLIP is MIT-licensed; its notice is retained below. No pretrained weights or tokenizer files are bundled.
- UnivFD provides the research basis and the separately obtained reference head: https://github.com/WisconsinAIVision/UniversalFakeDetect . Its training dataset and weights are not redistributed here.
- RINE is a planned method transfer: https://github.com/mever-team/rine . No RINE implementation is bundled in this initial code consolidation. Follow its license and retain attribution if its source is incorporated later.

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
