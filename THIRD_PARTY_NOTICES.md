# Sources and third-party notices

本文件说明代码来源，并保留所参考第三方代码附带的许可证文本；不参与模型训练。OpenAI CLIP的MIT许可文本保留如下。本组训练的分类头与本轮实验输出随仓库共享；原始数据、第三方预训练权重和特征缓存不纳入共享Git仓库。

- Project-specific preprocessing, cache checks, extraction and baseline training were consolidated from this group's `midterm/main` code. The plain MLP architecture was extracted from the group's later exploratory training code. The group's trained classification heads and completed six-group results are shared in the repository; experimental images, dataset manifests, cached features and third-party pretrained weights are excluded.
- The TorchScript CLIP device/dtype patch in `face_detection/common.py` follows OpenAI CLIP's loader. OpenAI CLIP is MIT-licensed; its notice is retained below. No pretrained weights or tokenizer files are bundled.
- UnivFD provides the research basis and the separately obtained reference head: https://github.com/WisconsinAIVision/UniversalFakeDetect . Its training dataset and weights are not redistributed here.
- RINE (Koutlis and Papadopoulos, ECCV 2024) is adapted from https://github.com/mever-team/rine under Apache-2.0. The supplementary experiments retain the teammate implementation in `local_review_20261210/source/` and upstream modules in `local_review_20261210/audit_fusion/official_rine/` for parity checks. The upstream license is retained in [RINE-Apache-2.0.txt](local_review_20261210/source/licenses/RINE-Apache-2.0.txt); attribution and modifications are described in `local_review_20261210/source/THIRD_PARTY_NOTICES.md` and report E1.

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
