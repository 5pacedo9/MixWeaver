# Third-Party Notices

MixWeaver is licensed under the GNU Affero General Public License v3.0 or
later (`AGPL-3.0-or-later`). This file identifies third-party material adapted
into the source tree and external software used by the project. Third-party
components remain subject to their respective licenses.

The MixWeaver source repository does not redistribute the external packages,
system libraries, pretrained model weights, music recordings, or separated
stems listed below unless a particular release explicitly states otherwise.

## Adapted material

### Essentia

- Project: Essentia
- Source: https://github.com/MTG/essentia
- Tutorial source:
  https://essentia.upf.edu/tutorial_tonal_hpcpkeyscale.html
- Local use: portions of `analysis/key.py`, especially `predictKey`
- Copyright: Copyright (C) 2009-2020 Universitat Pompeu Fabra
- License: GNU Affero General Public License v3.0 or later
- Upstream license:
  https://raw.githubusercontent.com/MTG/essentia/master/Essentia%20Licensing.txt
- Modifications: integrated the tutorial's streaming HPCP/key-estimation
  pipeline into MixWeaver, selected the electronic-music key profile, returned
  an ID3-compatible key string, and added project cache integration.

The complete AGPL license text is provided in the repository's `LICENSE` file.

### MSAF (Music Structure Analysis Framework)

- Project: MSAF
- Source: https://github.com/urinieto/msaf
- Tutorial source: https://msaf.readthedocs.io/en/latest/tutorial.html
- Local use: MIREX segment-output logic in `analysis/boundary.py`
- Copyright: Copyright (c) 2016, Oriol Nieto
- License: MIT License

MSAF license notice:

> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to
> deal in the Software without restriction, including without limitation the
> rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
> sell copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in
> all copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.

## External software dependencies

The following packages are imported or invoked by MixWeaver but are expected
to be installed separately. Listing them here does not relicense them under
the MixWeaver license.

| Component | Upstream license | Project source |
| --- | --- | --- |
| BeatNet | CC BY 4.0 | https://github.com/mjhydri/BeatNet |
| Demucs | MIT | https://github.com/facebookresearch/demucs |
| Matplotlib | Matplotlib License | https://github.com/matplotlib/matplotlib |
| NumPy | BSD-3-Clause | https://github.com/numpy/numpy |
| pyloudnorm | MIT | https://github.com/csteinmetz1/pyloudnorm |
| pyrubberband | ISC | https://github.com/bmcfee/pyrubberband |
| PyTorch | BSD-3-Clause | https://github.com/pytorch/pytorch |
| python-soundfile | BSD-3-Clause | https://github.com/bastibe/python-soundfile |
| SciPy | BSD-3-Clause | https://github.com/scipy/scipy |

### Rubber Band Library

`pyrubberband` invokes the separately installed Rubber Band Library and command
line program. Rubber Band is distributed under the GNU General Public License,
version 2 or later (`GPL-2.0-or-later`), with a commercial-license option.

- Project: https://breakfastquay.com/rubberband/
- License information: https://breakfastquay.com/rubberband/license.html

Anyone redistributing a Rubber Band binary with MixWeaver must independently
satisfy the GPL requirements for that binary and its corresponding source.

### libsndfile

`python-soundfile` uses libsndfile, which is distributed under the GNU Lesser
General Public License v2.1. Binary distributions or container images that
bundle libsndfile must retain its notices and satisfy the applicable LGPL
redistribution requirements.

- Project: https://github.com/libsndfile/libsndfile
- License: https://github.com/libsndfile/libsndfile/blob/master/COPYING

## Models, datasets, and audio

BeatNet and Demucs may use pretrained model weights. This source repository
does not grant rights to those weights and does not redistribute them. Consult
the model provider and the exact release used before packaging any weights.

The AGPL license for MixWeaver does not cover third-party music recordings,
separated stems, rendered transitions, listening-test assets, or participant
data. Those materials require their own provenance, permissions, and license
or data-use statement.
