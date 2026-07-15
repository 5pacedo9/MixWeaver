# Copyright (C) 2026 MixWeaver authors
#
# Portions of predictKey are adapted from Essentia's "Tonality analysis:
# HPCP, key and scale detection" tutorial:
# https://essentia.upf.edu/tutorial_tonal_hpcpkeyscale.html
# Essentia is Copyright (C) 2009-2020 Universitat Pompeu Fabra and is
# licensed under the GNU Affero General Public License v3.0 or later.
# See LICENSE and THIRD_PARTY_NOTICES.md for details.
#
# SPDX-License-Identifier: AGPL-3.0-or-later

import json
import logging
from pathlib import Path

import essentia.streaming as ess
import essentia
from analysis.beats import _analysis_json_path_for_audio


logger = logging.getLogger(__name__)


def predictKey(audio_file: str) -> str:
    # Initialize algorithms we will use.
    loader = ess.MonoLoader(filename=audio_file)
    framecutter = ess.FrameCutter(frameSize=4096, hopSize=2048, silentFrames='noise')
    windowing = ess.Windowing(type='blackmanharris62')
    spectrum = ess.Spectrum()
    spectralpeaks = ess.SpectralPeaks(orderBy='magnitude',
                                      magnitudeThreshold=0.00001,
                                      minFrequency=20,
                                      maxFrequency=3500,
                                      maxPeaks=60)

    # Use default HPCP parameters for plots.
    # However we will need higher resolution and custom parameters for better Key estimation.

    hpcp = ess.HPCP()
    hpcp_key = ess.HPCP(size=36,  # We will need higher resolution for Key estimation.
                        referenceFrequency=440,  # Assume tuning frequency is 44100.
                        bandPreset=False,
                        minFrequency=20,
                        maxFrequency=3500,
                        weightType='cosine',
                        nonLinear=False,
                        windowSize=1.)

    key = ess.Key(profileType='edma',  # Use profile for electronic music.
                  numHarmonics=4,
                  pcpSize=36,
                  slope=0.6,
                  usePolyphony=True,
                  useThreeChords=True)

    # Use pool to store data.
    pool = essentia.Pool()

    # Connect streaming algorithms.
    loader.audio >> framecutter.signal
    framecutter.frame >> windowing.frame >> spectrum.frame
    spectrum.spectrum >> spectralpeaks.spectrum
    spectralpeaks.magnitudes >> hpcp.magnitudes
    spectralpeaks.frequencies >> hpcp.frequencies
    spectralpeaks.magnitudes >> hpcp_key.magnitudes
    spectralpeaks.frequencies >> hpcp_key.frequencies
    hpcp_key.hpcp >> key.pcp
    hpcp.hpcp >> (pool, 'tonal.hpcp')
    key.key >> (pool, 'tonal.key_key')
    key.scale >> (pool, 'tonal.key_scale')
    key.strength >> (pool, 'tonal.key_strength')

    # Run streaming network.
    essentia.run(loader)

    # make str compatible for id3 TKEY
    TKEY = pool['tonal.key_key']
    if pool['tonal.key_scale'] == 'minor':
        TKEY += 'm'

    return TKEY


def _load_cached_key_from_json(json_path) -> str | None:
    if not json_path.exists():
        return None

    with json_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    key = payload.get("key")
    if isinstance(key, str) and key.strip() != "":
        return key
    return None


def determine_key(
    audio_file: str,
    *,
    analysis_root: str | Path | None = None,
    dj_root: str | Path | None = None,
) -> str:
    json_path = _analysis_json_path_for_audio(
        audio_file,
        analysis_root=analysis_root,
        dj_root=dj_root,
    )
    cached_key = _load_cached_key_from_json(json_path)
    if cached_key is not None:
        logger.info("Loading cached key from %s", json_path)
        return cached_key

    return predictKey(audio_file)


if __name__ == '__main__':
    sample_audio_path = "<DJ_ROOT>/EDM Progressive House/Track.mp3"
    if sample_audio_path.startswith("<"):
        raise SystemExit("Update sample_audio_path before running this example.")
    print(predictKey(sample_audio_path))
