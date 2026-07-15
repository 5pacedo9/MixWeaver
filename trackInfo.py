from dataclasses import dataclass

import numpy as np
import soundfile as sf

from analysis.beats import determine_beats_and_tempo
from analysis.key import determine_key



@dataclass
class Track:

    def __init__(self):
        self.file_path = ""
        self.modified_path = ""
        self.bpm = 0.0
        self.target_bpm = 0.0
        self.length = 0.0
        self.stretched_length = 0.0
        self.key = ""
        self.target_key = ""
        self.beats = np.array([])
        self.target_beats = np.array([])
        # self.quantized_percussion = np.array([])
        self.sample_rate = 0

        self.modified = False

        self.stem_path = ""
        self.stem_modified_path = ""
        self.dj_root = None
        self.analysis_root = None

        # intro outro range
        self.intro_startIdx = -1
        self.intro_endIdx = -1
        self.outro_startIdx = -1
        self.outro_endIdx = -1
        self.segments_idx = []

    def load_core_analysis_from_audio(
        self,
        path: str,
        *,
        dj_root: str | None = None,
        analysis_root: str | None = None,
    ):
        """
        load sample rate, length, bpm, beats and key
        """
        self.file_path = path
        self.dj_root = dj_root
        self.analysis_root = analysis_root

        info = sf.info(self.file_path)
        self.sample_rate = info.samplerate
        self.length = info.frames / self.sample_rate

        self.beats, self.bpm = determine_beats_and_tempo(
            self.file_path,
            self.length,
            dj_root=self.dj_root,
            analysis_root=self.analysis_root,
        )

        self.key = determine_key(
            self.file_path,
            dj_root=self.dj_root,
            analysis_root=self.analysis_root,
        )

