# minor key
keyListMi = ['Abm', 'Ebm', 'Bbm', 'Fm', 'Cm', 'Gm', 'Dm', 'Am', 'Em', 'Bm', 'F#m', 'Dbm']
# major key
keyListMa = ['B', 'F#', 'Db', 'Ab', 'Eb', 'Bb', 'F', 'C', 'G', 'D', 'A', 'E']


_NOTE_TO_SEMITONE = {
    'C': 0,
    'B#': 0,
    'C#': 1,
    'Db': 1,
    'D': 2,
    'D#': 3,
    'Eb': 3,
    'E': 4,
    'Fb': 4,
    'E#': 5,
    'F': 5,
    'F#': 6,
    'Gb': 6,
    'G': 7,
    'G#': 8,
    'Ab': 8,
    'A': 9,
    'A#': 10,
    'Bb': 10,
    'B': 11,
    'Cb': 11,
}

_SEMITONE_TO_MAJOR = {
    0: 'C',
    1: 'Db',
    2: 'D',
    3: 'Eb',
    4: 'E',
    5: 'F',
    6: 'F#',
    7: 'G',
    8: 'Ab',
    9: 'A',
    10: 'Bb',
    11: 'B',
}

_SEMITONE_TO_MINOR = {
    0: 'Cm',
    1: 'Dbm',
    2: 'Dm',
    3: 'Ebm',
    4: 'Em',
    5: 'Fm',
    6: 'F#m',
    7: 'Gm',
    8: 'Abm',
    9: 'Am',
    10: 'Bbm',
    11: 'Bm',
}


def _split_key(key: str) -> tuple[str, bool]:
    key = key.strip()
    if key == '':
        raise ValueError('key must not be empty')
    is_minor = key.endswith('m')
    tonic = key[:-1] if is_minor else key
    return tonic, is_minor


def normalizeKey(key: str) -> str:
    """
    Convert enharmonic aliases such as C#m/D#m/G#m/A#m into the canonical names used
    in this file so the circle-of-fifths logic stays stable.
    """
    tonic, is_minor = _split_key(key)
    if tonic not in _NOTE_TO_SEMITONE:
        raise ValueError(f'Unsupported key: {key}')

    semitone = _NOTE_TO_SEMITONE[tonic]
    if is_minor:
        return _SEMITONE_TO_MINOR[semitone]
    return _SEMITONE_TO_MAJOR[semitone]


def keyToSemitone(key: str) -> int:
    tonic, _ = _split_key(normalizeKey(key))
    return _NOTE_TO_SEMITONE[tonic]


def isMinorKey(key: str) -> bool:
    _, is_minor = _split_key(normalizeKey(key))
    return is_minor


def getSemitoneShift(key_from: str, key_to: str) -> int:
    """
    Return the signed semitone shift needed to move key_from to key_to.
    The result is normalized to the shortest path and can be passed directly to
    bpm_time_stretch_file(..., pitch_shift_semitones=N).
    """
    diff = (keyToSemitone(key_to) - keyToSemitone(key_from)) % 12
    if diff > 6:
        diff -= 12
    return diff


def _harmonic_keys_with_self(key: str) -> list[str]:
    normalized = normalizeKey(key)
    keys = [normalized]
    for candidate in findHarmonicKeys(normalized):
        if candidate not in keys:
            keys.append(candidate)
    return keys


def _filter_targets_by_source_mode(source_key: str, candidate_keys: list[str]) -> list[str]:
    source_is_minor = isMinorKey(source_key)
    return [candidate for candidate in candidate_keys if isMinorKey(candidate) == source_is_minor]


def isHarmonic(key1: str, key2: str):
    """
    Name: isHarmonic
    Parameters: key1: str, key2: str
    Return: bool
    Description: judge if 2 key is harmonic
    """
    if key1 == '' or key2 == '':
        return

    key1 = normalizeKey(key1)
    key2 = normalizeKey(key2)

    if key1.find('m') != -1:
        index1 = keyListMi.index(key1)
        major1 = False
    else:
        index1 = keyListMa.index(key1)
        major1 = True

    if key2.find('m') != -1:
        index2 = keyListMi.index(key2)
        major2 = False
    else:
        index2 = keyListMa.index(key2)
        major2 = True

    if major1 == major2:
        if abs(index1 - index2) <= 1 or abs(index1 - index2) == 11:
            return True
        else:
            return False
    else:
        if index1 == index2:
            return True
        else:
            return False


def findHarmonicKeys(key: str) -> list:
    """
    Name: findHarmonicKeys
    Parameters: key: str
    Return: list
    Description: get keys which are harmonic with offered key and return them in a list
    """
    if key == '':
        return []

    key = normalizeKey(key)
    harmonicKeys = []
    if key.find('m') != -1:
        index = keyListMi.index(key)
        harmonicKeys.append(keyListMa[index])
        harmonicKeys.append(keyListMi[(index + 1) % 12])
        harmonicKeys.append(keyListMi[(index - 1) % 12])
    else:
        index = keyListMa.index(key)
        harmonicKeys.append(keyListMi[index])
        harmonicKeys.append(keyListMa[(index + 1) % 12])
        harmonicKeys.append(keyListMa[(index - 1) % 12])
    return harmonicKeys


def findBestHarmonicShift(keyA: str, keyB: str) -> dict:
    """
    Compute how many semitones track A should be shifted so that A becomes harmonic
    with track B while keeping B unchanged.

    This matches bpm_time_stretch_file(..., pitch_shift_semitones=N):
      - positive N: shift A up by N semitones
      - negative N: shift A down by N semitones
    """
    if keyA == '' or keyB == '':
        raise ValueError('keyA and keyB must not be empty')

    normalized_a = normalizeKey(keyA)
    normalized_b = normalizeKey(keyB)
    target_keys = _filter_targets_by_source_mode(normalized_a, _harmonic_keys_with_self(normalized_b))
    if not target_keys:
        raise ValueError(
            f'No harmonic target reachable by pitch shifting while preserving mode: A={normalized_a}, B={normalized_b}'
        )

    candidates = []

    for target_key in target_keys:
        semitone_shift = getSemitoneShift(normalized_a, target_key)
        candidates.append(
            {
                'target_key_for_a': target_key,
                'pitch_shift_semitones': semitone_shift,
                'already_harmonic': isHarmonic(normalized_a, normalized_b) and semitone_shift == 0,
                'is_exact_match_with_b': target_key == normalized_b,
            }
        )

    candidates.sort(
        key=lambda item: (
            abs(item['pitch_shift_semitones']),
            0 if item['is_exact_match_with_b'] else 1,
            item['pitch_shift_semitones'],
        )
    )

    best = candidates[0]
    return {
        'source_key_a': normalized_a,
        'reference_key_b': normalized_b,
        'pitch_shift_semitones_for_a': best['pitch_shift_semitones'],
        'target_key_for_a': best['target_key_for_a'],
        'a_and_b_are_already_harmonic': isHarmonic(normalized_a, normalized_b),
        'all_harmonic_targets_for_b': _harmonic_keys_with_self(normalized_b),
        'reachable_harmonic_targets_for_a': target_keys,
        'all_shift_candidates_for_a': candidates,
    }


if __name__ == '__main__':
    examples = [
        ('C', 'Am'),
        ('E', 'C'),
        ('C#m', 'A'),
        ('Dbm', 'F#'),
    ]
    for keyA, keyB in examples:
        print(keyA, keyB, findBestHarmonicShift(keyA, keyB))
