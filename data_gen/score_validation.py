import numpy as np


def align_f0(f0, mel_len, left_pad):
    f0 = np.asarray(f0)
    if f0.ndim != 1 or not np.isfinite(f0).all() or (f0 < 0).any() or mel_len <= 0:
        raise ValueError('Invalid pitch or mel frames.')
    right_pad = mel_len - len(f0) - left_pad
    if right_pad < -8:
        raise ValueError('Pitch and mel frame lengths differ.')
    return np.pad(f0, (left_pad, max(0, right_pad)), mode='constant')[:mel_len]


def validate_score(phones, notes, durations, types):
    length = len(phones)
    if length == 0 or any(len(values) != length for values in (notes, durations, types)):
        raise ValueError('Phone and note sequences must have the same nonzero length.')
    for values, limit in ((notes, 100), (types, 5)):
        values = np.asarray(values)
        if values.ndim != 1 or not np.isfinite(values).all() or (values != np.floor(values)).any() or (values < 0).any() or (values >= limit).any():
            raise ValueError('Invalid note or note type.')
    durations = np.asarray(durations)
    if durations.ndim != 1 or not np.isfinite(durations).all() or (durations < 0).any():
        raise ValueError('Invalid note durations.')


def aligned_frame_count(mel2ph, f0, mel_len, phone_len, max_frames, frames_multiple, max_phones):
    mel2ph, f0 = np.asarray(mel2ph), np.asarray(f0)
    if (mel2ph.shape != (mel_len,) or f0.shape != (mel_len,) or not np.isfinite(f0).all()
            or (f0 < 0).any() or not np.isfinite(mel2ph).all()
            or (mel2ph != np.floor(mel2ph)).any() or (mel2ph < 0).any() or (mel2ph > phone_len).any()):
        raise ValueError('Invalid pitch or phoneme alignment.')
    valid = np.flatnonzero((mel2ph == 0) | (mel2ph > max_phones))
    end = int(valid[0]) if len(valid) else mel_len
    if ((mel2ph[end:] > 0) & (mel2ph[end:] <= max_phones)).any():
        raise ValueError('Noncontiguous phoneme alignment.')
    if phone_len <= 0 or max_phones <= 0 or frames_multiple <= 0:
        raise ValueError('Invalid sequence limits.')
    end = min(end, max_frames)
    end = end // frames_multiple * frames_multiple
    if end <= 0:
        raise ValueError('No usable aligned frames.')
    return end
