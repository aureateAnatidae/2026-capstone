import logging
from collections.abc import Sequence
from pathlib import Path

import mne
import pandas as pd
import soundfile as sf
from mne_bids import BIDSPath, find_matching_paths, get_entity_vals, read_raw_bids

from sandbox.config import DATA_PATH, SONG_NAMES

logger = logging.getLogger(__name__)


montage = mne.channels.make_standard_montage("GSN-HydroCel-129")


def LoadMUSIN_G(
    filepath: Path = DATA_PATH / "ds003774-download",
    subject_slice: slice = slice(0, 20),
    sfreq: int = 125,
    sessions: Sequence[int | str] | None = None,
) -> pd.DataFrame:
    """
    Load data from https://openneuro.org/datasets/ds003774/versions/1.0.2

    Returns one row per recording (one song for one participant), with columns:
        subject, session, run, song_num, song_name, sfreq, n_times, duration_s,
        wav_path, bids_path, raw

    Note:
        - for 11 participants, the sampling rate of EEG is 1000Hz, for the remaining 9, 250Hz.
            - resample all to 125 Hz by default
        - the 1st session corresponds to song 1 (the README says each session is a song number).
        - `subject_slice` picks which participants to load.
        - `sessions` picks which sessions (= song numbers, e.g. [1, 9, 10]) to load; the
          other recordings are never read from disk. None loads all sessions.
    """
    subjects = get_entity_vals(filepath, "subject")[subject_slice]
    available = get_entity_vals(filepath, "session")
    if sessions is None:
        sessions = available
    else:
        sessions = [str(ses).zfill(2) for ses in sessions]
        missing = sorted(set(sessions) - set(available))
        if missing:
            raise ValueError(
                f"Sessions {missing} not in dataset (available: {available})"
            )
    task = get_entity_vals(filepath, "task")[0]

    rows = []
    for sub in subjects:
        logger.info("Subject: " + sub)
        for ses in sessions:
            logger.info("Session: " + ses)
            paths = find_matching_paths(
                subjects=sub,
                sessions=ses,
                tasks=task,
                extensions=[".set"],
                suffixes="eeg",
                root=filepath,
            )
            song_num = int(ses)
            song_file = filepath / "Code" / "ESongs" / f"{song_num}.esh.wav"

            for path in paths:
                raw = read_raw_bids(path)
                raw.resample(sfreq=sfreq)

                # Provided data names the 'Cz" electrode, "E129"
                raw.rename_channels({"E129": "Cz"})
                raw.set_montage(montage)

                audio_rate = sf.info(song_file).samplerate  # header only; no audio read

                raw.load_data()

                rows.append(
                    {
                        "subject": sub,
                        "session": ses,
                        "run": path.run,
                        "song_num": song_num,
                        "song_name": SONG_NAMES[song_num],
                        "wav_path": song_file,
                        # "audio": audio,
                        "audio_rate": audio_rate,
                        "bids_path": path,
                        "raw": raw,
                    }
                )

    return pd.DataFrame(rows)
