
import mne
from mne.datasets import eegbci
from mne import Epochs, events_from_annotations
from mne.io import concatenate_raws


def load_eeg_data(subject=1):

    print("Downloading EEG dataset...")

    files = eegbci.load_data(
    subjects=subject,
    runs=[4, 8, 12],
    path="data",
    update_path=True
)

    raw_list = []

    for file in files:
        raw = mne.io.read_raw_edf(
            file,
            preload=True,
            verbose="ERROR"
        )

        eegbci.standardize(raw)
        raw_list.append(raw)

    raw = concatenate_raws(raw_list)

    raw.pick("eeg")

    raw.rename_channels(
        lambda name: name.replace(".", "")
    )

    raw.set_montage("colin27_1005", on_missing="ignore")
    raw.filter(
        l_freq=8,
        h_freq=30,
        fir_design="firwin",
        verbose="ERROR"
    )

    events, event_id = events_from_annotations(
    raw,
    event_id=lambda x: {"T1": 1, "T2": 2}.get(x),
    verbose="ERROR"
)
    epochs = Epochs(
        raw,
        events,
        event_id={
            "Left": event_id["T1"],
            "Right": event_id["T2"]
        },
        tmin=1.0,
        tmax=3.5,
        baseline=None,
        preload=True,
        picks=["C3", "Cz", "C4"],
        verbose="ERROR"
    )

    print("EEG data loaded successfully!")

    return epochs
