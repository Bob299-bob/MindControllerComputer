
from eeg_processor import load_eeg_data

epochs = load_eeg_data()

print("Total EEG samples:", len(epochs))
print("Channels:", epochs.ch_names)
print("Data shape:", epochs.get_data().shape)
print("Event labels:", epochs.event_id)
