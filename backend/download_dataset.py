
from mne.datasets import eegbci

print("Starting EEG dataset download...")

files = eegbci.load_data(
    subjects=1,
    #Runs 4, 8 aur 12 
    # mein left-hand aur right-hand motor imagery tasks ki recordings hoti hain.
    runs=[4, 8, 12],
    path="data"
)

print("Dataset downloaded successfully!")

print("Downloaded files:")
for file in files:
    print(file)
