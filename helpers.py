
import os
import soundfile as sf
import librosa
import numpy as np
from glob import glob
import sklearn
from os.path import join
from sklearn.linear_model import LogisticRegression
from tqdm import tqdm


def get():
    audio_files = glob(join("Data", "genres_original", "**", "*.wav"))
    audio_files = [f for f in audio_files if os.path.isfile(f)]
    return audio_files


def extract_features(x, sr):
    x = np.asarray(x, dtype=np.float32)
    # Remove silence from beginning and end of audio
    x, _ = librosa.effects.trim(x)

    # Extact each feature using librosa
    centroid = librosa.feature.spectral_centroid(y=x, sr=sr)
    bandwidth = librosa.feature.spectral_bandwidth(y=x, sr=sr)
    rolloff = librosa.feature.spectral_rolloff(y=x, sr=sr, roll_percent=0.85)
    flatness = librosa.feature.spectral_flatness(y=x)
    contrast = librosa.feature.spectral_contrast(y=x, sr=sr)
    zcr = librosa.feature.zero_crossing_rate(y=x)
    rms = librosa.feature.rms(y=x)

    # Time-Average features
    features = [
        np.mean(centroid),
        np.std(centroid),
        np.mean(bandwidth),
        np.std(bandwidth),
        np.mean(rolloff),
        np.std(rolloff),
        np.mean(flatness),
        np.std(flatness),
        np.mean(contrast),
        np.std(contrast),
        np.mean(zcr),
        np.std(zcr),
        np.mean(rms),
        np.std(rms),
    ]

    # Return features
    return np.stack(features)


def clean(audio_files):
    audio_data = {
        "blues": [],
        "classical": [],
        "country": [],
        "disco": [],
        "hiphop": [],
        "jazz": [],
        "metal": [],
        "pop": [],
        "reggae": [],
        "rock": [],
    }
    feature_list = []
    genre_list = []

    for file_path in tqdm(audio_files):
        try:
            original_data, original_sr = sf.read(file_path)

            # resample the audio file
            target_sr = 16000
            x = librosa.resample(
                original_data, orig_sr=original_sr, target_sr=target_sr
            )

            # Extract genre from file path
            genre = file_path.split(os.sep)[-2]

            # Calculate number of samples in 5 seconds
            samples_per_segment = 5 * target_sr

            # Split audio into 5-second segments
            num_segments = int(np.ceil(len(x) / samples_per_segment))

            for i in range(num_segments):
                start = i * samples_per_segment
                end = min((i + 1) * samples_per_segment, len(x))
                segment = x[start:end]

                # Only add segments that are greater than 4 seconds
                len_4_seconds = 4 * target_sr

                if len(segment) > len_4_seconds:
                    audio_data[genre].append(segment)
                    genre_list.append(genre)
                    feature_list.append(extract_features(segment, target_sr))

        except sf.LibsndfileError:
            print(f"The following file_path is corrupted: {file_path}")
            continue

    return audio_data, feature_list, genre_list


def split(X, Y):
    X_train, X_val, X_test, Y_train, Y_val, Y_test = [], [], [], [], [], []
    batches = [600, 600, 600, 600, 600, 594, 600, 600, 600, 600]
    i = [0, 600, 1200, 1800, 2400, 3000, 3594, 4194, 4794, 5394]
    j = [600, 1200, 1800, 2400, 3000, 3594, 4194, 4794, 5394, 5994]
    for k in range(len(batches)):
        # let x and y be subsets of X and Y which reference a specific genre
        x = X[i[k] : j[k]]
        y = Y[i[k] : j[k]]
        # 70% train split, 30% (val & test) split
        x_train, x_temp, y_train, y_temp = sklearn.model_selection.train_test_split(
            x, y, test_size=0.3, random_state=42, stratify=y
        )
        # 15% val split, 15% test split
        x_val, x_test, y_val, y_test = sklearn.model_selection.train_test_split(
            x_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
        )
        X_train = X_train + x_train.tolist()
        X_val = X_val + x_val.tolist()
        X_test = X_test + x_test.tolist()
        Y_train = Y_train + y_train.tolist()
        Y_val = Y_val + y_val.tolist()
        Y_test = Y_test + y_test.tolist()
    return (
        np.array(X_train),
        np.array(X_val),
        np.array(X_test),
        np.array(Y_train),
        np.array(Y_val),
        np.array(Y_test),
    )


def get_embeddings():
    X_train_sc = np.load(join("embeddings", "Vggish_emb_train_2_s.npy"))
    X_val_sc = np.load(join("embeddings", "Vggish_emb_val_2_s.npy"))
    X_test_sc = np.load(join("embeddings", "Vggish_emb_test_2_s.npy"))

    y_train = np.load(join("embeddings", "Vggish_labels_train_2_s.npy"))
    y_val = np.load(join("embeddings", "Vggish_labels_val_2_s.npy"))
    y_test = np.load(join("embeddings", "Vggish_labels_test_2_s.npy"))

    return X_train_sc, X_val_sc, X_test_sc, y_train, y_val, y_test


def trust():
    print("I trust this function will work.")
