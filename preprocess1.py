import numpy as np, librosa

SR = 4000
SEG = 5
HOP = 2.5

def load_audio(path):
    y, _ = librosa.load(path, sr=SR, mono=True)
    return y

def cut_pieces(y, seg_sec=SEG, hop_sec=HOP):
    size = int(seg_sec * SR)
    hop = int(hop_sec * SR)
    if len(y) < size:
        y = np.pad(y, (0, size - len(y)))
    return [y[i:i + size] for i in range(0, len(y) - size + 1, hop)]

def make_logmel(piece):
    m = librosa.feature.melspectrogram(y=piece, sr=SR, n_fft=512,
                                       hop_length=64, n_mels=64, fmax=SR / 2)
    return librosa.power_to_db(m, ref=np.max)

def file_to_images(path):
    return np.stack([make_logmel(p) for p in cut_pieces(load_audio(path))])
