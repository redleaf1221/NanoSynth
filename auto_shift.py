import argparse
import librosa
from scipy.io import wavfile
import os


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("src", help="源音频 WAV")
    parser.add_argument("-o", "--output", default=".\\atoms", help="输出路径")
    args = parser.parse_args()

    y, sr = librosa.load(args.src, sr=None)

    for i in range(-12, 13):
        y_shifted = librosa.effects.pitch_shift(y, sr=sr, n_steps=i)
        os.makedirs(args.output, exist_ok=True)
        wavfile.write(os.path.join(args.output, os.path.basename(str(args.src)).replace(".wav", f"_{i}.wav")),
                      int(sr), y_shifted)


if __name__ == "__main__":
    main()
