# npz_to_events.py
import argparse
import numpy as np
from utils import load_sequence_binary, save_sequence_json


def main():
    parser = argparse.ArgumentParser(description="将紧凑的NPZ文件转换为JSON便于处理")
    parser.add_argument("src_npz", help="分析生成的序列文件 (.npz)")
    parser.add_argument("out_json", help="输出事件列表JSON路径")
    args = parser.parse_args()

    times, amplitudes, atom_indices, atom_paths, fs = load_sequence_binary(args.src_npz)

    events = []
    for t, a, idx in zip(times, amplitudes, atom_indices):
        events.append({
            "time": float(t),
            "amplitude": float(a),
            "atom_index": int(idx)
        })
    print(len(events))

    save_sequence_json(events, atom_paths, fs, args.out_json)


if __name__ == "__main__":
    main()
