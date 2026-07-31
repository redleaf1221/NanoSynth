# events_to_npz.py
import argparse
import numpy as np
from utils import load_sequence_json, save_sequence_binary


def main():
    parser = argparse.ArgumentParser(description="将事件列表转换为紧凑的NPZ文件便于存储")
    parser.add_argument("src_json", help="输入事件列表JSON路径")
    parser.add_argument("out_npz", help="输出序列文件 (.npz)")
    args = parser.parse_args()

    events, atom_paths, fs = load_sequence_json(args.src_json)

    print(len(events))

    save_sequence_binary(events, atom_paths, fs, args.out_npz)


if __name__ == "__main__":
    main()
