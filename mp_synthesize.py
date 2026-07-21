# mp_synthesize.py
import torch
import sys
from scipy.io import wavfile
import numpy as np
from utils import (
    load_sequence_json,
    preprocess_atom,
)

def main(seq_json, out_wav, device="cuda"):
    events, atom_paths, fs = load_sequence_json(seq_json)

    # 预处理所有原子（与分析完全一致的流程）
    atom_tensors = []
    for ap in atom_paths:
        v = preprocess_atom(ap, fs).to(device)
        atom_tensors.append(v)

    # 计算输出总长度
    last_t = max(ev["time"] for ev in events) if events else 0
    max_atom_len = max(len(v) for v in atom_tensors) if atom_tensors else 0
    out_len = int(last_t * fs) + max_atom_len + 1000  # 留一点余量
    y = torch.zeros(out_len, dtype=torch.float32, device=device)

    # 叠加粒子
    for ev in events:
        t = ev["time"]
        amp = float(ev["amplitude"])
        idx_atom = ev.get("atom_index", 0)
        if idx_atom >= len(atom_tensors):
            continue
        v = atom_tensors[idx_atom]
        L = len(v)
        idx = int(round(t * fs))
        end_idx = min(idx + L, out_len)
        length = end_idx - idx
        if length > 0:
            y[idx:end_idx] += amp * v[:length]

    # 防止削波
    max_abs = torch.max(torch.abs(y)).item()
    if max_abs > 1.0:
        y = y / max_abs

    # 输出 WAV
    y_np = y.cpu().numpy().astype(np.float32)
    wavfile.write(out_wav, fs, y_np)
    print(f"合成完成：{out_wav}（采样率 {fs} Hz，{len(events)} 个事件）")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("用法: python mp_synthesize.py 序列.json 输出.wav")
        sys.exit(1)
    seq_json = sys.argv[1]
    out_wav = sys.argv[2]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    main(seq_json, out_wav, device)