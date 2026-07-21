# utils.py
import numpy as np
import torch
from scipy.io import wavfile
from scipy.signal import resample
import json

def trim_silence(sig, threshold=0.01):
    """去除首尾低幅度部分，保留有效声音段（numpy）"""
    abs_sig = np.abs(sig)
    if np.max(abs_sig) < 1e-8:
        return sig
    valid = np.where(abs_sig > threshold * np.max(abs_sig))[0]
    if len(valid) == 0:
        return sig
    start, end = valid[0], valid[-1]
    return sig[start:end+1]

def load_and_normalize_wav(file_path, target_sr=None):
    """
    读取 WAV 文件，转为单声道、float64，并做峰值归一化。
    返回音频数组（未静音裁剪）与原始采样率。
    """
    sr, data = wavfile.read(file_path)
    if data.ndim > 1:
        data = data.mean(axis=1)      # 平均成单声道
    data = data.astype(np.float64)
    data /= np.max(np.abs(data))      # 峰值归一化到 [-1, 1]

    if target_sr is not None and sr != target_sr:
        num = int(len(data) * target_sr / sr)
        data = resample(data, num)
        sr = target_sr

    return data, sr

def preprocess_atom(file_path, fs):
    """
    加载原子音频，预处理为与分析/合成一致的张量。
    步骤：读取 -> 单声道 -> 去静音 -> 峰值归一化 -> 重采样到目标采样率 -> 返回 torch 张量（float32）
    """
    data, sr = load_and_normalize_wav(file_path, target_sr=None)
    data = trim_silence(data)
    # 此时 data 可能是 float64，进行归一化（已经做过峰值归一化，去静音后重新归一化以保持峰值=1）
    max_val = np.max(np.abs(data))
    if max_val > 0:
        data = data / max_val
    # 重采样到目标采样率
    if sr != fs:
        num = int(len(data) * fs / sr)
        data = resample(data, num)
    return torch.from_numpy(data).float()

def save_sequence_json(events, atom_files, fs, output_path):
    """保存分析结果到 JSON"""
    result = {
        "sample_rate": int(fs),
        "atoms": atom_files,          # 原子文件路径列表
        "events": events
    }
    with open(output_path, 'w') as f:
        json.dump(result, f, indent=2)

def load_sequence_json(json_path):
    """加载序列，返回 (events, atoms, fs)"""
    with open(json_path, 'r') as f:
        data = json.load(f)
    events = data["events"]
    atoms = data["atoms"]
    fs = int(data["sample_rate"])
    return events, atoms, fs

# utils.py （添加）

def make_overlapping_blocks(signal, block_size, overlap, fs):
    hop = block_size - overlap
    blocks = []
    starts = []
    start = 0
    while start < len(signal):
        end = min(start + block_size, len(signal))
        # 截取有效部分
        chunk = signal[start:end]
        # 不足 block_size 则补零
        if len(chunk) < block_size:
            pad = torch.zeros(block_size - len(chunk), dtype=signal.dtype, device=signal.device)
            chunk = torch.cat([chunk, pad])
        blocks.append(chunk)
        starts.append(start)
        if end == len(signal):
            break   # 已经到达末尾
        start += hop
    
    if not blocks:   # 处理完全空信号（极端情况）
        padded = torch.zeros(block_size, dtype=signal.dtype, device=signal.device)
        return padded.unsqueeze(0), torch.tensor([0])
    
    return torch.stack(blocks), torch.tensor(starts)

def deduplicate_events(events, atom_specific=True, time_tol=0.0001):
    """
    合并重叠区域检测到的重复事件。
    events: list of dict with 'time', 'amplitude', 'atom_index'
    atom_specific: True 表示同 atom_index 才视为重复
    time_tol: 时间容差（秒），默认 5 ms
    """
    if not events:
        return events
    # 按时间排序
    sorted_events = sorted(events, key=lambda e: e['time'])
    merged = []
    for ev in sorted_events:
        if not merged:
            merged.append(ev)
        else:
            last = merged[-1]
            if ev['time'] - last['time'] <= time_tol and (not atom_specific or ev['atom_index'] == last['atom_index']):
                # 保留幅度更大的
                if ev['amplitude'] > last['amplitude']:
                    merged[-1] = ev
            else:
                merged.append(ev)
    return merged