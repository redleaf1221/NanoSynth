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

def load_sequence_json(input_path):
    """从 JSON 文件加载分析结果"""
    with open(input_path, 'r') as f:
        data = json.load(f)
    fs = int(data['sample_rate'])
    atom_files = data['atoms']
    events = data['events']
    return events, atom_files, fs

def save_sequence_binary(events, atom_paths, fs, output_path):
    """
    将事件序列以压缩的 NumPy 二进制格式 (.npz) 保存
    """
    # 1. 转换为紧凑的一维 numpy 数组
    times = np.array([ev['time'] for ev in events], dtype=np.float32)
    amplitudes = np.array([ev['amplitude'] for ev in events], dtype=np.float32)
    atom_indices = np.array([ev['atom_index'] for ev in events], dtype=np.int32)
    
    # 2. 准备元数据（元数据保存为 numpy 支持的类型）
    meta_atoms = np.array(atom_paths)
    meta_fs = np.array(fs, dtype=np.int32)
    
    # 3. 压缩打包保存
    # 后缀建议使用 .npz
    if not output_path.endswith('.npz'):
        output_path = output_path.rsplit('.', 1)[0] + '.npz'
        
    np.savez_compressed(
        output_path,
        times=times,
        amplitudes=amplitudes,
        atom_indices=atom_indices,
        atoms=meta_atoms,
        fs=meta_fs
    )

def load_sequence_binary(input_path):
    data = np.load(input_path, allow_pickle=True)
    times = data['times']
    amplitudes = data['amplitudes']
    atom_indices = data['atom_indices']
    atom_paths = data['atoms'].tolist()
    fs = int(data['fs'])
    return times, amplitudes, atom_indices, atom_paths, fs

def split_into_overlapping_blocks(signal, block_size, overlap, device='cuda'):
    """
    将一维张量 signal 切成长度为 block_size 的块，相邻块重叠 overlap 个采样点。
    """
    hop = block_size - overlap
    N = signal.shape[0]
    starts = list(range(0, N, hop))
    blocks = []
    for s in starts:
        end = s + block_size
        if end <= N:
            blocks.append(signal[s:end])
        else:
            # 最后一块不足，补零
            chunk = signal[s:N]
            pad_len = block_size - chunk.shape[0]
            padded = torch.cat([chunk, torch.zeros(pad_len, device=device)])
            blocks.append(padded)
        if end >= N:
            break
    if not blocks:
        blocks = [torch.zeros(block_size, device=device)]
    return torch.stack(blocks), torch.tensor(starts, device=device)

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