# mp_synthesize.py
import argparse
import torch
import torch.nn.functional as F
from scipy.io import wavfile
import numpy as np
from utils import preprocess_atom, load_sequence_binary


def main():
    parser = argparse.ArgumentParser(description="高效（向量化）匹配追踪音频合成器")
    parser.add_argument("src_npz", help="分析生成的序列文件 (.npz)")
    parser.add_argument("out_wav", help="输出合成音频 WAV 路径")
    parser.add_argument("--device", default="cuda", help="计算设备")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # 1. 载入二进制数据
    times_np, amps_np, indices_np, atom_paths, fs = load_sequence_binary(args.src_npz)
    num_events = len(times_np)

    # 2. 预处理原子
    atom_tensors = []
    for ap in atom_paths:
        v = preprocess_atom(ap, fs).to(device)
        atom_tensors.append(v)

    if num_events == 0 or not atom_tensors:
        print("未检测到有效事件或原子，合成空音频。")
        empty_y = np.zeros(fs, dtype=np.float32)
        wavfile.write(args.out_wav, fs, empty_y)
        return

    # 3. 将事件数据转为当前设备的 PyTorch 张量
    times = torch.from_numpy(times_np).to(device)
    amps = torch.from_numpy(amps_np).to(device)
    atom_indices = torch.from_numpy(indices_np).to(device)

    # 计算输出基础长度
    sample_indices = torch.round(times * fs).long()
    max_atom_len = max(len(v) for v in atom_tensors)
    base_out_len = int(sample_indices.max().item()) + max_atom_len

    # 分配全局累加器（额外增加长度以容纳转置卷积边缘）
    y = torch.zeros(base_out_len + max_atom_len, dtype=torch.float32, device=device)

    # 4. 【核心优化】按原子类别进行一维转置卷积累加（Overlap-Add 向量化）
    # 循环次数等于原子个数（通常为 2~25 次），不再是 76 万次
    for k, v in enumerate(atom_tensors):
        mask = (atom_indices == k)
        if not mask.any():
            continue
        print(f"处理原子 {k}，事件数: {mask.sum().item()}")
        
        idxs_k = sample_indices[mask]
        amps_k = amps[mask]

        # 限制索引边界
        idxs_k = torch.clamp(idxs_k, 0, base_out_len - 1)

        # 在 GPU 上构建该原子的冲激序列
        impulse_train = torch.zeros(base_out_len, dtype=torch.float32, device=device)

        # 使用 index_put_ 并启用 accumulate=True 叠加同一采样点上的多个原子
        impulse_train.index_put_((idxs_k,), amps_k, accumulate=True)

        # 将冲激序列与原子波形进行一维转置卷积
        # x 形状: (batch=1, channel=1, length=base_out_len)
        # weight 形状: (in_channel=1, out_channel=1, kernel_size=L)
        x = impulse_train.view(1, 1, -1)
        weight = v.view(1, 1, -1)

        # 快速计算重叠累加
        y_k = F.conv_transpose1d(x, weight).squeeze()  # 长度为 base_out_len + len(v) - 1

        # 累加到全局输出
        y[:y_k.shape[0]] += y_k

    # 5. 防止削波（归一化）
    max_abs = torch.max(torch.abs(y)).item()
    if max_abs > 1.0:
        y = y / max_abs

    # 6. 导出 WAV
    y_np = y.cpu().numpy().astype(np.float32)
    wavfile.write(args.out_wav, fs, y_np)
    print(f"合成完成：{args.out_wav}（采样率 {fs} Hz，已处理 {num_events} 个事件）")


if __name__ == "__main__":
    main()
