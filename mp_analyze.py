# mp_analyze.py
import argparse
import concurrent.futures
import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
from utils import (
    load_and_normalize_wav,
    preprocess_atom,
    save_sequence_json,
    deduplicate_events
)

# --------------------------- 辅助分块函数 ---------------------------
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


# --------------------------- 局部更新匹配追踪 (单块) ---------------------------
def localized_matching_pursuit_block(
    x_block,                # 块音频 (N,)
    atoms,                  # 原子列表 [tensor(L1), ...]
    atom_energies,          # 各原子能量列表
    fs,                     # 采样率
    improvement_threshold=1e-6,
    device='cuda'
):
    """
    对单个音频块运行基于互相关高速维护的匹配追踪。(已移除块内进度条，优化了张量更新)
    返回该块内的事件列表，time 为相对于块起始的时间（秒）。
    """
    K = len(atoms)
    N = x_block.shape[0]
    max_L = max(v.shape[0] for v in atoms)
    valid_len = N - max_L + 1
    if valid_len <= 0:
        return []

    # 填充原子到相同长度以进行批卷积
    padded_atoms = torch.zeros((K, max_L), device=device)
    atom_lengths = []
    for i, v in enumerate(atoms):
        L = v.shape[0]
        padded_atoms[i, :L] = v
        atom_lengths.append(L)

    kernels = padded_atoms.unsqueeze(1)  # (K, 1, max_L)

    # 初始残差、互相关
    r = x_block.clone()
    cross = F.conv1d(r.view(1, 1, -1), kernels).squeeze(0)  # (K, valid_len)

    events = []
    E_before = torch.dot(r, r).item()

    while True:
        # 1. 找最大值
        max_val, max_idx_2d = cross.view(-1).max(dim=0)
        if max_val.item() <= 0:
            break

        k = max_idx_2d // valid_len
        t = max_idx_2d % valid_len
        k, t = k.item(), t.item()
        max_val = max_val.item()

        # 2. 计算强度 (非负)
        a = max(0.0, max_val / atom_energies[k])
        if a == 0.0:
            break

        # 3. 记录事件（块内相对时间）
        events.append({
            "time": t / fs,
            "amplitude": a,
            "atom_index": k
        })

        # 4. 更新残差
        L = atom_lengths[k]
        atom = atoms[k]
        r[t:t+L] -= a * atom

        # 5. 局部更新互相关 (优化一：使用切片进行向量化赋值，替代原有的 for 循环)
        update_start = max(0, t - max_L + 1)
        update_end = min(valid_len, t + max_L)
        if update_start < update_end:
            r_seg_start = update_start
            r_seg_end = update_end + max_L - 1
            r_seg = r[r_seg_start:r_seg_end]
            
            cross_seg = F.conv1d(r_seg.view(1, 1, -1), kernels).squeeze(0)  # (K, seg_len)
            seg_len = cross_seg.shape[1]
            
            # 【优化一】直接切片写回，消除 GPU 与 CPU 间的 for 循环发射开销
            cross[:, update_start:update_start+seg_len] = cross_seg

        # 6. 检查能量改进
        E_after = torch.sum(r**2).item()
        improvement = (E_before - E_after) / E_before if E_before > 0 else 0
        E_before = E_after

        # 停止条件：改进极小
        if improvement < improvement_threshold:
            break

    return events


# --------------------------- 多线程包装器 ---------------------------
def process_block_wrapper(args_tuple):
    """
    包装器函数，供多线程使用。
    """
    i, block, block_start, atom_list, atom_energies, fs, threshold, device = args_tuple
    
    # 【优化二】如果使用 GPU，为每个线程分配独立的 CUDA 流，实现内核级并发
    if device.type == 'cuda':
        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream):
            blk_events = localized_matching_pursuit_block(
                block, atom_list, atom_energies, fs,
                improvement_threshold=threshold,
                device=device
            )
        stream.synchronize()  # 确保该流的计算在此线程结束前完成
    else:
        blk_events = localized_matching_pursuit_block(
            block, atom_list, atom_energies, fs,
            improvement_threshold=threshold,
            device=device
        )
        
    # 将相对时间转为绝对时间
    for ev in blk_events:
        ev["time"] = round(ev["time"] + block_start / fs, 8)
        
    return i, blk_events


# --------------------------- 主函数 ---------------------------
def main():
    parser = argparse.ArgumentParser(description="分块局部匹配追踪（闪电并行版）")
    parser.add_argument("src", help="源音频 WAV")
    parser.add_argument("atoms", nargs='+', help="原子音频文件列表")
    parser.add_argument("-o", "--output", default="lightning_seq.json", help="输出 JSON 路径")
    parser.add_argument("--block-sec", type=float, default=1.0, help="每块时长（秒），默认 1.0")
    parser.add_argument("--overlap-sec", type=float, default=None, help="块间重叠时长（秒）")
    parser.add_argument("--improvement-threshold", type=float, default=3e-5, help="能量相对改进阈值")
    parser.add_argument("--device", default="cuda", help="计算设备")
    parser.add_argument("--time-tol", type=float, default=0.0001, help="去重容差")
    # 新增控制并发数量的参数
    parser.add_argument("--workers", type=int, default=4, help="多线程并发数量（建议 4~8）")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # 1. 加载整段音频和原子
    x_np, fs = load_and_normalize_wav(args.src)
    x = torch.from_numpy(x_np).float().to(device)

    atom_list = []
    atom_energies = []
    for ap in args.atoms:
        v = preprocess_atom(ap, fs).to(device)
        atom_list.append(v)
        atom_energies.append(torch.dot(v, v).item())

    max_atom_len = max(v.shape[0] for v in atom_list)

    # 2. 确定重叠大小
    if args.overlap_sec is None:
        overlap_samples = max_atom_len
        print(f"自动设置重叠 = 最长原子时长 ({overlap_samples/fs:.3f}s)")
    else:
        overlap_samples = int(args.overlap_sec * fs)
        if overlap_samples < max_atom_len:
            overlap_samples = max_atom_len

    block_size = int(args.block_sec * fs)
    if block_size <= max_atom_len:
        raise ValueError("块长度必须大于最长原子时长")

    # 3. 分块
    blocks, starts = split_into_overlapping_blocks(x, block_size, overlap_samples, device)
    num_blocks = blocks.shape[0]
    print(f"音频总长 {x.shape[0]/fs:.2f}s，分为 {num_blocks} 块，块长 {args.block_sec}s，重叠 {overlap_samples/fs:.3f}s")

    # 4. 多线程处理所有块
    all_events = []
    tasks = [
        (i, blocks[i], starts[i].item(), atom_list, atom_energies, fs, args.improvement_threshold, device)
        for i in range(num_blocks)
    ]

    max_workers = min(args.workers, num_blocks)
    print(f"\n--- 开始多线程并行处理 (并发数: {max_workers}) ---")

    # 使用线程池并发执行
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(process_block_wrapper, task): task for task in tasks}
        
        try:
            # 使用 tqdm 提供干净清晰的总进度条
            with tqdm(total=num_blocks, desc="Processing Blocks", unit="block") as pbar:
                for future in concurrent.futures.as_completed(futures):
                    i, blk_events = future.result()
                    all_events.extend(blk_events)
                    pbar.update(1)
        except KeyboardInterrupt:
            # 优雅处理 Ctrl+C，保留目前已经算出的事件结果
            print("\n[!] 检测到手动中断(KeyboardInterrupt)！正在终止新任务，保留已完成数据...")
            executor.shutdown(wait=False, cancel_futures=True)

    print(f"\n所有块处理结束，合并前事件总数: {len(all_events)}")

    # 5. 去重：重叠区域内，同原子事件在容差内保留幅度最大者
    all_events = deduplicate_events(all_events, atom_specific=True, time_tol=args.time_tol)
    print(f"去重后事件总数: {len(all_events)}")

    # 6. 保存
    save_sequence_json(all_events, args.atoms, fs, args.output)
    print(f"结果已保存至 {args.output}")

if __name__ == "__main__":
    main()
