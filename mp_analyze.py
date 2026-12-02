# mp_analyze.py
import argparse
import concurrent.futures
import torch
import torch.nn.functional as F
from tqdm import tqdm
from utils import (
    load_and_normalize_wav,
    preprocess_atom,
    save_sequence_binary,
    deduplicate_events,
    split_into_overlapping_blocks
)


# --------------------------- 局部更新匹配追踪 (单块) ---------------------------
def localized_matching_pursuit_block(
    x_block,                
    atoms,                  
    atom_energies,          
    fs,                     
    threshold=1e-6,
    noise_floor=0.0,
    device='cuda',
    trace=False,
    trace_prefix="",
    status_bar=None,
):
    K = len(atoms)
    N = x_block.shape[0]
    max_L = max(v.shape[0] for v in atoms)
    valid_len = N - max_L + 1
    if valid_len <= 0:
        return []

    padded_atoms = torch.zeros((K, max_L), device=device)
    atom_lengths = []
    for i, v in enumerate(atoms):
        L = v.shape[0]
        padded_atoms[i, :L] = v
        atom_lengths.append(L)

    kernels = padded_atoms.unsqueeze(1) 

    r = x_block.clone()
    cross = F.conv1d(r.view(1, 1, -1), kernels).squeeze(0)

    events = []
    # 仅在最开始算一次初始能量（不在循环内）
    E_current = torch.sum(r**2).item()
    E0 = E_current
    denom = E0 + float(noise_floor)

    pbar = status_bar
    own_bar = False
    if trace and pbar is None:
        pbar = tqdm(total=None, desc="匹配追踪", unit=" 事件",
                    mininterval=0.2, leave=False)
        own_bar = True

    def show_status(total: int, improvement: float, ratio: float, note: str = "") -> None:
        if pbar is not None:
            pbar.set_postfix_str(
                f"{trace_prefix}原子={total} 改进={improvement:.2e} 残差={ratio:.2e}{note}"
            )

    if trace:
        show_status(0, 0.0, 1.0 if E0 > 0 else 0.0)

    while True:
        # --- 同步点 1：等待 GPU 找到最大值 ---
        max_val, max_idx_2d = cross.view(-1).max(dim=0)
        
        # 将结果拉回 CPU（不可避免，因为下一步要用来切片和计算）
        max_val_float = max_val.item()
        if max_val_float <= 0:
            if trace:
                show_status(len(events), 0.0,
                            E_current / E0 if E0 > 0 else 0.0, " 停止(残差为0)")
            break

        k_int = max_idx_2d.item() // valid_len
        t_int = max_idx_2d.item() % valid_len

        # 计算强度 (非负)
        a = max(0.0, max_val_float / atom_energies[k_int])
        if a == 0.0:
            if trace:
                show_status(len(events), 0.0,
                            E_current / E0 if E0 > 0 else 0.0, " 停止(幅度为0)")
            break

        # --- 魔法优化：消除同步点 2 ---
        # 根据匹配追踪的几何正交投影性质，能量的精确衰减量为 a * cross_max
        delta_E = a * max_val_float

        improvement = delta_E / denom if denom > 0 else 0.0
        # 停止条件：改进能量 / (原始残差能量 + 底噪) 小于阈值
        if denom <= 0 or improvement < threshold:
            if trace:
                show_status(len(events), improvement,
                            E_current / E0 if E0 > 0 else 0.0,
                            f" 停止(阈值={threshold:g})")
            break

        # 记录事件
        events.append({
            "time": t_int / fs,
            "amplitude": a,
            "atom_index": k_int
        })

        # 更新残差
        L = atom_lengths[k_int]
        r[t_int:t_int+L] -= a * atoms[k_int]

        # 局部更新互相关
        update_start = max(0, t_int - max_L + 1)
        update_end = min(valid_len, t_int + max_L)
        if update_start < update_end:
            r_seg_start = update_start
            r_seg_end = update_end + max_L - 1
            r_seg = r[r_seg_start:r_seg_end]
            
            cross_seg = F.conv1d(r_seg.view(1, 1, -1), kernels).squeeze(0)  
            cross[:, update_start:update_start+cross_seg.shape[1]] = cross_seg

        E_current -= delta_E  # 纯 CPU 标量更新，无任何 GPU 同步开销
        if E_current <= 0:
            if trace:
                show_status(len(events), improvement, 0.0, " 停止(能量耗尽)")
            break

        if trace:
            show_status(len(events), improvement,
                        E_current / E0 if E0 > 0 else 0.0)
        if own_bar:
            pbar.update(1)

    if own_bar:
        pbar.close()
    return events


# --------------------------- 多线程包装器 ---------------------------
def process_block_wrapper(args_tuple):
    """
    包装器函数，供多线程使用。
    """
    i, block, block_start, atom_list, atom_energies, fs, threshold, noise_floor, device, trace, status_bar = args_tuple

    # 【优化二】如果使用 GPU，为每个线程分配独立的 CUDA 流，实现内核级并发
    if device.type == 'cuda':
        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream):
            blk_events = localized_matching_pursuit_block(
                block, atom_list, atom_energies, fs,
                threshold=threshold,
                noise_floor=noise_floor,
                device=device,
                trace=trace,
                trace_prefix=f"[block {i}] ",
                status_bar=status_bar,
            )
        stream.synchronize()  # 确保该流的计算在此线程结束前完成
    else:
        blk_events = localized_matching_pursuit_block(
            block, atom_list, atom_energies, fs,
            threshold=threshold,
            noise_floor=noise_floor,
            device=device,
            trace=trace,
            trace_prefix=f"[block {i}] ",
            status_bar=status_bar,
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
    parser.add_argument("-o", "--output", default="lightning_seq.npz", help="输出 NPZ 路径")
    parser.add_argument("--block-sec", type=float, default=1.0, help="每块时长（秒），默认 1.0")
    parser.add_argument("--overlap-sec", type=float, default=None, help="块间重叠时长（秒）")
    parser.add_argument("--threshold", type=float, default=1e-4,
                        help="改进能量/(原始残差能量+底噪) 的阈值")
    parser.add_argument("--noise-floor", type=float, default=1e-4,
                        help="底噪常数，加到原始残差能量分母上，默认 1e-4")
    parser.add_argument("--device", default="cuda", help="计算设备")
    parser.add_argument("--time-tol", type=float, default=1e-6, help="去重容差")
    # 新增控制并发数量的参数
    parser.add_argument("--workers", type=int, default=4, help="多线程并发数量")
    parser.add_argument("--trace", action="store_true",
                        help="用 tqdm 状态栏显示当前块的原子总数 / 改进比例 / 残差")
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
        print(f"自动设置重叠 = 最长原子时长 ({overlap_samples / fs:.3f}s)")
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
    print(
        f"音频总长 {x.shape[0] / fs:.2f}s，分为 {num_blocks} 块，块长 {args.block_sec}s，重叠 {overlap_samples / fs:.3f}s")

    # 4. 多线程处理所有块
    all_events = []
    max_workers = int(min(args.workers, num_blocks))
    if args.trace and max_workers > 1:
        print("[!] --trace 只支持单 worker，已强制 --workers 1")
        max_workers = 1
    print(f"\n--- 开始多线程并行处理 (并发数: {max_workers}) ---")

    pbar = tqdm(total=num_blocks, desc="Processing Blocks", unit="block")
    tasks = [
        (i, blocks[i], starts[i].item(), atom_list, atom_energies, fs,
         args.threshold, args.noise_floor, device,
         args.trace, pbar if args.trace else None)
        for i in range(num_blocks)
    ]

    try:
        # 使用线程池并发执行
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(process_block_wrapper, task): task for task in tasks}
            try:
                for future in concurrent.futures.as_completed(futures):
                    i, blk_events = future.result()
                    all_events.extend(blk_events)
                    pbar.update(1)
            except KeyboardInterrupt:
                # 优雅处理 Ctrl+C，保留目前已经算出的事件结果
                print("\n[!] 检测到手动中断(KeyboardInterrupt)！正在终止新任务，保留已完成数据...")
                executor.shutdown(wait=False, cancel_futures=True)
    finally:
        pbar.close()

    print(f"\n所有块处理结束，合并前事件总数: {len(all_events)}")

    # 5. 去重：重叠区域内，同原子事件在容差内保留幅度最大者
    all_events = deduplicate_events(all_events, atom_specific=True, time_tol=args.time_tol)
    print(f"去重后事件总数: {len(all_events)}")

    # 6. 保存
    save_sequence_binary(all_events, args.atoms, fs, args.output)
    print(f"结果已保存至 {args.output}")


if __name__ == "__main__":
    main()
