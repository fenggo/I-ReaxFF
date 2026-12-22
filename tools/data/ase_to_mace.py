#!/usr/bin/env python
"""
ase_to_mace.py — 将 ASE trajectory (.traj) 转换为 MACE 训练用的 extended XYZ 格式。

用法：
    cd 到包含 .traj 文件的目录，然后：
    ./ase_to_mace.py --t='cf11 bt22 btna'          # 只转换这几个前缀的 .traj
    ./ase_to_mace.py --t='cf11 bt22' --o=mace.xyz  # 指定输出文件
    ./ase_to_mace.py                               # 转换当前目录所有 .traj

输出格式：ASE extended XYZ（MACE 默认读取的 extxyz）
  - 每帧第一行：原子数
  - 第二行：Lattice / Properties / REF_energy / config_type / REF_stress / pbc
  - 后续行：species pos_x pos_y pos_z REF_fx REF_fy REF_fz
  - 单位：能量 eV，力 eV/Å，应力 eV/Å^3（ASE get_stress() 的 6 分量 Voigt 顺序）

说明：
  - 能量写入 atoms.info['REF_energy']，力写入 atoms.arrays['REF_forces']，
    这正是 MACE 的默认 energy_key/forces_key（见 mace/tools/default_keys.py）。
  - config_type 默认取 traj 文件名（去掉 .traj），便于 MACE 的 --config_type_weights 分组加权。
  - 应力只在帧中实际存在时写入，否则省略（MACE 会按无应力处理）。
  - 每帧结束时打印含应力的帧数；用 --skip-no-stress 可跳过无应力的帧。
"""

import sys
import argparse
import os

import numpy as np
from ase.io import write
from ase.io.trajectory import Trajectory

# 一次写入磁盘的帧数，避免一次性把整个数据集读进内存
BATCH_SIZE = 500


def to_mace_atoms(atoms, config_type, energy_key, forces_key, stress_key,
                  write_stress=True):
    """把一帧 ASE Atoms 转成带 MACE 关键字的副本。"""
    out = atoms.copy()  # 不修改 Trajectory 中的原始帧

    # 能量（标量）
    try:
        energy = atoms.get_potential_energy()
    except Exception as exc:
        raise RuntimeError(f"无法读取能量: {exc}")
    out.info[energy_key] = float(energy)
    out.info["config_type"] = config_type

    # 力（N x 3）
    try:
        forces = atoms.get_forces()
    except Exception:
        forces = None
    if forces is not None:
        out.arrays[forces_key] = np.asarray(forces, dtype=float)

    # 应力（6 分量 Voigt），仅在存在且未被禁用时写入
    if write_stress and stress_key:
        try:
            stress = atoms.get_stress()
        except Exception:
            stress = None
        if stress is not None:
            out.info[stress_key] = np.asarray(stress, dtype=float)

    return out


def main():
    parser = argparse.ArgumentParser(
        description="将 ASE .traj 转换为 MACE 训练用的 extended XYZ"
    )
    parser.add_argument(
        "--t", default="", type=str,
        help="trajectory 文件名前缀过滤，多个前缀用空格分隔并用引号包裹，如 --t='cf11 bt22'"
    )
    parser.add_argument(
        "--o", default="train_mace.xyz", type=str,
        help="输出文件名 (默认: train_mace.xyz)"
    )
    parser.add_argument(
        "--config-type", default="auto", type=str,
        help="config_type 来源: auto(从文件名提取，默认), traj(保留 .traj 后缀), 或直接指定字符串"
    )
    parser.add_argument(
        "--energy-key", default="REF_energy", type=str,
        help="能量关键字 (默认: REF_energy，MACE 默认值)"
    )
    parser.add_argument(
        "--forces-key", default="REF_forces", type=str,
        help="力关键字 (默认: REF_forces，MACE 默认值)"
    )
    parser.add_argument(
        "--stress-key", default="REF_stress", type=str,
        help="应力关键字 (默认: REF_stress，MACE 默认值)"
    )
    parser.add_argument(
        "--no-stress", action="store_true",
        help="不写入应力，即使帧中包含应力"
    )
    parser.add_argument(
        "--skip-no-force", action="store_true",
        help="跳过没有力数据的帧 (默认: 保留，只写能量)"
    )
    parser.add_argument(
        "--skip-no-stress", action="store_true",
        help="跳过没有应力数据的帧 (默认: 保留，只写能量和力)"
    )
    parser.add_argument(
        "--max-frames", default=0, type=int,
        help="每个 traj 最多转换的帧数，0 表示全部 (默认: 0)"
    )
    args = parser.parse_args(sys.argv[1:])

    cdir = os.getcwd()
    files = os.listdir(cdir)

    # 筛选 .traj 文件（与 ase_to_mtp.py / ase_to_gap.py 一致）
    if args.t:
        prefixes = args.t.split()
        trajs = []
        for prefix in prefixes:
            for fil in files:
                if fil.startswith(prefix) and fil.endswith(".traj"):
                    if fil not in trajs:
                        trajs.append(fil)
    else:
        trajs = sorted(f for f in files if f.endswith(".traj"))

    if not trajs:
        print(f"错误: 当前目录 {cdir} 中没有找到匹配的 .traj 文件")
        if args.t:
            print(f"  过滤前缀: {args.t}")
        sys.exit(1)

    print(f"找到 {len(trajs)} 个 trajectory 文件:")
    for t in trajs:
        print(f"  - {t}")
    print(f"输出文件: {args.o}")
    print()

    total_frames = 0
    total_stress = 0
    skipped = 0
    batch = []

    # 先清空输出文件
    open(args.o, "w").close()

    for traj_name in trajs:
        images = Trajectory(traj_name)
        n_frames = 0
        n_stress = 0
        n_skip = 0

        if args.config_type == "auto":
            config_type = traj_name[:-5]  # 去掉 .traj
        elif args.config_type == "traj":
            config_type = traj_name
        else:
            config_type = args.config_type

        for atoms in images:
            if args.max_frames and n_frames >= args.max_frames:
                break

            try:
                forces = atoms.get_forces()
            except Exception:
                forces = None
            if args.skip_no_force and forces is None:
                n_skip += 1
                continue

            try:
                mace_atoms = to_mace_atoms(
                    atoms, config_type,
                    args.energy_key, args.forces_key, args.stress_key,
                    write_stress=not args.no_stress,
                )
            except RuntimeError as exc:
                print(f"警告: 跳过 {traj_name} 的一帧（{exc}）")
                n_skip += 1
                continue

            if args.skip_no_stress and args.stress_key not in mace_atoms.info:
                n_skip += 1
                continue

            batch.append(mace_atoms)
            n_frames += 1
            total_frames += 1
            if args.stress_key in mace_atoms.info:
                n_stress += 1
                total_stress += 1

            if len(batch) >= BATCH_SIZE:
                write(args.o, batch, format="extxyz", append=True)
                batch.clear()

        skipped += n_skip
        print(f"处理: {traj_name} {n_frames} 帧（含应力 {n_stress} 帧）" +
              (f"，跳过 {n_skip} 帧" if n_skip else ""))

    if batch:
        write(args.o, batch, format="extxyz", append=True)

    print(f"\n完成: 共写入 {total_frames} 帧到 {args.o}（含应力 {total_stress} 帧）")
    if skipped:
        print(f"  跳过了 {skipped} 帧")


if __name__ == "__main__":
    main()
