# 3DGS Hybrid Lab：SLAM × 前馈 3DGS（Colab Pro 版）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/legndy/3dgs-hybrid-lab/blob/main/notebooks/01_hybrid_vggt_vs_gt_gsplat_colab.ipynb)

面向有 **SLAM + SplatAD（static/actor + MCMC）** 经验的工程师，用 **Google Colab Pro (L4 24GB / A100 40GB)** 在开源自动驾驶数据 **nuScenes `v1.0-mini`** 上跑通 2026 年主流的 **「前馈初始化 + 极速微调 Hybrid」** 对比实验，并沉淀可量化的面试作品集。

## 实验架构

```mermaid
flowchart LR
    D["nuScenes v1.0-mini\n(scene-0061)"] --> P["prepare_nuscenes_colmap.py\n中心化 + 剔除动态 LiDAR"]
    P --> A["Track A: Per-Scene 基线\nGT 位姿 + 静态 LiDAR\ngsplat MCMC 15k 步"]
    P --> V["VGGT 前馈推理\ndemo_colmap.py"]
    V --> E["eval_pose_and_lateral_shift.py\nSim(3) ATE / RPE + BEV 图"]
    V --> B["Track B: 2026 Hybrid\nVGGT 初始化 + 2k 步 TTO\n+ --pose_opt"]
    P --> C["Track C: 位姿噪声消融\n--pose_noise 0.05\n开/关 --pose_opt"]
    A --> S["横向变道压测\n-1.5m / 0 / +1.5m / +3.0m"]
    B --> S
    P --> M["MCMC 预算诊断\nStatic vs Actor 失衡分析"]
```

## 目录结构

| 路径 | 用途 |
| :--- | :--- |
| [scripts/colmap_io.py](scripts/colmap_io.py) | 纯 Python (`struct` + `numpy`) COLMAP 二进制/文本读写与四元数转换 |
| [scripts/prepare_nuscenes_colmap.py](scripts/prepare_nuscenes_colmap.py) | 将 nuScenes 转为 COLMAP GT 数据集（剔除动态 3D 框内 LiDAR）并导出 `gt_poses.json` / `actor_metadata.json` |
| [scripts/eval_pose_and_lateral_shift.py](scripts/eval_pose_and_lateral_shift.py) | 三合一诊断工具：`pose` (Sim(3) ATE/RPE + BEV 图)、`mcmc_budget` (Static/Actor 预算规划)、`lateral_shift` (变道外推压测) |
| [notebooks/01_hybrid_vggt_vs_gt_gsplat_colab.ipynb](notebooks/01_hybrid_vggt_vs_gt_gsplat_colab.ipynb) | 开箱即用的 Google Colab Pro 实验 Notebook |
| [docs/splatad_mcmc_interview_playbook.md](docs/splatad_mcmc_interview_playbook.md) | SplatAD MCMC 预算分配、Hybrid 范式对比与 SLAM×3DGS 面试沉淀手册 |
| [tests/test_pipeline_core.py](tests/test_pipeline_core.py) | 本地单元测试（无需 GPU 或 nuScenes 数据） |

## 30 天高杠杆执行路线

1. **Week 1（摸透前馈边界）**：在 Colab 上跑通 [01_hybrid_vggt_vs_gt_gsplat_colab.ipynb](notebooks/01_hybrid_vggt_vs_gt_gsplat_colab.ipynb)，拿到 `VGGT` 推理耗时、Sim(3) ATE/RPE 与 BEV 轨迹图。
2. **Week 2（完成 Hybrid 对照 & 变道外推压测）**：对比 Exp A（15k 步基线）、Exp B（VGGT 初始化 + 2k 步 TTO + `pose_opt`）、Exp C（位姿噪声消融），输出 `PSNR / SSIM / LPIPS / 耗时` 与 `lane_shift_compare.png`。
3. **Week 3（升级多相机或深挖单点）**：把 Notebook 第 4 节切换为 3 相机环视 rig（`CAM_FRONT / FRONT_LEFT / FRONT_RIGHT`），或尝试在 `gsplat` 中加入 LiDAR 深度约束与权重退火对比。
4. **Week 4（面试内化）**：对照 [splatad_mcmc_interview_playbook.md](docs/splatad_mcmc_interview_playbook.md) 梳理你在公司 SplatAD 遇到的 3~5 个真实工程问题，整理成“现象 → 根因 → 方案 → 消融指标”卡片与 GitHub 报告。

## 使用说明

### 1. 本地验证（Windows，无 GPU 需求）

```powershell
python -m py_compile scripts\colmap_io.py scripts\prepare_nuscenes_colmap.py scripts\eval_pose_and_lateral_shift.py tests\test_pipeline_core.py
python -m unittest discover -s tests -v
```

### 2. 一键打开 Google Colab 运行（零手动上传 + 两阶段省额度）

1. 直接点击上方 **Open In Colab** 徽章，或打开：
   `https://colab.research.google.com/github/legndy/3dgs-hybrid-lab/blob/main/notebooks/01_hybrid_vggt_vs_gt_gsplat_colab.ipynb`
2. 第 1 节会**自动从 GitHub `git clone / git pull` 最新 `scripts/`**，无需往网盘手动上传脚本；本地改完代码 `git push` 后，在 Colab 重跑第 1 节即可同步！
3. **阶段 1（免费 CPU 运行时）**：运行第 1、2A、3、4 节，在云端直接下载/挂载 Google Drive 数据并完成 COLMAP 转换与 MCMC 预算诊断，结果持久化到 `MyDrive/3dgs_hybrid_lab/prepared/scene-0061/`（**零 GPU 消耗**）。若网盘已有 nuScenes，可在第 3 节设置 `EXISTING_DRIVE_NUSCENES` 直接复用。
4. **阶段 2（切换 L4 GPU 运行时）**：切到 **GPU → L4 (24GB)**，重跑第 1 节与第 2B 节，然后**直接跳到第 5~7 节**运行 VGGT 与 `gsplat` 实验。

### Colab Pro 省额度建议
- **下载、解压、数据转换永远放在免费 CPU 运行时**，切 GPU 后直接跑模型。
- 优先用 **L4** 跑通单目 20 帧基线（整套约 10~15 分钟）；跑 3 相机大分辨率时再切 A100。
- 跑完或中断调试超过 5 分钟，立即手动点击 **「代码执行程序 → 断开连接并删除运行时」**。
- 如果 `wget` 下载 nuScenes `v1.0-mini.tgz` 受限，可先在本地浏览器登录官网下载后手动传到 `/content/drive/MyDrive/3dgs_hybrid_lab/data/v1.0-mini.tgz`。
