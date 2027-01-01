# AutoVideo 项目归档与恢复指南

> **归档时间**：2027-01-01（PST 07:10）  
> **当前状态**：已暂停运行并完成全面归档。本机后台任务 **0 个**、残留进程 **0 个**；GCP **零变更、零创建实例**。  
> **请您手动确认**：由于远端环境无法替您操作个人 Google Colab 网页，请花 5 秒打开 Colab，在顶部菜单点击 **代码执行程序 → 管理会话 → 终止（Terminate）**，确保 L4 / A100 计算单元彻底释放不再计费。

---

## 1. 代码仓库（GitHub）

- 仓库：`https://github.com/dicky98/autovideo`（`main` 分支）
- 协议：Apache 2.0（模型权重均为阿里巴巴通义实验室开源 **Wan 2.2**，不含任何受限或以色列厂商依赖）
- 主要模块：
  - `src/autovideo/app.py` / `task_manager.py` / `static/`：FastAPI 异步单卡视频生成服务、SSE 实时进度推送与暗房风 Studio Web UI
  - `src/autovideo/engine.py`：`Wan22Engine` 全卡型兼容（**H100-80GB** `model_cpu_offload` / **A100-40GB** `group_offload` 块级流式卸载 / **L4-24GB** `Wan2.2-TI2V-5B` 原生 720P@24fps）+ CPU `MockVideoEngine`
  - `src/autovideo/storyboard.py` & `scripts/parse_storyboard.py`：兼容三种排版（故事 1–4 / 5–8 / 9–12）的分镜 Markdown 解析器与合规负面提示词构造
  - `src/autovideo/story_renderer.py` & `scripts/render_story.py`：9:16 竖屏逐镜生成、`edge-tts` 配音、时长适配、断线续渲与 `Noto Sans CJK SC` 大号黑边白字 ASS/SRT 字幕烧录
  - `scripts/prepare_story_assets.py`：批量中文配音、完整试听 MP3、ASS/SRT 字幕预生成及 Google Drive 幂等上传脚本
  - `scripts/sync_hf_to_gdrive.py` & `scripts/pull_models_from_gdrive.py`：HF ↔ Google Drive 去重同步与 H100/GPU 本地拉取脚本
  - `tests/test_autovideo.py`：**11/11 用例通过**（含 `--tts-rate -12%` 参数解析回归测试）

---

## 2. Google Drive 归档目录结构（私有）

根目录 **`autovideo/`**：`https://drive.google.com/drive/folders/1PCcu-gwGM6KR9Tf2jS26MwfDXro26TEL`

| 路径 | Folder / File ID | 说明 |
|---|---|---|
| `drive_manifest.json` | `1aKstxr8eRlzybht_KbSqi9_3PouCy76n` | 全部 99 个权重文件的精确大小、SHA256 与 Drive ID 清单（保留在根目录供脚本直接读取） |
| `models/` | `1WbWmIk1YZ77m5USgYbRp4MmRPHrcMaS5` | `Wan2.2-T2V-A14B-Diffusers` 已同步 **26/49 文件（19.71 GiB）**，含共享 `text_encoder` (10.58 GiB)、`vae` (0.47 GiB)、`tokenizer`、`assets`；`I2V` 0/50 |
| `renders/` | `1P-mWs-3ZbTfB7FrEIDmAgF9A7UfpRIeX` | 故事 1–4 × (`60s`, `3min`) 共 **8 个资产包 / 103 段中文慢速配音 MP3 + 8 条完整试听 MP3 + 16 份 ASS/SRT 字幕 + 8 份清单** + `pregenerated_summary.json` |
| `notebooks/` | `10CQbgkzx8H8jNiy8axjWmT-ulVAGE-iD` | 归档 3 个 Colab Notebook（原 File ID 与打开链接完全不变）：`colab_h100_wan22_t2v.ipynb`、`colab_l4_wan22_ti2v5b.ipynb`、`sync_wan22_to_gdrive.ipynb` |
| `storyboards/` | `1D_b98f_ZPIAuhEYWD5Ob9tRI9cG8ehAj` | `batch2_buddhist_stories.md`（故事 1–4 完整版，已清理统一为 Wan 2.2）与 `batch2_parsed.json` |
| `archive/` | `1cz3HujnjGUXXbMChX1c6MhGM0Cgp3XMO` | `ARCHIVE.md` 归档文档副本 + `story_01_60s_mock_preview.mp4`（故事 1《贝叶经》60 秒版端到端 Mock 配音与大字幕排版预览片，368×640，80.44s） |

### 已归档的 Colab Notebook 原链接（移动后仍直接有效）
- **Colab L4 (24GB, TI2V-5B)**：`https://colab.research.google.com/drive/1RlgG1nugVlXCUaMcTUXK8GDafkH-K5_v`
- **Colab H100 / A100-40GB (T2V-A14B)**：`https://colab.research.google.com/drive/1uu_pRbEyTJx1sQ_NiPf4YAvL2u_aBCXh`
- **Colab 权重内网同步**：`https://colab.research.google.com/drive/15Hi1qtQ6bzDRbf1mbi77PyiNLBxWLyLO`

---

## 3. 已预生成的配音与字幕资产（`renders/`）

参数：`edge-tts` `zh-CN-YunxiNeural`，语速 `-12%`，句间留 `0.35s` 气口。

| 故事 | 版本 | 镜数 | 总时长 | TTS 段落 |
|---|---|---:|---:|---:|
| 01 · 一片叶子上的书：贝叶经与“绿叶信” | `60s` / `3min` | 11 / 16 | 80.30s / 215.47s | 11/11 · 16/16 |
| 02 · 泼水节的来历：七位姑娘的传说 | `60s` / `3min` | 11 / 16 | 79.25s / 174.84s | 11/11 · 16/16 |
| 03 · 景真八角亭：一顶帽子变成的建筑 | `60s` / `3min` | 9 / 14 | 74.30s / 152.90s | 9/9 · 14/14 |
| 04 · 两颗佛牙，两座城市 | `60s` / `3min` | 11 / 15 | 87.46s / 168.36s | 11/11 · 15/15 |

---

## 4. 后续恢复指南（任意独立 GPU 云主机 / 本地工作站）

当您之后准备好在稳定 GPU（如 RunPod / Lambda / Vast.ai / 本地 RTX 4090 / A100 / H100 / L4）上继续生成时，只需：

```bash
# 1. 克隆仓库并安装环境
git clone https://github.com/dicky98/autovideo.git
cd autovideo
pip install -e ".[gpu]"

# 2. 若需从 Google Drive 复用已同步权重（以 rclone 为例）
python3 scripts/pull_models_from_gdrive.py --method rclone --rclone-remote gdrive

# 3a. L4 / RTX 4090 (24GB) 跑 Wan 2.2 TI2V-5B（704x1280 @ 24fps）
python3 scripts/render_story.py \
  --model-variant ti2v-5b --story 1 --variant 60s --engine wan22 \
  --models-dir models --output-dir outputs/stories

# 3b. A100-40GB / H100-80GB 跑 Wan 2.2 T2V-A14B（自动按显存选 group_offload 或 model_cpu_offload）
python3 scripts/render_story.py \
  --model-variant t2v-a14b --story 1 --variant 60s --engine wan22 \
  --models-dir models --output-dir outputs/stories
```

- 将 Drive `renders/story_XX_<variant>/tts/` 复制到对应 `--output-dir/story_XX_<variant>/tts/` 即可直接复用已有配音，无需重新合成。
- **待办（故事 5–12）**：此前会话摘要压缩截断了故事 5–12 原文，后续只需将 Part 2（5–8）与 Part 3（9–12）追加至 `storyboards/batch2_buddhist_stories.md` 并重新运行 `scripts/parse_storyboard.py` 与 `scripts/prepare_story_assets.py --stories 5-12 --upload-drive` 即可。
- **合规提醒**：发布成片时请在平台勾选 **「AI 生成内容」** 声明；画面排除可读文字与佛像特写，人物以背影/剪影为主，传说保留“相传/传说”表述。
