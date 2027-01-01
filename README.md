# AutoVideo — Wan 2.2 A14B 视频生成服务（NVIDIA H100 版）

基于阿里巴巴通义实验室开源旗舰 **Wan 2.2 A14B MoE**（Apache 2.0 协议）构建的生产级文生视频（T2V）与图生视频（I2V）异步推理服务。内置 **FastAPI REST API + SSE 实时去噪进度推送 + 暗房风可视化 Web 工作室 + Google Drive 高速模型拉取与 H100 自动化验证套件**。

## 核心特性

- **双旗舰模型（Apache 2.0，完全开源免门禁）**：
  - `Wan-AI/Wan2.2-T2V-A14B-Diffusers`（49 个文件，约 117.53 GB）：27B 总参 / 14B 激活的双专家 MoE 文生视频模型，支持 480P / 720P。
  - `Wan-AI/Wan2.2-I2V-A14B-Diffusers`（50 个文件，约 117.54 GB）：27B 总参 / 14B 激活的双专家 MoE 图生视频模型，支持单图驱动与首尾帧过渡。
  - 两个模型间共享 `text_encoder/`（UMT5-XXL，10.58 GB）、`vae/`（0.47 GB）、`tokenizer/` 与 `assets/` 共 **11.08 GB** 完全相同的权重文件，在 Google Drive 同步与 H100 本地拉取时均支持去重/硬链接。
- **单卡 H100 (80GB) 智能显存调度**：
  - 两个 A14B 管道共有 `2 × 53.2 GB` 的 DiT 专家权重 + `10.6 GB` UMT5 文本编码器，无法同时常驻 80GB 显存。
  - 服务自动共享加载**唯一一份** `tokenizer`、`UMT5EncoderModel` (BF16) 与 `AutoencoderKLWan` (FP32, 启用 tiling/slicing)：
    - 主机内存 `>= 140 GB`（H100 云主机常见配置）：`auto` 自动选择 `model_cpu_offload`，T2V/I2V 双模热切 `<1s`，每步在 H100 上以原生 BF16 Tensor Core 运行，峰值显存仅 ~30–36 GB。
    - 主机内存 `< 140 GB`：`auto` 自动选择 `dynamic_swap`，按任务类型动态加载/释放 DiT 权重，杜绝 OOM。
  - 默认开启 Hopper TF32 加速，支持可选 `AUTOVIDEO_COMPILE_TRANSFORMER=true` 编译优化。
- **浏览器兼容 H.264 视频封装**：输出采用 `libx264` + `yuv420p` + `+faststart` MP4，并自动生成首帧 JPEG 缩略图，支持 HTTP Range 拖拽播放。
- **完整异步架构**：专用单线程 GPU Worker + `asyncio.Queue` 队列 + SSE 实时进度流（精确展示 `High-Noise MoE` / `Low-Noise MoE` 专家切换与步数）+ JSON 任务元数据持久化。

## Google Drive 模型目录

所有模型权重已按 Diffusers 原始目录结构同步至您的私有 Google Drive 目录并记录在 `configs/drive_manifest.json`：

- 根目录 `autovideo`: `https://drive.google.com/drive/folders/1PCcu-gwGM6KR9Tf2jS26MwfDXro26TEL`
- 模型目录 `autovideo/models`: Folder ID `1WbWmIk1YZ77m5USgYbRp4MmRPHrcMaS5`
  - `Wan2.2-T2V-A14B-Diffusers`: Folder ID `1I5zLvibidrfI_fVxfjTQiY97Puv30PEr`
  - `Wan2.2-I2V-A14B-Diffusers`: Folder ID `1-mIlQELyupL2DS8BlK_0NVeVc5i2pHSw`

> 目录默认保持私有，请勿公开分享。`configs/drive_manifest.json` 始终完整记录全部 99 个文件的精确字节大小、SHA256 校验值与 Drive Folder/File ID。  
> 若希望用 Google 内网高速加速同步剩余权重，可在 Google Drive `autovideo` 目录下直接用 **Google Colab** 打开已上传的 `sync_wan22_to_gdrive.ipynb`（会自动跳过 Drive 中已存在的文件并去重共享权重）。

## 目录结构

```text
autovideo/
├── configs/
│   └── drive_manifest.json         # Google Drive 权重清单（含 File ID / Size / SHA256）
├── notebooks/
│   ├── sync_wan22_to_gdrive.ipynb   # Google Colab 一键内网加速同步脚本（断点跳过 + 去重）
│   └── colab_h100_wan22_t2v.ipynb   # Google Colab H100 逐镜生成竖屏故事 Notebook
├── scripts/
│   ├── sync_hf_to_gdrive.py         # Hugging Face -> Google Drive 有界磁盘流式同步与去重脚本
│   ├── pull_models_from_gdrive.py   # H100 节点从 Google Drive（或 HF 回退）拉取与 SHA256 校验脚本
│   ├── parse_storyboard.py          # 多格式分镜 Markdown -> Wan 2.2 JSON 解析工具
│   ├── render_story.py              # 9:16 竖屏逐镜生成、TTS 配音与大字幕合成 CLI
│   ├── h100_bootstrap.sh            # H100 一键环境初始化、权重拉取与服务启动脚本
│   └── h100_validate.py             # H100 端到端验收与性能基准测试脚本
├── storyboards/
│   ├── batch2_buddhist_stories.md   # 第二批佛教文化故事脚本（当前含故事 1–4 完整版）
│   └── batch2_parsed.json           # 结构化解析后的分镜与提示词 JSON
├── src/autovideo/
│   ├── app.py                       # FastAPI 路由与 SSE 接口
│   ├── config.py                    # pydantic-settings 配置项（AUTOVIDEO_*）
│   ├── engine.py                    # Wan22Engine (H100 GPU) 与 MockVideoEngine (CPU 预览)
│   ├── image_utils.py               # EXIF 纠正、URL/Base64 读取、16 倍数等比裁剪缩放
│   ├── schemas.py                   # 请求/响应模型与 Wan 2.2 参数校验
│   ├── storyboard.py                # 多排版分镜表解析与合规提示词构造器
│   ├── story_renderer.py            # 逐镜生成、edge-tts 配音、混音与 ASS 字幕烧录引擎
│   ├── task_manager.py              # 单卡队列、取消控制、SSE 广播、持久化
│   └── static/                      # Vanilla HTML/CSS/JS 暗房风格 Studio Web UI
├── tests/
│   └── test_autovideo.py            # 单元与端到端 API/分镜/渲染测试
├── Dockerfile
├── docker-compose.yml
└── pyproject.toml
```

## 佛教文化故事竖屏流水线 & Colab H100 一键运行

项目内置 **Wan 2.2 T2V-A14B** 竖屏（9:16，`720×1280`）逐镜生成管线，专为中老年受众优化：慢速中文 TTS（`edge-tts`，`rate=-12%`，含 0.35s 句间气口）、黑描边大号白字 ASS/SRT 字幕（单行 `<=14` 字，底部 12% 安全边距）、严格合规负面提示词（无可读文字、无佛像特写、人物背影/剪影），以及按镜头断线续渲。

### 方式一：Google Colab 一键生成（推荐）

直接在浏览器打开已上传至 Google Drive 的生产 Notebook：
- **Colab L4 (24GB) 推荐 — `colab_l4_wan22_ti2v5b.ipynb`**：`https://colab.research.google.com/drive/1RlgG1nugVlXCUaMcTUXK8GDafkH-K5_v`（使用阿里通义官方 `Wan2.2-TI2V-5B-Diffusers`，原生 **704×1280 @ 24fps**，自动复用 Drive 10.60 GiB 共享权重与已生成 TTS，不排队、约 20–25 分钟出 11 镜成片）
- **Colab H100 / A100-40GB — `colab_h100_wan22_t2v.ipynb`**：`https://colab.research.google.com/drive/1uu_pRbEyTJx1sQ_NiPf4YAvL2u_aBCXh`（使用双专家 MoE `Wan2.2-T2V-A14B-Diffusers`）

**存储建议**：Colab 会自动复用 Drive 中已同步的分片，并用 `aria2c -x 16` 从 Hugging Face 极速补齐缺失分片至本地 NVMe `/content/models/...`（加载比直接读取 Drive FUSE 快 10–20 倍）；而所有生成的镜头、配音、字幕与成片则直接写入 `/content/drive/MyDrive/autovideo/renders/`，断线不丢进度。

### 方式二：命令行逐镜渲染与本地 CPU 预览

```bash
# 1) 解析分镜表为结构化 JSON（兼容 stories 1–4 / 5–8 / 9–12 三种排版）
.venv/bin/python scripts/parse_storyboard.py

# 2) 本地 CPU Mock 预览测试（故事 1 · 60 秒版全 11 镜）
.venv/bin/python scripts/render_story.py \
  --story 1 --variant 60s --engine mock \
  --width 368 --height 640 --steps 4 --fps 16 \
  --output-dir outputs/story_mock_test

# 3) L4 24GB 正式生成（Wan 2.2 TI2V-5B，704x1280 @ 24fps）
.venv/bin/python scripts/render_story.py \
  --model-variant ti2v-5b \
  --story 1 --variant 60s --engine wan22 \
  --models-dir /content/models \
  --output-dir outputs/stories

# 4) H100 / A100-40GB 正式生成（Wan 2.2 T2V-A14B，720x1280 @ 16fps）
.venv/bin/python scripts/render_story.py \
  --model-variant t2v-a14b \
  --story 1 --variant 60s --engine wan22 \
  --models-dir /content/models \
  --output-dir outputs/stories
```

> 发布时请在平台勾选 **「AI 生成内容」** 声明。当前 `storyboards/batch2_buddhist_stories.md` 已收录故事 1–4 完整文稿（含推荐首测的故事 1《贝叶经》），如需扩充故事 5–12，直接追加后重新运行 `scripts/parse_storyboard.py` 即可。


## H100 部署与验证步骤

### 1. 克隆仓库

```bash
git clone https://github.com/dicky98/autovideo.git
cd autovideo
```

### 2. 从 Google Drive 高速拉取模型权重到 H100 本地 NVMe

**方式 A（推荐）：使用 `rclone` 高速多线程拉取（默认开启 `--fallback-hf`，Drive 暂未同步完的分片会自动从 Hugging Face 补齐并校验）**

```bash
# 1) 如未安装 rclone：
curl https://rclone.org/install.sh | sudo bash

# 2) 配置 Google Drive remote（名称设为 gdrive），完成后直接拉取：
python3 scripts/pull_models_from_gdrive.py \
  --method rclone \
  --rclone-remote gdrive
```

> 脚本会自动使用 `configs/drive_manifest.json` 中的 `drive_models_folder_id`（`1WbWmIk1YZ77m5USgYbRp4MmRPHrcMaS5`），以 `--transfers 8 --checkers 16 --drive-chunk-size 128M` 满速拉取，并在本地自动硬链接 11.08 GB 共享权重；如不需要 Hugging Face 自动补齐可传 `--no-fallback-hf`。

**方式 B：使用 Drive v3 API（动态解析最新上传的 File ID，支持断点续传与 HF 自动补齐）**

```bash
export GDRIVE_ACCESS_TOKEN="<your-oauth-access-token>"
# 或 export GOOGLE_APPLICATION_CREDENTIALS="/path/to/service-account.json"

python3 scripts/pull_models_from_gdrive.py \
  --method api \
  --workers 6 \
  --verify-sha256
```

**方式 C：H100 机房直连 Hugging Face 极速拉取（免配置 Drive，共享 11.08 GB 自动硬链接）**

```bash
python3 scripts/pull_models_from_gdrive.py \
  --method hf \
  --workers 4 \
  --verify-sha256
```

**仅校验已有本地权重：**

```bash
python3 scripts/pull_models_from_gdrive.py --method verify-only
```

### 3. 一键启动服务

```bash
chmod +x scripts/h100_bootstrap.sh
./scripts/h100_bootstrap.sh
```

服务启动后访问：
- 可视化 Studio 工作台：`http://<H100-IP>:8000/`
- Swagger 交互式 API 文档：`http://<H100-IP>:8000/docs`
- 健康与显存状态：`http://<H100-IP>:8000/api/v1/health`

**或使用 Docker Compose（需安装 NVIDIA Container Toolkit）：**

```bash
docker compose up --build -d
```

### 4. 运行 H100 端到端验收与基准测试

```bash
.venv/bin/python scripts/h100_validate.py \
  --base-url http://127.0.0.1:8000 \
  --width 1280 \
  --height 720 \
  --num-frames 81 \
  --steps 40 \
  --json-report outputs/validation/h100_report.json
```

该脚本会自动验证 GPU / CUDA 状态、依次提交真实的 T2V 与 I2V 任务、下载生成 MP4、检查分辨率/帧数/帧亮度方差/首尾帧运动差异，并输出包含耗时、`s/step` 与峰值显存的 Markdown/JSON 基准报告。

## REST API 示例

### 文生视频 (`POST /api/v1/videos/text-to-video`)

```bash
curl -X POST http://127.0.0.1:8000/api/v1/videos/text-to-video \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "电影级航拍镜头，金色日出照亮云雾缭绕的雪山与松林，暖光穿透薄雾，35mm 胶片质感。",
    "width": 1280,
    "height": 720,
    "num_frames": 81,
    "num_inference_steps": 40,
    "guidance_scale": 4.0,
    "guidance_scale_2": 3.0,
    "seed": 42
  }'
```

### 图生视频 — Multipart 文件上传 (`POST /api/v1/videos/image-to-video`)

```bash
curl -X POST http://127.0.0.1:8000/api/v1/videos/image-to-video \
  -F "prompt=镜头缓慢向前推进，发丝与衣角随微风轻柔摆动，自然光影流动。" \
  -F "image=@input.png" \
  -F "num_frames=81" \
  -F "num_inference_steps=40" \
  -F "guidance_scale=3.5"
```

### 图生视频 — JSON / URL / Base64 (`POST /api/v1/videos/image-to-video/json`)

```bash
curl -X POST http://127.0.0.1:8000/api/v1/videos/image-to-video/json \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "镜头平稳右移，海浪在夕阳下缓缓翻涌。",
    "image_url": "https://example.com/scene.jpg",
    "num_frames": 81,
    "num_inference_steps": 40
  }'
```

### 实时进度推送与视频下载

```bash
# SSE 实时流
curl -N http://127.0.0.1:8000/api/v1/jobs/<job_id>/events

# 查询单任务状态
curl http://127.0.0.1:8000/api/v1/jobs/<job_id>

# 下载生成视频
curl -L -o output.mp4 "http://127.0.0.1:8000/api/v1/jobs/<job_id>/video?download=true"
```

## 本地 CPU 预览与测试

无 GPU 环境可通过 `AUTOVIDEO_ENGINE_MODE=mock` 启动完整预览（会生成真实可播放的 H.264 动态测试 MP4）：

```bash
AUTOVIDEO_ENGINE_MODE=mock .venv/bin/uvicorn autovideo.app:app --host 127.0.0.1 --port 8000
.venv/bin/pytest -v
.venv/bin/python scripts/h100_validate.py --allow-mock --width 640 --height 368 --num-frames 17 --steps 6
```

## 开源协议

- 业务代码：Apache 2.0
- 模型权重：`Wan-AI/Wan2.2-T2V-A14B-Diffusers` 与 `Wan-AI/Wan2.2-I2V-A14B-Diffusers`，均遵循 Apache 2.0 协议，可自由商用。
