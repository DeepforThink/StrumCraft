<div align="center">

<img src="docs/logo.svg" width="76" height="76" alt="StrumCraft Logo" />

# StrumCraft · AI 原声吉他扒谱与弹唱编配工作台

**开源、本地优先（Apple Silicon 原生）的 AI 吉他「扒谱 × 弹唱编配 × 对话精修」一体化工作台**

[English](README.md) · [简体中文](README_ZH.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-amber.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)
[![Platform](https://img.shields.io/badge/Apple%20Silicon-MLX%20%2B%20PyTorch-black.svg)](#快速启动)

</div>

---

## 实机演示

### 演示一：六线谱实时跟弹、发光玫瑰木指板与深浅双主题一键切换
![StrumCraft 工作台实弹与主题切换演示](docs/demo_studio_playback.gif)

*高清视频：[查看 / 下载 `demo_studio_playback.mp4`（1280×860 H.264）](docs/demo_studio_playback.mp4)*

### 演示二：纯扫弦曲种边界、BYOM 大模型 AI 改谱助手与吉他乐理学院
![StrumCraft AI 改谱助手与乐理学院演示](docs/demo_ai_and_academy.gif)

*高清视频：[查看 / 下载 `demo_ai_and_academy.mp4`（1280×860 H.264）](docs/demo_ai_and_academy.mp4)*

---

## 为什么做 StrumCraft？

市面上大多数 AI 扒谱工具只停留在「把音频转成一堆原始 MIDI 音符」，吉他手拿到谱子经常面临 **10 品不可能跨度、前后相同的段落编得完全不一样、纯扫弦歌被硬塞进杂散单音、延音乱截断** 等问题。

**StrumCraft** 从第一性原理出发，围绕 **「人类吉他手真的能看谱弹出来（Playability-First）」** 构建完整闭环：

1. **双引擎合一：原曲吉他逐音还原 + 无吉他流行歌智能弹唱编配**
   - **吉他主导原曲**：立体声左右声道高音主旋律抢救 + `MuScriptor-Large` 多声部转录 + CQT 音高校验 + `MERT` 吉他技法探针。
   - **钢琴/电音等非吉他流行歌**：自动识别曲式段落、遍历 `0–7` 品推荐最顺手变调夹（Capo），主歌分解 + 副歌扫弦一键生成弹唱谱。
2. **按曲种强制执行演奏边界（`StyleBoundaryPolicy`）**
   - **纯扫弦曲目**：严禁插入单音抓弦，保留 16 分扫弦切分与统一节奏型，杜绝曲种串味。
   - **指弹/分解曲目**：剔除孤立扫弦箭头，保留高把位单音旋律（不误折八度），同时严格约束同拍手型 `<= 4` 品并启用复音自然延音（`let ring`）。
3. **音频自相似重复乐段共识融合（`motif_consensus.py`）**
   - 自动发现全曲 4/8 小节重复循环，直接计算 `guitar.wav` 逐小节 CQT 声学相似度。
   - 对听感相同的重复段落执行多轮共识投票：剔除单次人声串音，保留重复出现的真实旋律，让同一段主歌/副歌/尾奏每次出现都干净统一。
4. **本地优先 + BYOM（自带模型）原生音频大模型直听引擎 & AI 改谱助手**
   - Apple Silicon（M1–M5）原生 MLX 本地跑通分轨、扒谱与离线 Qwen2.5 审修，无需上传云端、零月费订阅。
   - 在右上角 **「模型登录」** 接入 **OpenAI（`gpt-6.3-astra` / `gpt-4o-audio-preview`）** 或 **Google Gemini（`gemini-2.5-pro` / `flash`）** 后，可在上传页选择 **「✨ 大模型原生直听」**：零僵化规则干涉，有原曲吉他则尽可能忠实还原，无吉他则按歌曲情感起伏自主编配分解/扫弦/拍弦技巧。
   - **一键导入外部谱面（`/api/import-tab`）**：支持直接粘贴或上传 **PDF 吉他谱**（文本型 PDF 离线直解，矢量/图片 PDF 由已连 Gemini / GPT-6.3 Astra 视觉直读）、标准 6 行 ASCII 六线谱、JSON 或 MusicXML（可选挂载原曲音频），秒进发光玫瑰木指板工作台跟弹，并支持一键下载原生矢量 `.pdf` / `.mid` / `.musicxml`。
5. **「听、看、弹、改、学」一体化工作台**
   - 出版级 SVG 六线谱 + 和弦按法图 + 歌词/简谱逐拍对齐 + 底部动态木纹发光指板 + **Karplus-Strong 物理建模木吉他合成器**（支持原曲分轨混音、`0.5×–1.25×` 变速、A–B 循环与预备拍）。
   - 支持 **深色工作室 / 暖白纸本** 一键主题切换、内置吉他乐理学院，一键导出 **高清 PDF / MIDI / MusicXML / SongSpec JSON**。

---

## 与市面上主流竞品的核心差异

| 对比维度 | 商业云端扒谱 *(Songscription / Klangio)* | 伴奏分轨工具 *(Chordify / Moises)* | 专业制谱播放器 *(Guitar Pro / Soundslice)* | 开源裸模型 *(Basic Pitch / MuScriptor)* | **StrumCraft** |
|---|---|---|---|---|---|
| **核心能力** | 云端音频转谱 | 和弦识别 + 分轨伴奏 | 人工制谱与跟弹播放 | 仅输出原始 MIDI | **扒谱 + 无吉他编配 + 对话精修 + 乐理学院** |
| **吉他可弹度** | 细节多，但常出现跨度大/重复段不一致 | 仅和弦框，无六线指法 | 依赖人工制谱 | 跨度混乱，无扫弦/拍弦/延音 | **曲种边界 + ≤4品跨度 + 音频重复共识 + 复音延音** |
| **AI 编曲协同** | 封闭高价订阅制 | 无 | 无 | 无 | **BYOM（Gemini / OpenAI / DeepSeek / 本地 MLX）+ 撤回** |
| **隐私与费用** | 按月付费、上传云端 | 免费受限、高阶订阅 | 买断或订阅 | 免费但无工作台 | **MIT 开源 · 本地优先 · 零订阅费** |

---

## 快速启动

### 方式一：一键启动脚本（推荐，macOS / Linux）

```bash
git clone https://github.com/DeepforThink/StrumCraft.git
cd StrumCraft
./start.sh
```

首次运行会自动创建 `.venv`、识别 Apple Silicon（`arm64`）或其他平台安装对应依赖、在 `http://127.0.0.1:8765` 启动服务并自动打开浏览器。

> 如果想先跳过大模型依赖、秒级体验轻量核心 + 内置示例曲谱：
> ```bash
> INSTALL_AI=none ./start.sh
> ```

### 方式二：手动安装启动

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"

# Apple Silicon (macOS M1–M5) 完整本地栈：
.venv/bin/pip install -e ".[ai-torch,ai-mlx]"

# Linux / Windows PyTorch 栈：
# .venv/bin/pip install -e ".[ai-torch]"

.venv/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8765
```

打开 `http://127.0.0.1:8765`，可直接点击 **「示例曲谱」** 体验完整流程，或上传 MP3 / WAV / M4A / FLAC 开始扒谱；点击右上角 **「模型登录」** 可接入云端大模型。

### 满血 SOTA 模型一键预下载（`scripts/download_models.py`）

为了防止首次运行时在后台静默卡死，重型神经权重（`MuScriptor-Large`、`Fretting-Transformer`、`MERT-v1-95M`、`Qwen2.5-3B-4bit`）默认只读取本地 HuggingFace 缓存，未缓存时会自动降级到轻量方案。如需**100% 复现完整 SOTA 精度**，运行一次内置模型下载脚本即可：

```bash
# 1. 检查本机 5 个核心模型的缓存状态（纯离线，不耗流量）
.venv/bin/python scripts/download_models.py --check

# 2. 一键下载所有公开免申请 SOTA 模型（约 2.5 GB：BTC和弦 + 神经指法 + MERT技法 + 本地MLX大模型）
.venv/bin/python scripts/download_models.py --standard

# 3. 一键下载满血完整栈（含受限模型 MuScriptor-Large，共约 5.1 GB）
#    先在浏览器打开 https://huggingface.co/MuScriptor/muscriptor-large 点击同意协议，
#    然后传入你的 HuggingFace Token（或先执行 `hf auth login`）：
HF_TOKEN=hf_你的密钥 .venv/bin/python scripts/download_models.py --full
```

> **网络与跨平台提示**：
> - **国内网络镜像加速**：在上方命令前加 `HF_ENDPOINT=https://hf-mirror.com` 即可走国内镜像高速拉取。
> - **macOS Apple Silicon（推荐 M1–M5、16GB+ 内存）**：完整满血支持（原生 `afconvert` 免装 ffmpeg、MLX BS-RoFormer 分轨、本地 MLX 大模型与桌面内录）。
> - **Linux / Windows**：请先在系统安装 `ffmpeg`（用于解码 MP3/M4A）；PyTorch 神经模型（`Beat This!`、`BTC-Chord`、`MuScriptor`、`Fretting-Transformer`、`MERT`）可直接运行，大模型审修可在页面右上角接入自己的 Google Gemini / DeepSeek / OpenAI API。

---

## 目录结构

```text
guitar-arranger/
├── start.sh                       # 一键初始化环境与启动脚本
├── pyproject.toml                 # 分层依赖配置（core / ai-torch / ai-mlx / dev）
├── backend/
│   ├── main.py                    # FastAPI 应用入口、静态资源挂载与健康检查
│   ├── state.py                   # 路径、曲谱缓存与持久化
│   ├── schema.py                  # Pydantic SongSpec 统一数据契约
│   ├── pipeline.py                # 音频感知 → 智能编配端到端流水线
│   ├── routes/                    # FastAPI 路由分组（songs / ai / capture）
│   ├── audio/                     # 分轨、节拍、和弦、多声部转录、立体声抢救、技法与歌词
│   ├── arranger/                  # 选调、把位指法、曲种边界、音频共识融合、延音物理与监修
│   ├── exporters/                 # MIDI (.mid) & MusicXML (.musicxml) 导出
│   └── services/                  # AI 助手、多模型账号/OAuth、本地 MLX 模型、桌面直采
├── frontend/                      # 零构建 ES Modules 工作台（六线谱、指板、合成器、双主题）
├── native/                        # macOS ScreenCaptureKit 桌面音频直采源码与二进制
├── scripts/                       # 合成 Demo 音频生成器 & 离线 MERT 探针训练脚本
└── tests/                         # 自动化单元测试与 API 集成测试（35 passed）
```

---

## 运行测试

```bash
.venv/bin/pytest -v
```

---

## 版权与合规说明

本仓库**不包含任何受版权保护的商用歌曲音频或第三方付费曲谱**（仅包含 `scripts/generate_demo_song.py` 合成的演示曲）。使用者在本地分析个人音频文件时请遵守当地版权法规。

## 开源协议

本项目基于 [MIT License](LICENSE) 开源。
