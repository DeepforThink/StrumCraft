# StrumCraft · AI 原声吉他扒谱与弹唱编配工作台

面向任意流行歌曲与吉他原曲的开源 AI 吉他扒谱、弹唱编配与乐理交互工作台，原生适配 **Apple Silicon (M1–M5)**，支持云端大模型（Google Gemini / OpenAI / DeepSeek）与本地离线模型（MLX）接入。

## 核心架构与能力

1. **多模型神经音频感知流水线（[backend/pipeline.py](backend/pipeline.py)）**：
   - **人声与分轨分离（`separator.py`）**：macOS Apple Silicon 优先调用 `mlx-audio-separator`（BS-RoFormer / HTDemucs），自动回退 HPSS/中侧分离。
   - **弹性锁相节拍与重拍追踪（`analyzer.py`）**：`Beat This!` 神经节拍 + 弹性锁相小节对齐，自动适配 `4/4`、`3/4`、`6/8` 拍号与段落速度漂移。
   - **多声部吉他神经扒谱 + 立体声主音抢救（`polyphonic_guitar.py` / `stereo_guitar.py`）**：`MuScriptor-Large` 音符转录 + CQT 音高校验 + 左右声道立体声高音主旋律抢救 + `MERT` 吉他技法探针。
   - **神经和弦与曲风画像（`neural_chords.py` / `music_profile.py`）**：低音轨辅助 Viterbi 和弦解码，自动识别七和弦、转位和弦与曲式段落。

2. **人类可弹指法编配 + 全曲段落级共识监修（`backend/arranger/`）**：
   - **全局选调与变调夹优化（`capo.py`）** + **神经/动态规划把位指法（`neural_fretting.py` / `fretboard_dp.py`）**。
   - **三连音/摇摆自适应量化与拍弦识别（`slap_and_voicing.py` / `playable_guitar_tab.py`）**。
   - **音频自相似重复乐段共识融合（`motif_consensus.py`）**：先发现整曲 4/8 小节重复循环，直接计算 `guitar.wav` 逐小节 CQT 声学相似度，对听感相同的重复乐句执行多轮共识投票，消除单次人声串音并保持全曲重复乐句高度一致。
   - **复音延音物理引擎（`sustain_physics.py`）**：同弦重拨严格截断不浑浊、拍弦自然制音、分解段落保留低音与空弦自然延音（`let ring`），同时保证同拍指型跨度不超过 4 品而不误砍高把位单音旋律。
   - **全曲大模型编曲监修与对话助手（`arrangement_critic.py` / `ai_copilot.py`）**：支持一键全曲审修、自然语言手术级改谱与多步撤回。

3. **模块化交互工作台（`frontend/`）**：
   - 出版级 SVG 六线谱 + 和弦图 + 动态交互指板 + 简谱歌词逐拍对齐；
   - 内置 **Karplus-Strong 物理建模木吉他合成器**，支持与原曲/伴奏分轨实时同步跟弹、不变调变速与节拍器；
   - 内置吉他乐理知识学院与一键导出（**MIDI / MusicXML / SongSpec JSON / PDF 打印**）。

## 目录结构

```text
guitar-arranger/
├── backend/
│   ├── main.py                    # FastAPI 应用入口、静态挂载与健康检查
│   ├── state.py                   # 路径、内存缓存与曲谱持久化
│   ├── schema.py                  # Pydantic SongSpec 统一数据契约
│   ├── pipeline.py                # 音频分析 → 编配端到端流水线
│   ├── routes/                    # FastAPI 路由分组（songs / ai / capture）
│   ├── audio/                     # 分轨、节拍、和弦、多声部转录、立体声抢救、技法与歌词
│   ├── arranger/                  # 选调、指法、节奏量化、音频共识融合、延音物理与大模型监修
│   ├── exporters/                 # MIDI & MusicXML 导出器
│   └── services/                  # AI 助手、多模型账号/OAuth、本地 MLX 模型、桌面直采
├── frontend/                      # 原生 ES Modules 工作台（无构建依赖）
├── native/                        # macOS ScreenCaptureKit 桌面音频直采源码与二进制
├── scripts/                       # Demo 音频生成器与离线 MERT 探针训练脚本
└── tests/                         # 自动化单元测试与 API 集成测试
```

## 快速启动

```bash
cd guitar-arranger

# 1. 创建虚拟环境并安装核心依赖
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"

# 2. 按平台安装 AI 模型依赖
# Apple Silicon (macOS M1-M5) 完整本地栈：
.venv/bin/pip install -e ".[ai-torch,ai-mlx]"
# Linux / Windows PyTorch 栈：
# .venv/bin/pip install -e ".[ai-torch]"

# 3. 启动本地服务
.venv/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8765
```

浏览器访问 `http://127.0.0.1:8765`，可直接点击 **「一键体验流行歌 Demo」** 或上传 MP3 / WAV / M4A / FLAC 开始扒谱；如需使用云端大模型审修与改谱，点击右上角 **「模型登录」** 接入 Google Gemini / OpenAI / DeepSeek，或直接设置环境变量 `GEMINI_API_KEY`。

## 运行测试

```bash
.venv/bin/pytest -v
```
