# pyannote.audio 内网离线部署包

> 打包日期：2026-12-01
> 验证环境：Windows 10 / Python 3.12.13 / RTX 3060 / CUDA 12.6

---

## 一、包含什么

四个分卷，合计 2.8 GB，解压后 2.75 GB：

| 文件 | 大小 | 内容 |
|---|---|---|
| `pyannote-offline-part1.zip` | 318 MB | 188 个 wheel + 4 个模型 + 本说明 |
| `pyannote-offline-part2.zip` | 900 MB | torch wheel 第 1 块（part001） |
| `pyannote-offline-part3.zip` | 900 MB | torch wheel 第 2 块（part002） |
| `pyannote-offline-part4.zip` | 682 MB | torch wheel 第 3 块（part003） |

**为什么 torch 要切块：** GitHub Release 单文件上限 2 GB，而 `torch-2.14.1+cu126` 是 2.42 GB。

---

## 二、内网还原步骤

### 第 1 步：全部解压到同一个目录

```
D:\pyannote_offline\
```

四个 zip 都解开，解压后应该是：

```
D:\pyannote_offline\
├── wheels\              188 个 .whl
│   └── torch_split\
│       ├── torch-2.14.1+cu126-cp312-cp312-win_amd64.whl.part001
│       ├── ...part002
│       └── ...part003
├── models\              4 个模型目录
└── 内网部署说明.md
```

### 第 2 步：把 torch 的切块拼回去

**Windows（PowerShell）：**
```powershell
cd D:\pyannote_offline\wheels\torch_split
cmd /c copy /b "torch-2.14.1+cu126-cp312-cp312-win_amd64.whl.part001" + ^
           "torch-2.14.1+cu126-cp312-cp312-win_amd64.whl.part002" + ^
           "torch-2.14.1+cu126-cp312-cp312-win_amd64.whl.part003" ^
           "torch-2.14.1+cu126-cp312-cp312-win_amd64.whl"
```

**或 Linux：**
```bash
cd /path/to/wheels/torch_split
cat torch-2.14.1+cu126-*.part00* > torch-2.14.1+cu126-cp312-cp312-win_amd64.whl
```

**拼完后把这个 .whl 移到上一级 `wheels\` 目录：**
```powershell
move "torch-2.14.1+cu126-cp312-cp312-win_amd64.whl" ..\
```

**验证大小：** 应该是 **2602.8 MB**（2,729,919,000 字节左右）。差太多就是拼接出错了。

### 第 3 步：离线安装

```bash
pip install --no-index --find-links=D:\pyannote_offline\wheels pyannote.audio==4.1.1
```

### 第 4 步：验证

```bash
python -c "import torch, pyannote.audio as pa; print(torch.__version__, torch.cuda.is_available(), pa.__version__)"
```

**期望输出：** `2.14.1+cu126 True 4.1.1`

---

## 三、模型清单

```
models\
├── segmentation-3.0\     5.7 MB   分段模型（147 万参数）
├── wespeaker\           25.4 MB   声纹模型（256 维）
├── diarization-3.1\     10.4 MB   流水线配置
└── community-1\         32.1 MB   含 PLDA（完整流水线必需）
```

**注意：模型大小和你预期的可能不一样。** segmentation 只有 5.7MB 不是下错了 —— 官方 HF 上就是这个大小，PyanNet 结构很轻。

---

## 四、六个坑（都实测踩过）

### 坑 1 · torch 版本必须 ≥ 2.14

```
pyannote.audio 4.1.1          要求 torch>=2.8
pytorch-metric-learning 3.0.4 要求 torch>=2.14   ← 这条卡死的
```

**用 2.9.1 会报 `ResolutionImpossible`。**

### 坑 2 · 下载时用 --index-url，不是 --extra-index-url

```
✗ --extra-index-url https://download.pytorch.org/whl/cu126
  → pip 优先从 PyPI 拿 CPU 版 torch（120MB）

✓ --index-url https://download.pytorch.org/whl/cu126
  → 只能从这拿，一定是 CUDA 版（2.4GB）
```

**判断：** 看 wheel 文件名有没有 `+cu126`，大小是否 2GB 以上。

### 坑 3 · torchcodec 在 Windows 加载不了

```
错误：Could not load module 'torchcodec\libtorchcodec_core4.dll'
原因：需要 FFmpeg 7.x 的共享库（avcodec-61.dll），
      系统的 ffmpeg 8.1 是静态版，没有独立 DLL
```

**绕过：不要传文件路径，传 waveform 数组。**

```python
# ✗ inference("audio.mp3")
# ✓ 见下方第五节代码
```

### 坑 4 · wespeaker 要用对类

```python
# ✗ from ... import PretrainedSpeakerEmbedding
#   报错：'onnxruntime' must be installed / INVALID_PROTOBUF

# ✓ from pyannote.audio.pipelines.speaker_verification import PyannoteAudioPretrainedSpeakerEmbedding
```

### 坑 5 · HuggingFace 上的 pyannote 模型是 gated

三个都是 `gated=auto`，需要授权。**ModelScope 上有公开镜像，不用授权。**

### 坑 6 · 完整流水线的三个细节

```
① segmentation/embedding 参数只接受 str 或 dict，不接受模型对象
② plda 传目录，不是文件
③ 4.x 返回 DiarizeOutput，用 .speaker_diarization 拿结果
```

---

## 五、完整可用代码（已实测）

```python
import warnings, os, torch, librosa
warnings.filterwarnings("ignore")
os.environ["HF_HUB_OFFLINE"] = "1"

from pyannote.audio.pipelines import SpeakerDiarization

pipeline = SpeakerDiarization(
    segmentation={"checkpoint": r"D:\pyannote_offline\models\segmentation-3.0\pytorch_model.bin"},
    embedding={"checkpoint": r"D:\pyannote_offline\models\wespeaker\pytorch_model.bin"},
    clustering="AgglomerativeClustering",
    embedding_batch_size=32,
    embedding_exclude_overlap=True,
    segmentation_batch_size=32,
    plda=r"D:\pyannote_offline\models\community-1\plda",
)
pipeline.to(torch.device("cuda"))
pipeline.instantiate({
    "clustering": {"method": "centroid", "min_cluster_size": 12,
                   "threshold": 0.7045654963945799},
    "segmentation": {"min_duration_off": 0.0},
})

y, sr = librosa.load("你的音频.mp3", sr=16000, mono=True)
out = pipeline({"waveform": torch.from_numpy(y).unsqueeze(0), "sample_rate": sr})

for turn, _, speaker in out.speaker_diarization.itertracks(yield_label=True):
    print(f"[{turn.start:.2f} - {turn.end:.2f}]  {speaker}")
```

**实测输出（30 秒单人人声）：**
```
[0.32 - 10.04]  SPEAKER_00
[10.56 - 11.44] SPEAKER_00
[11.49 - 29.97] SPEAKER_00
总 3 段，说话人 1 个
```

---

## 六、验证状态

```
✓ 依赖离线安装成功（干净 venv，--no-index）
✓ torch 是 CUDA 版（cuda available: True）
✓ segmentation 模型加载 + 推理
✓ wespeaker 声纹加载（256 维）
✓ 完整 speaker-diarization 流水线跑通
```

全部在本机 RTX 3060 / Windows 10 / Python 3.12.13 上实测。
