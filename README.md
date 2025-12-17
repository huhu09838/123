## vggt：基于 VGG16 + MiDaS 的多视图“伪 3D”重建（深度→点云→合并）

这个项目把你提供的脚本整理成一个可运行的工程：  
- 单张/多张图片：MiDaS 深度估计 → 深度伪彩色图 → 点云（PLY）  
- 多张图片：可选批处理加速 + 可选 ICP 配准对齐再合并  
- 提供 Gradio 页面

> 注意：MiDaS 输出的是**相对深度**，点云尺度不是物理尺度；`--depth_scale` 只是视觉上“鼓起/压扁”。

## 安装（Windows PowerShell）

### 方式 A：使用 Anaconda/Conda（推荐）

在项目根目录执行：

```bash
conda env create -f environment.yml
conda activate vggt3d
```

> 注意：为了避免 pip 下到 CPU 版/镜像源，本项目的 `environment.yml` 不再通过 pip 安装 `torch/torchvision`，而是推荐你用 conda 官方渠道安装 GPU 版。

如果你需要 **CUDA 版 PyTorch**（你要的是 CUDA 11.8），请在激活环境后执行（强制使用官方渠道）：

```bash
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia --override-channels
```

如果你只用 **CPU**，则：

```bash
conda install pytorch torchvision torchaudio cpuonly -c pytorch --override-channels
```

安装 Gradio（强制走 PyPI 官方源）：

```bash
python -m pip install -i https://pypi.org/simple gradio>=4.0
```

然后安装其余依赖：

```bash
pip install -r requirements.txt
```

### 方式 A2：Conda 环境 + pip 安装 PyTorch CUDA 11.8（“官网 cu118”）

如果你坚持用 pip 装 CUDA 11.8（cu118），推荐在激活 `vggt3d` 后按如下方式安装（**PyTorch 官方 wheel 源**）：

```bash
python -m pip install --upgrade pip
python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu118 torch torchvision torchaudio
python -m pip install -r requirements.txt
```

### 方式 B：使用 venv（可选）

建议先建虚拟环境：

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install -r requirements.txt
```

如果你需要 CUDA 版 PyTorch，请按 PyTorch 官方指引安装对应版本（`torch/torchvision` 可能需要替换成官方提供的安装命令）。

## 运行

### 单张图片（命令行）

```bash
python -m vggt --image path\to\img.jpg --save_dir outputs
```

### 使用 VGG-T 作为深度模型（命令行）

你需要准备一个本地 VGG-T 仓库（包含 `hubconf.py`）以及对应的 entrypoint 名称（不同仓库不同）。

示例（参数名以你的仓库为准）：

```bash
python -m vggt --image a.jpg --depth-model vggt --vggt_repo D:\models\VGGT --vggt_model vggt --vggt_weights D:\models\VGGT\checkpoints\model.pt
```

也支持用环境变量：

```bash
setx VGGT_REPO "D:\models\VGGT"
setx VGGT_MODEL "vggt"
setx VGGT_WEIGHTS "D:\models\VGGT\checkpoints\model.pt"
```

然后直接运行：

```bash
python -m vggt --image a.jpg --depth-model vggt
```

### 多张图片（命令行）

```bash
python -m vggt --images a.jpg b.jpg c.jpg --save_dir outputs --batch --extract-features
```

### 启动 Gradio

```bash
python -m vggt --gradio
```

## 离线/无网加载 MiDaS（可选）

项目支持优先使用本地 MiDaS 仓库与权重（适配无网环境），通过参数或环境变量指定：

- **本地仓库**：`MIDAS_REPO`（目录中需要有 `hubconf.py`）
- **权重文件**：`MIDAS_WEIGHTS`（例如 `dpt_hybrid_384.pt` 或你下载的对应权重）

示例：

```bash
setx MIDAS_REPO "D:\models\MiDaS"
setx MIDAS_WEIGHTS "D:\models\MiDaS\weights\dpt_hybrid_384.pt"
```

或运行时传参：

```bash
python -m vggt --image a.jpg --midas_repo D:\models\MiDaS --midas_weights D:\...\dpt_hybrid_384.pt
```

## 输出说明

- `outputs/<...>/depth_colormap_*.png`：深度伪彩色图（JET）
- `outputs/<...>/point_cloud_merged.ply`：合并点云（Open3D 可直接打开）


