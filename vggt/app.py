from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def pick_device(device_arg: str):
    import torch

    if device_arg == "cuda":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type != "cuda":
            print("警告：请求 cuda 但未检测到 GPU，已回退 CPU")
        return device
    if device_arg == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def open_image_rgb(path: Path):
    # PIL 在 Windows 下可能保持文件句柄不释放；这里 copy() 确保关闭文件
    from PIL import Image

    with Image.open(path) as im:
        return im.convert("RGB").copy()


def load_vgg(device, compile_model: bool = False):
    """加载 VGG16 模型用于特征提取（仅保留 features 部分）"""
    import torch
    import torchvision.models as models

    try:
        weights = models.VGG16_Weights.IMAGENET1K_V1
        model = models.vgg16(weights=weights)
    except Exception:
        # 兼容旧版本 torchvision
        model = models.vgg16(pretrained=True)

    model.eval().to(device)
    model = model.features

    if compile_model and hasattr(torch, "compile"):
        try:
            model = torch.compile(model, mode="reduce-overhead")
            print("[优化] VGG16 模型已编译加速")
        except Exception as e:  # noqa: BLE001
            print(f"[警告] VGG16 编译失败，使用原始模型: {e}")

    return model


def preprocess_for_vgg(image):
    """VGG16 预处理：224x224，ImageNet 归一化"""
    import torchvision.transforms as T

    transform = T.Compose(
        [
            T.Resize(256),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return transform(image).unsqueeze(0)


def extract_vgg_features(model, image, device):
    """使用 VGG16 提取图像特征，输出 [1, 512]"""
    import torch

    with torch.no_grad():
        tensor = preprocess_for_vgg(image).to(device)
        features = model(tensor)  # [B, 512, 7, 7]
        feats = torch.nn.functional.adaptive_avg_pool2d(features, (1, 1)).flatten(1)
        return feats.cpu()


def extract_vgg_features_batch(
    model, images, device
):
    """批量使用 VGG16 提取图像特征，输出 [B, 512]"""
    import torch

    if len(images) == 0:
        return torch.empty((0, 512))
    tensors = [preprocess_for_vgg(img).to(device) for img in images]
    batch_tensor = torch.cat(tensors, dim=0)
    with torch.no_grad():
        features = model(batch_tensor)
        feats = torch.nn.functional.adaptive_avg_pool2d(features, (1, 1)).flatten(1)
        return feats.cpu()


def _load_state_dict_robust(model, weight_file: Path) -> None:
    import torch

    ckpt = torch.load(str(weight_file), map_location="cpu")
    if isinstance(ckpt, dict) and "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
        ckpt = ckpt["state_dict"]
    if not isinstance(ckpt, dict):
        raise RuntimeError(f"不支持的权重格式: {type(ckpt)}")
    # 兼容 DataParallel 保存的 module. 前缀
    ckpt = {k.replace("module.", ""): v for k, v in ckpt.items()}
    missing, unexpected = model.load_state_dict(ckpt, strict=False)
    if missing:
        print(f"[提示] MiDaS 权重缺失 key 数量: {len(missing)}（已 strict=False 加载）")
    if unexpected:
        print(f"[提示] MiDaS 权重多余 key 数量: {len(unexpected)}（已 strict=False 加载）")


def load_midas(
    device,
    repo_dir: str | None = None,
    weights_path: str | None = None,
    compile_model: bool = False,
):
    """
    优先使用本地 MiDaS 仓库/权重（适配无网环境），否则走 torch.hub 在线下载/缓存。
    - repo_dir: 本地 MiDaS 仓库路径（含 hubconf.py）
    - weights_path: 对应模型权重路径（如 dpt_hybrid_384.pt）
    """
    model_type = "DPT_Hybrid"
    repo_dir = repo_dir or os.getenv("MIDAS_REPO")
    weights_path = weights_path or os.getenv("MIDAS_WEIGHTS")

    import torch

    hub_root = Path(torch.hub.get_dir())
    cached_repo = hub_root / "intel-isl_MiDaS_master"
    cached_weight = hub_root / "checkpoints" / "dpt_hybrid_384.pt"

    if repo_dir is None and cached_repo.exists():
        repo_dir = str(cached_repo)
    if weights_path is None and cached_weight.exists():
        weights_path = str(cached_weight)

    use_local = bool(repo_dir) and Path(repo_dir).expanduser().exists()
    weight_file = Path(weights_path).expanduser() if weights_path else None
    if weight_file is not None and not weight_file.exists():
        raise FileNotFoundError(f"MIDAS_WEIGHTS 路径不存在: {weight_file}")

    try:
        if use_local:
            # 若用户给了权重，强制 pretrained=False，避免无网时尝试下载
            midas = torch.hub.load(
                repo_or_dir=repo_dir,
                model=model_type,
                source="local",
                trust_repo=True,
                skip_validation=True,
                pretrained=(weight_file is None),
            )
            transforms = torch.hub.load(
                repo_or_dir=repo_dir,
                model="transforms",
                source="local",
                trust_repo=True,
                skip_validation=True,
            )
            if weight_file is not None:
                _load_state_dict_robust(midas, weight_file)
        else:
            midas = torch.hub.load("intel-isl/MiDaS", model_type)
            transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"加载 MiDaS 失败，请检查网络或本地路径（repo: {repo_dir}, weights: {weights_path}）"
        ) from exc

    midas.eval().to(device)
    if compile_model and hasattr(torch, "compile"):
        try:
            midas = torch.compile(midas, mode="reduce-overhead")
            print("[优化] MiDaS 模型已编译加速")
        except Exception as e:  # noqa: BLE001
            print(f"[警告] MiDaS 编译失败，使用原始模型: {e}")

    transform = transforms.dpt_transform
    return midas, transform


def _standardize_depth_prediction(pred):
    """
    将不同实现的“深度预测输出”标准化为 torch.Tensor：
    - dict: 优先取 depth / prediction / pred / out
    - tuple/list: 取第一个
    - tensor: 原样返回
    """
    import torch

    if isinstance(pred, dict):
        for k in ("depth", "prediction", "pred", "out", "output"):
            if k in pred:
                pred = pred[k]
                break
        else:
            # 找不到常见 key，取第一个 value
            pred = next(iter(pred.values()))

    if isinstance(pred, (tuple, list)):
        pred = pred[0]

    if not isinstance(pred, torch.Tensor):
        raise TypeError(f"不支持的深度输出类型: {type(pred)}")

    return pred


def _normalize_depth_tensor(depth_2d):
    """对单张深度图做 0..1 归一化（tensor -> tensor）。"""
    import torch

    dmin = torch.min(depth_2d)
    dmax = torch.max(depth_2d)
    return (depth_2d - dmin) / (dmax - dmin + 1e-8)


def load_vggt(
    device,
    repo_dir: str | None = None,
    weights_path: str | None = None,
    model_name: str | None = None,
    compile_model: bool = False,
):
    """
    VGG-T（Visual Geometry Grounded Transformer）集成入口（通用适配器）。

    由于不同开源实现的 hubconf/forward 输出不一致，这里采用“尽量兼容”的加载策略：
    - repo_dir: 本地仓库路径（推荐，适配无网环境），需包含 hubconf.py
    - weights_path: 可选，本地权重（state_dict 或含 state_dict 的字典）
    - model_name: torch.hub 的 entrypoint 名称（不同仓库不同，需你确认）

    环境变量：
    - VGGT_REPO / VGGT_WEIGHTS / VGGT_MODEL
    """
    import torch

    repo_dir = repo_dir or os.getenv("VGGT_REPO")
    weights_path = weights_path or os.getenv("VGGT_WEIGHTS")
    model_name = model_name or os.getenv("VGGT_MODEL") or "vggt"

    if not repo_dir:
        raise ValueError("使用 VGG-T 需要提供 --vggt_repo 或设置环境变量 VGGT_REPO（本地仓库含 hubconf.py）")

    repo_path = Path(repo_dir).expanduser()
    if not repo_path.exists():
        raise FileNotFoundError(f"VGGT_REPO 路径不存在: {repo_path}")

    weight_file = Path(weights_path).expanduser() if weights_path else None
    if weight_file is not None and not weight_file.exists():
        raise FileNotFoundError(f"VGGT_WEIGHTS 路径不存在: {weight_file}")

    try:
        model = torch.hub.load(
            repo_or_dir=str(repo_path),
            model=model_name,
            source="local",
            trust_repo=True,
            skip_validation=True,
        )
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"加载 VGG-T 失败：请检查 --vggt_repo/--vggt_model 是否匹配该仓库的 hubconf.py（repo={repo_path}, model={model_name}）"
        ) from exc

    # 允许某些仓库返回 (model, transform/preprocess)
    preprocess = None
    if isinstance(model, (tuple, list)) and len(model) >= 1:
        if len(model) >= 2:
            preprocess = model[1]
        model = model[0]

    if weight_file is not None:
        _load_state_dict_robust(model, weight_file)

    model.eval().to(device)
    if compile_model and hasattr(torch, "compile"):
        try:
            model = torch.compile(model, mode="reduce-overhead")
            print("[优化] VGG-T 模型已编译加速")
        except Exception as e:  # noqa: BLE001
            print(f"[警告] VGG-T 编译失败，使用原始模型: {e}")

    return model, preprocess


def _preprocess_tensor_batch(images, device, input_norm: str = "imagenet", resize: int = 0):
    """将 PIL images -> torch.Tensor[B,3,H,W]（尽量通用）。"""
    import numpy as np
    import torch

    tensors = []
    for img in images:
        img_np = np.array(img.convert("RGB"), dtype=np.uint8)
        t = torch.from_numpy(img_np).to(device=device, dtype=torch.float32) / 255.0  # HWC
        t = t.permute(2, 0, 1).unsqueeze(0)  # 1,3,H,W
        tensors.append(t)
    batch = torch.cat(tensors, dim=0)

    if input_norm == "imagenet":
        mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        batch = (batch - mean) / std
    elif input_norm == "none":
        pass
    else:
        raise ValueError(f"不支持的 --vggt-input-norm: {input_norm}")

    if resize and resize > 0:
        batch = torch.nn.functional.interpolate(batch, size=(resize, resize), mode="bilinear", align_corners=False)

    return batch


def estimate_depth_vggt(image, vggt_model, device, preprocess=None, input_norm: str = "imagenet", resize: int = 0):
    """单张图：VGG-T 深度推理（通用适配）。"""
    depths = estimate_depth_vggt_batch(
        [image],
        vggt_model=vggt_model,
        device=device,
        preprocess=preprocess,
        input_norm=input_norm,
        resize=resize,
    )
    return depths[0]


def estimate_depth_vggt_batch(
    images,
    vggt_model,
    device,
    preprocess=None,
    input_norm: str = "imagenet",
    resize: int = 0,
):
    """
    批量：VGG-T 深度推理（通用适配）。
    约定输出：list[np.ndarray]，每张深度图 0..1 归一化，尺寸与原图一致。
    """
    import numpy as np
    import torch

    if len(images) == 0:
        return []

    sizes = [img.size for img in images]

    # 若仓库提供了 preprocess，优先用它（但形态不确定，只能尽量兼容）
    if preprocess is not None:
        try:
            batch = preprocess([img.convert("RGB") for img in images]).to(device)  # type: ignore[union-attr]
        except Exception:
            # fallback：走通用 tensor 预处理
            batch = _preprocess_tensor_batch(images, device=device, input_norm=input_norm, resize=resize)
    else:
        batch = _preprocess_tensor_batch(images, device=device, input_norm=input_norm, resize=resize)

    if device.type == "cuda":
        torch.cuda.synchronize()

    with torch.no_grad():
        pred = vggt_model(batch)
        pred = _standardize_depth_prediction(pred)

        # 允许输出 [B,1,h,w] / [B,h,w] / [1,h,w] 等
        if pred.dim() == 4 and pred.shape[1] == 1:
            pred = pred[:, 0, :, :]
        elif pred.dim() == 3:
            # [B,H,W] ok
            pass
        elif pred.dim() == 2:
            pred = pred.unsqueeze(0)
        else:
            raise RuntimeError(f"VGG-T 输出维度不符合预期: shape={tuple(pred.shape)}")

        # 插值回原图尺寸
        if len(set(sizes)) == 1:
            pred = torch.nn.functional.interpolate(
                pred.unsqueeze(1),
                size=sizes[0][::-1],
                mode="bicubic",
                align_corners=False,
            )[:, 0, :, :]
            preds = pred
        else:
            preds = []
            for p, sz in zip(pred, sizes):
                p2 = torch.nn.functional.interpolate(
                    p.unsqueeze(0).unsqueeze(0),
                    size=sz[::-1],
                    mode="bicubic",
                    align_corners=False,
                )[0, 0, :, :]
                preds.append(p2)
            preds = torch.stack(preds, dim=0)

        # 逐张归一化到 0..1
        out = []
        for i in range(preds.shape[0]):
            d = _normalize_depth_tensor(preds[i])
            out.append(d.cpu().numpy().astype(np.float32))

    if device.type == "cuda":
        torch.cuda.synchronize()

    return out


def estimate_depth(image, midas, transform, device):
    import numpy as np
    import torch

    img_np = np.array(image.convert("RGB"))
    input_batch = transform(img_np).to(device)

    if device.type == "cuda":
        torch.cuda.synchronize()

    with torch.no_grad():
        prediction = midas(input_batch)
        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=image.size[::-1],
            mode="bicubic",
            align_corners=False,
        ).squeeze()

    if device.type == "cuda":
        prediction_min = prediction.min()
        prediction_max = prediction.max()
        depth_gpu = (prediction - prediction_min) / (prediction_max - prediction_min + 1e-8)
        depth = depth_gpu.cpu().numpy().astype(np.float32)
        torch.cuda.synchronize()
        return depth

    depth = prediction.cpu().numpy()
    depth = depth - depth.min()
    depth = depth / (depth.max() + 1e-8)
    return depth.astype(np.float32)


def estimate_depth_batch(images, midas, transform, device):
    """批量处理多张图片的深度估计（同尺寸时真正批处理）"""
    import numpy as np
    import torch

    if len(images) == 0:
        return []

    img_nps = [np.array(img.convert("RGB")) for img in images]
    input_batches = [transform(img_np).to(device) for img_np in img_nps]
    sizes = [img.size for img in images]

    if device.type == "cuda":
        torch.cuda.synchronize()

    if len(set(sizes)) == 1:
        batch_tensor = torch.cat(input_batches, dim=0)
        with torch.no_grad():
            predictions = midas(batch_tensor)
            predictions = torch.nn.functional.interpolate(
                predictions.unsqueeze(1),
                size=sizes[0][::-1],
                mode="bicubic",
                align_corners=False,
            ).squeeze()

        if device.type == "cuda":
            depths: list[np.ndarray] = []
            if len(images) == 1:
                pred = predictions
                pred_min = pred.min()
                pred_max = pred.max()
                depth_gpu = (pred - pred_min) / (pred_max - pred_min + 1e-8)
                depths.append(depth_gpu.cpu().numpy().astype(np.float32))
            else:
                for pred in predictions:
                    pred_min = pred.min()
                    pred_max = pred.max()
                    depth_gpu = (pred - pred_min) / (pred_max - pred_min + 1e-8)
                    depths.append(depth_gpu.cpu().numpy().astype(np.float32))
            torch.cuda.synchronize()
            return depths

        if len(images) == 1:
            pred = predictions.cpu().numpy()
            pred = pred - pred.min()
            pred = pred / (pred.max() + 1e-8)
            return [pred.astype(np.float32)]

        depths = []
        for pred in predictions:
            pred_np = pred.cpu().numpy()
            pred_np = pred_np - pred_np.min()
            pred_np = pred_np / (pred_np.max() + 1e-8)
            depths.append(pred_np.astype(np.float32))
        return depths

    # 尺寸不同：逐个处理
    depths = []
    for input_batch, img_size in zip(input_batches, sizes):
        with torch.no_grad():
            prediction = midas(input_batch)
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=img_size[::-1],
                mode="bicubic",
                align_corners=False,
            ).squeeze()

        if device.type == "cuda":
            pred_min = prediction.min()
            pred_max = prediction.max()
            depth_gpu = (prediction - pred_min) / (pred_max - pred_min + 1e-8)
            depths.append(depth_gpu.cpu().numpy().astype(np.float32))
        else:
            depth = prediction.cpu().numpy()
            depth = depth - depth.min()
            depth = depth / (depth.max() + 1e-8)
            depths.append(depth.astype(np.float32))

    if device.type == "cuda":
        torch.cuda.synchronize()

    return depths


def depth_to_point_cloud(
    depth, color_img=None, depth_scale: float = 1.0
):
    import numpy as np
    import open3d as o3d

    h, w = depth.shape
    fx = fy = float(max(h, w))
    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0

    u = np.arange(w)
    v = np.arange(h)
    uu, vv = np.meshgrid(u, v)

    z = depth.reshape(-1) * float(depth_scale)
    x = (uu.reshape(-1) - cx) * z / fx
    y = (vv.reshape(-1) - cy) * z / fy
    pts = np.vstack((x, y, z)).T

    valid_mask = np.isfinite(pts).all(axis=1) & (z > 1e-4)
    pts = pts[valid_mask]

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)

    if color_img is not None:
        colors = color_img.reshape(-1, 3)[valid_mask]
        colors = colors.astype(np.float32) / 255.0
        pcd.colors = o3d.utility.Vector3dVector(colors)

    return pcd


def merge_point_clouds(pcds, align: bool = True):
    """合并多个点云，可选择是否进行 ICP 配准对齐"""
    import numpy as np
    import open3d as o3d

    if len(pcds) == 0:
        return o3d.geometry.PointCloud()
    if len(pcds) == 1:
        return pcds[0]

    valid_pcds = [p for p in pcds if len(p.points) > 0]
    if len(valid_pcds) == 0:
        return o3d.geometry.PointCloud()

    if not align:
        merged = o3d.geometry.PointCloud()
        pts = []
        colors = []
        for p in valid_pcds:
            pts.append(np.asarray(p.points))
            if p.has_colors():
                colors.append(np.asarray(p.colors))
        if pts:
            merged.points = o3d.utility.Vector3dVector(np.vstack(pts))
        if colors and len(colors) == len(pts):
            merged.colors = o3d.utility.Vector3dVector(np.vstack(colors))
        return merged

    # 以第一个点云为参考，其他点云对齐到它
    aligned_pcds: list[o3d.geometry.PointCloud] = [valid_pcds[0]]
    target_full = valid_pcds[0]

    for i in range(1, len(valid_pcds)):
        source_full = valid_pcds[i]

        # 使用降采样副本来估计变换（更快）
        source = source_full
        target = target_full
        if len(source.points) > 50000:
            source = source.voxel_down_sample(voxel_size=0.01)
        if len(target.points) > 50000:
            target = target.voxel_down_sample(voxel_size=0.01)

        source.estimate_normals()
        target.estimate_normals()

        threshold = 0.05
        reg_p2p = o3d.pipelines.registration.registration_icp(
            source,
            target,
            threshold,
            np.eye(4),
            o3d.pipelines.registration.TransformationEstimationPointToPoint(),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=50),
        )

        # Open3D 的 transform() 是原地操作且可能返回 None；这里显式 copy 再 transform
        source_transformed = o3d.geometry.PointCloud(source_full)
        source_transformed.transform(reg_p2p.transformation)
        aligned_pcds.append(source_transformed)

    merged = o3d.geometry.PointCloud()
    pts = []
    colors = []
    for p in aligned_pcds:
        pts.append(np.asarray(p.points))
        if p.has_colors():
            colors.append(np.asarray(p.colors))
    if pts:
        merged.points = o3d.utility.Vector3dVector(np.vstack(pts))
    if colors and len(colors) == len(pts):
        merged.colors = o3d.utility.Vector3dVector(np.vstack(colors))
    return merged


def save_depth_colormap(depth, path: Path) -> Path:
    import cv2
    import numpy as np

    depth_norm = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX)
    depth_uint8 = depth_norm.astype(np.uint8)
    depth_color = cv2.applyColorMap(depth_uint8, cv2.COLORMAP_JET)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), depth_color[:, :, ::-1])  # RGB
    return path


def save_point_cloud(pcd, path: Path) -> Path:
    import open3d as o3d

    path.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_point_cloud(str(path), pcd)
    return path


def run_pipeline(
    image_path: Path,
    save_dir: Path,
    device,
    midas_repo: str | None = None,
    midas_weights: str | None = None,
    depth_model: str = "midas",
    vggt_repo: str | None = None,
    vggt_weights: str | None = None,
    vggt_model: str | None = None,
    vggt_input_norm: str = "imagenet",
    vggt_resize: int = 0,
    depth_scale: float = 1.0,
    extract_features: bool = False,
    compile_models: bool = False,
):
    import numpy as np

    save_dir.mkdir(parents=True, exist_ok=True)
    image = open_image_rgb(image_path)

    if extract_features:
        vgg = load_vgg(device, compile_model=compile_models)
        feats = extract_vgg_features(vgg, image, device)
        print(f"VGG16 features shape: {tuple(feats.shape)}")

    if depth_model == "midas":
        midas, transform = load_midas(
            device, repo_dir=midas_repo, weights_path=midas_weights, compile_model=compile_models
        )
        depth = estimate_depth(image, midas, transform, device)
    elif depth_model == "vggt":
        vggt_net, vggt_pre = load_vggt(
            device, repo_dir=vggt_repo, weights_path=vggt_weights, model_name=vggt_model, compile_model=compile_models
        )
        depth = estimate_depth_vggt(
            image,
            vggt_model=vggt_net,
            device=device,
            preprocess=vggt_pre,
            input_norm=vggt_input_norm,
            resize=vggt_resize,
        )
    else:
        raise ValueError(f"不支持的 --depth-model: {depth_model}")

    depth_img = save_depth_colormap(depth, save_dir / "depth_colormap.png")
    pcd = depth_to_point_cloud(depth, color_img=np.array(image), depth_scale=depth_scale)
    pcd_path = save_point_cloud(pcd, save_dir / "point_cloud.ply")
    return depth_img, pcd_path


def run_pipeline_multi(
    image_paths: list[Path],
    save_dir: Path,
    device,
    midas_repo: str | None = None,
    midas_weights: str | None = None,
    depth_model: str = "midas",
    vggt_repo: str | None = None,
    vggt_weights: str | None = None,
    vggt_model: str | None = None,
    vggt_input_norm: str = "imagenet",
    vggt_resize: int = 0,
    depth_scale: float = 1.0,
    use_batch: bool = True,
    extract_features: bool = False,
    compile_models: bool = False,
    align_clouds: bool = True,
):
    import numpy as np

    save_dir.mkdir(parents=True, exist_ok=True)

    vgg = load_vgg(device, compile_model=compile_models) if extract_features else None

    if depth_model == "midas":
        midas, transform = load_midas(
            device, repo_dir=midas_repo, weights_path=midas_weights, compile_model=compile_models
        )
        vggt_net = None
        vggt_pre = None
    elif depth_model == "vggt":
        vggt_net, vggt_pre = load_vggt(
            device, repo_dir=vggt_repo, weights_path=vggt_weights, model_name=vggt_model, compile_model=compile_models
        )
        midas = None
        transform = None
    else:
        raise ValueError(f"不支持的 --depth-model: {depth_model}")

    def load_image(path: Path):
        return path, open_image_rgb(path)

    print(f"[优化] 并行加载 {len(image_paths)} 张图片...")
    with ThreadPoolExecutor(max_workers=4) as executor:
        loaded_images = list(executor.map(load_image, image_paths))

    images = [img for _, img in loaded_images]
    paths = [path for path, _ in loaded_images]
    depth_imgs: list[Path] = []
    pcds = []

    if use_batch and len(images) > 1:
        print(f"[优化] 批量处理 {len(images)} 张图片的深度估计...")
        start_time = time.time()
        if depth_model == "midas":
            depths = estimate_depth_batch(images, midas, transform, device)  # type: ignore[arg-type]
        else:
            depths = estimate_depth_vggt_batch(
                images,
                vggt_model=vggt_net,  # type: ignore[arg-type]
                device=device,
                preprocess=vggt_pre,
                input_norm=vggt_input_norm,
                resize=vggt_resize,
            )
        print(f"[优化] 批量深度估计耗时: {time.time() - start_time:.2f} 秒")

        for idx, (img_path, image, depth) in enumerate(zip(paths, images, depths)):
            if extract_features and vgg is not None:
                feats = extract_vgg_features(vgg, image, device)
                print(f"[Multi] VGG16 features shape ({img_path.name}): {tuple(feats.shape)}")

            depth_img_path = save_dir / f"depth_colormap_{idx}.png"
            depth_imgs.append(save_depth_colormap(depth, depth_img_path))
            pcds.append(depth_to_point_cloud(depth, color_img=np.array(image), depth_scale=depth_scale))
    else:
        for idx, (img_path, image) in enumerate(zip(paths, images)):
            if extract_features and vgg is not None:
                feats = extract_vgg_features(vgg, image, device)
                print(f"[Multi] VGG16 features shape ({img_path.name}): {tuple(feats.shape)}")

            if depth_model == "midas":
                depth = estimate_depth(image, midas, transform, device)  # type: ignore[arg-type]
            else:
                depth = estimate_depth_vggt(
                    image,
                    vggt_model=vggt_net,  # type: ignore[arg-type]
                    device=device,
                    preprocess=vggt_pre,
                    input_norm=vggt_input_norm,
                    resize=vggt_resize,
                )
            depth_img_path = save_dir / f"depth_colormap_{idx}.png"
            depth_imgs.append(save_depth_colormap(depth, depth_img_path))
            pcds.append(depth_to_point_cloud(depth, color_img=np.array(image), depth_scale=depth_scale))

    print("[优化] 合并点云...")
    merged_pcd = merge_point_clouds(pcds, align=align_clouds)
    merged_path = save_point_cloud(merged_pcd, save_dir / "point_cloud_merged.ply")
    return depth_imgs, merged_path


def build_gradio_interface(
    device,
    midas_repo: str | None = None,
    midas_weights: str | None = None,
    compile_models: bool = False,
):
    import cv2
    import gradio as gr
    import numpy as np

    midas, transform = load_midas(device, repo_dir=midas_repo, weights_path=midas_weights, compile_model=compile_models)

    def infer(
        files: list[str],
        depth_model: str,
        vggt_repo: str,
        vggt_model: str,
        vggt_weights: str,
        align_clouds: bool = True,
        use_batch: bool = True,
    ):
        if not files:
            raise ValueError("请至少上传一张图片")

        ts = int(time.time() * 1000)
        out_dir = Path("outputs") / f"gradio_{ts}"
        out_dir.mkdir(parents=True, exist_ok=True)

        def load_img(f: str):
            p = Path(f)
            pil_img = open_image_rgb(p)
            img_np = np.array(pil_img, dtype=np.uint8)
            return p, pil_img, img_np

        with ThreadPoolExecutor(max_workers=4) as executor:
            loaded_data = list(executor.map(load_img, files))

        images = [img for _, img, _ in loaded_data]
        img_nps = [img_np for _, _, img_np in loaded_data]
        file_paths = [p for p, _, _ in loaded_data]

        depth_imgs: list[str] = []
        pcds = []

        if depth_model == "vggt":
            # 注意：仅当用户选择 vggt 才加载（避免默认拉取额外依赖）
            vggt_net, vggt_pre = load_vggt(
                device,
                repo_dir=vggt_repo or None,
                weights_path=vggt_weights or None,
                model_name=vggt_model or None,
                compile_model=compile_models,
            )
        else:
            vggt_net, vggt_pre = None, None

        if use_batch and len(images) > 1:
            print(f"[Gradio] 批量处理 {len(images)} 张图片...")
            if depth_model == "midas":
                depths = estimate_depth_batch(images, midas, transform, device)
            else:
                depths = estimate_depth_vggt_batch(
                    images,
                    vggt_model=vggt_net,
                    device=device,
                    preprocess=vggt_pre,
                )
            for idx, (_p, img_np, depth) in enumerate(zip(file_paths, img_nps, depths)):
                depth_path = save_depth_colormap(depth, out_dir / f"depth_colormap_{idx}.png")
                depth_imgs.append(str(depth_path))
                pcds.append(depth_to_point_cloud(depth, color_img=img_np, depth_scale=1.0))
        else:
            for idx, (_p, pil_img, img_np) in enumerate(zip(file_paths, images, img_nps)):
                if depth_model == "midas":
                    depth = estimate_depth(pil_img, midas, transform, device)
                else:
                    depth = estimate_depth_vggt(
                        pil_img,
                        vggt_model=vggt_net,
                        device=device,
                        preprocess=vggt_pre,
                    )
                depth_path = save_depth_colormap(depth, out_dir / f"depth_colormap_{idx}.png")
                depth_imgs.append(str(depth_path))
                pcds.append(depth_to_point_cloud(depth, color_img=img_np, depth_scale=1.0))

        merged = merge_point_clouds(pcds, align=align_clouds)
        merged_path = save_point_cloud(merged, out_dir / "point_cloud_merged.ply")

        depth_imgs_np = [cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB) for p in depth_imgs]
        return depth_imgs_np, str(merged_path.resolve())

    iface = gr.Interface(
        fn=infer,
        inputs=[
            gr.Files(file_count="multiple", type="filepath", label="上传多张图片"),
            gr.Dropdown(choices=["midas", "vggt"], value="midas", label="深度模型", info="midas=MiDaS；vggt=VGG-T（需提供本地仓库/模型名/权重）"),
            gr.Textbox(value=os.getenv("VGGT_REPO", ""), label="VGGT_REPO（本地仓库）", placeholder="例如 D:\\models\\VGGT（含 hubconf.py）"),
            gr.Textbox(value=os.getenv("VGGT_MODEL", "vggt"), label="VGGT_MODEL（torch.hub entrypoint）", placeholder="例如 vggt / vggt_depth 等"),
            gr.Textbox(value=os.getenv("VGGT_WEIGHTS", ""), label="VGGT_WEIGHTS（可选权重）", placeholder="例如 D:\\models\\VGGT\\checkpoints\\xxx.pt"),
            gr.Checkbox(value=True, label="点云配准对齐（ICP）", info="启用后会对多张图片的点云进行配准对齐"),
            gr.Checkbox(value=True, label="批量处理加速", info="启用批量处理可显著加速多图处理"),
        ],
        outputs=[
            gr.Gallery(label="深度图预览"),
            gr.Model3D(label="合并点云（PLY）"),
        ],
        title="基于 VGG16 + MiDaS 的多视图 3D 重建",
        description="MiDaS 深度估计 → 点云生成 → 多图点云合并（可选 ICP 对齐）。",
    )
    return iface


def parse_args():
    parser = argparse.ArgumentParser(description="单张/多张图像深度估计与点云生成")
    parser.add_argument("--image", type=str, help="输入图像路径")
    parser.add_argument("--images", type=str, nargs="+", help="多张图像路径（空格分隔）")
    parser.add_argument("--save_dir", type=str, default="outputs", help="输出目录")
    parser.add_argument("--gradio", action="store_true", help="启动 Gradio 界面")
    parser.add_argument("--midas_repo", type=str, default=os.getenv("MIDAS_REPO"), help="本地 MiDaS 仓库路径（含 hubconf.py）")
    parser.add_argument("--midas_weights", type=str, default=os.getenv("MIDAS_WEIGHTS"), help="本地 MiDaS 权重路径，如 dpt_hybrid_384.pt")
    parser.add_argument(
        "--depth-model",
        type=str,
        default="midas",
        choices=["midas", "vggt"],
        help="深度模型：midas=MiDaS；vggt=VGG-T（需 --vggt_repo/--vggt_model，可选 --vggt_weights）",
    )
    parser.add_argument("--vggt_repo", type=str, default=os.getenv("VGGT_REPO"), help="本地 VGG-T 仓库路径（含 hubconf.py）")
    parser.add_argument("--vggt_model", type=str, default=os.getenv("VGGT_MODEL"), help="torch.hub 的 VGG-T entrypoint 名称（随仓库不同）")
    parser.add_argument("--vggt_weights", type=str, default=os.getenv("VGGT_WEIGHTS"), help="VGG-T 权重路径（可选）")
    parser.add_argument(
        "--vggt-input-norm",
        type=str,
        default="imagenet",
        choices=["imagenet", "none"],
        help="VGG-T 输入归一化方式（通用适配器）：imagenet 或 none",
    )
    parser.add_argument(
        "--vggt-resize",
        type=int,
        default=0,
        help="VGG-T 输入强制缩放到固定正方形尺寸（0 表示不缩放；某些模型需要如 384）",
    )
    parser.add_argument("--depth_scale", type=float, default=1.0, help="深度缩放系数，放大可让点云更鼓起")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="推理设备：auto 优先用 CUDA，可指定 cpu/cuda",
    )
    parser.add_argument("--batch", action="store_true", default=True, help="启用批量处理加速（默认开启）")
    parser.add_argument("--no-batch", dest="batch", action="store_false", help="禁用批量处理（逐张处理）")
    parser.add_argument("--align", action="store_true", default=True, help="启用 ICP 配准对齐（默认开启）")
    parser.add_argument("--no-align", dest="align", action="store_false", help="禁用 ICP 配准对齐")
    parser.add_argument("--extract-features", action="store_true", help="提取并打印 VGG16 特征（会略微减慢速度）")
    parser.add_argument("--compile", action="store_true", help="使用 torch.compile 编译模型加速（PyTorch 2.0+）")
    return parser.parse_args()


def main():
    args = parse_args()
    device = pick_device(args.device)

    import torch

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        gpu_name = torch.cuda.get_device_name(0)
        print(f"Using device: CUDA ({gpu_name})")
    else:
        print("Using device: CPU")

    if args.gradio:
        iface = build_gradio_interface(
            device, midas_repo=args.midas_repo, midas_weights=args.midas_weights, compile_models=args.compile
        )
        iface.launch()
        return

    if args.images:
        image_paths = [Path(p) for p in args.images]
        save_dir = Path(args.save_dir)
        depth_imgs, pcd_path = run_pipeline_multi(
            image_paths,
            save_dir,
            device,
            midas_repo=args.midas_repo,
            midas_weights=args.midas_weights,
            depth_model=args.depth_model,
            vggt_repo=args.vggt_repo,
            vggt_weights=args.vggt_weights,
            vggt_model=args.vggt_model,
            vggt_input_norm=args.vggt_input_norm,
            vggt_resize=args.vggt_resize,
            depth_scale=args.depth_scale,
            use_batch=args.batch,
            extract_features=args.extract_features,
            compile_models=args.compile,
            align_clouds=args.align,
        )
        print(f"深度图已保存至: {[str(p) for p in depth_imgs]}")
        print(f"合并点云已保存至: {pcd_path}")
        return

    if not args.image:
        raise ValueError("需提供 --image 或 --images，或使用 --gradio")

    image_path = Path(args.image)
    save_dir = Path(args.save_dir)
    depth_img, pcd_path = run_pipeline(
        image_path,
        save_dir,
        device,
        midas_repo=args.midas_repo,
        midas_weights=args.midas_weights,
        depth_model=args.depth_model,
        vggt_repo=args.vggt_repo,
        vggt_weights=args.vggt_weights,
        vggt_model=args.vggt_model,
        vggt_input_norm=args.vggt_input_norm,
        vggt_resize=args.vggt_resize,
        depth_scale=args.depth_scale,
        extract_features=args.extract_features,
        compile_models=args.compile,
    )
    print(f"深度图已保存至: {depth_img}")
    print(f"点云已保存至: {pcd_path}")


if __name__ == "__main__":
    main()


