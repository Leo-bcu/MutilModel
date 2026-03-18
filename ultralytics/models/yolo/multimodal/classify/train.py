# Ultralytics YOLO, AGPL-3.0 license

"""
多模态分类训练器

本模块提供多模态分类任务的训练器，支持 RGB+X 模态的图像分类训练。
采用 YAML 配置 + txt 标签文件的数据管理范式，与检测任务保持一致。
"""

from copy import copy
from typing import Any, Dict, Optional

import torch

from ultralytics.data import YOLOMultiModalClassifyDataset, build_dataloader
from ultralytics.data.utils import check_det_dataset
from ultralytics.engine.trainer import BaseTrainer
from ultralytics.models import yolo
from ultralytics.nn.tasks import ClassificationModel
from ultralytics.utils import DEFAULT_CFG, LOGGER, RANK
from ultralytics.utils.plotting import plot_images, plot_results
from ultralytics.utils.torch_utils import is_parallel, strip_optimizer


class MultiModalClassificationTrainer(BaseTrainer):
    """
    多模态分类训练器

    继承 BaseTrainer，集成多模态数据加载和训练流程，
    支持 RGB+X 模态的图像分类任务。

    Attributes:
        model: 分类模型
        data: 数据集配置字典
        loss_names: 损失项名称列表
        modality: 当前训练模态（None=双模态，'rgb'/'depth'等=单模态）

    Methods:
        get_model: 返回配置好的分类模型
        build_dataset: 构建多模态分类数据集
        get_dataloader: 返回数据加载器
        get_validator: 返回验证器

    Examples:
        >>> from ultralytics.models.yolo.multimodal.classify import MultiModalClassificationTrainer
        >>> trainer = MultiModalClassificationTrainer(overrides={"data": "mm_cls.yaml"})
        >>> trainer.train()
    """

    def __init__(
        self,
        cfg=DEFAULT_CFG,
        overrides: Optional[Dict[str, Any]] = None,
        _callbacks=None
    ):
        """
        初始化多模态分类训练器

        Args:
            cfg: 默认配置
            overrides: 配置覆盖
            _callbacks: 回调函数列表
        """
        if overrides is None:
            overrides = {}
        overrides["task"] = "classify"

        # 默认图像尺寸
        if overrides.get("imgsz") is None:
            overrides["imgsz"] = 224

        # 预先初始化模态属性：BaseTrainer.__init__ 内会调用 self.get_dataset()，需要先具备该字段
        self.modality = overrides.get("modality", None)
        self.is_dual_modal = self.modality is None

        super().__init__(cfg, overrides, _callbacks)

        # 以最终 args 为准（允许通过 cfg/CLI 覆盖）
        self.modality = getattr(self.args, "modality", self.modality)
        self.is_dual_modal = self.modality is None

        # 日志
        if self.modality:
            LOGGER.info(f"初始化 MultiModalClassificationTrainer - 单模态训练: {self.modality}-only")
        else:
            LOGGER.info("初始化 MultiModalClassificationTrainer - 双模态训练")

    def get_dataset(self):
        """
        获取数据集配置

        使用 check_det_dataset 解析 YAML 配置文件，
        与检测任务保持一致的数据管理范式。
        """
        # BaseTrainer.__init__ 已创建 self.args，此处统一确定模态（避免 __init__ 时序问题）
        self.modality = getattr(self.args, "modality", getattr(self, "modality", None))
        self.is_dual_modal = self.modality is None

        # 使用检测任务的数据集解析（支持 YAML 格式）
        self.data = check_det_dataset(self.args.data)

        # 确保必要字段存在
        if "nc" not in self.data:
            self.data["nc"] = len(self.data.get("names", {}))

        # 计算通道数
        self._calculate_channels()

        # BaseTrainer.__init__ 会用返回值覆盖 self.data，必须显式返回
        return self.data

    def _calculate_channels(self):
        """计算输入通道数"""
        xch = self.data.get("Xch", 3)

        if self.modality:
            # 单模态训练
            self.data["channels"] = 3
        else:
            # 双模态训练
            self.data["channels"] = 3 + xch

        LOGGER.info(f"输入通道数: {self.data['channels']} (Xch={xch})")

    def set_model_attributes(self):
        """设置模型的类别名称"""
        self.model.names = self.data["names"]

    def get_model(self, cfg=None, weights=None, verbose: bool = True):
        """
        返回配置好的分类模型

        Args:
            cfg: 模型配置
            weights: 预训练权重
            verbose: 是否显示模型信息

        Returns:
            ClassificationModel: 分类模型
        """
        model = ClassificationModel(
            cfg,
            nc=self.data["nc"],
            ch=self.data["channels"],
            verbose=verbose and RANK == -1
        )

        if weights:
            model.load(weights)

        # 初始化参数
        for m in model.modules():
            if not self.args.pretrained and hasattr(m, "reset_parameters"):
                m.reset_parameters()
            if isinstance(m, torch.nn.Dropout) and self.args.dropout:
                m.p = self.args.dropout

        # 确保所有参数可训练
        for p in model.parameters():
            p.requires_grad = True

        return model

    def setup_model(self):
        """
        加载或创建模型

        Returns:
            模型检查点（如果有）
        """
        import torchvision

        if str(self.model) in torchvision.models.__dict__:
            # 使用 torchvision 预训练模型
            self.model = torchvision.models.__dict__[self.model](
                weights="IMAGENET1K_V1" if self.args.pretrained else None
            )
            ckpt = None
        else:
            ckpt = super().setup_model()

        # 调整输出层
        ClassificationModel.reshape_outputs(self.model, self.data["nc"])
        return ckpt

    def build_dataset(self, img_path: str, mode: str = "train", batch=None):
        """
        构建多模态分类数据集

        Args:
            img_path: 图像路径
            mode: 模式（train/val/test）
            batch: 批次信息（未使用）

        Returns:
            YOLOMultiModalClassifyDataset: 多模态分类数据集
        """
        return YOLOMultiModalClassifyDataset(
            img_path=img_path,
            data=self.data,
            args=self.args,
            augment=mode == "train",
            prefix=mode
        )

    def get_dataloader(
        self,
        dataset_path: str,
        batch_size: int = 16,
        rank: int = 0,
        mode: str = "train"
    ):
        """
        返回数据加载器

        Args:
            dataset_path: 数据集路径
            batch_size: 批次大小
            rank: 进程排名（分布式训练）
            mode: 模式（train/val/test）

        Returns:
            DataLoader: 数据加载器
        """
        from ultralytics.utils.torch_utils import torch_distributed_zero_first

        with torch_distributed_zero_first(rank):
            dataset = self.build_dataset(dataset_path, mode)

        loader = build_dataloader(dataset, batch_size, self.args.workers, rank=rank)

        # 附加推理 transforms
        if mode != "train":
            if is_parallel(self.model):
                self.model.module.transforms = loader.dataset.torch_transforms
            else:
                self.model.transforms = loader.dataset.torch_transforms

        return loader

    def preprocess_batch(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """预处理批次数据"""
        batch["img"] = batch["img"].to(self.device)
        batch["cls"] = batch["cls"].to(self.device)
        return batch

    def progress_string(self) -> str:
        """返回训练进度字符串"""
        return ("\n" + "%11s" * (4 + len(self.loss_names))) % (
            "Epoch",
            "GPU_mem",
            *self.loss_names,
            "Instances",
            "Size",
        )

    def get_validator(self):
        """返回多模态分类验证器"""
        self.loss_names = ["loss"]

        from ultralytics.models.yolo.multimodal.classify.val import (
            MultiModalClassificationValidator
        )

        return MultiModalClassificationValidator(
            self.test_loader,
            self.save_dir,
            args=copy(self.args),
            _callbacks=self.callbacks
        )

    def label_loss_items(
        self,
        loss_items: Optional[torch.Tensor] = None,
        prefix: str = "train"
    ):
        """返回带标签的损失字典"""
        keys = [f"{prefix}/{x}" for x in self.loss_names]
        if loss_items is None:
            return keys
        loss_items = [round(float(loss_items), 5)]
        return dict(zip(keys, loss_items))

    def plot_metrics(self):
        """绘制指标图"""
        plot_results(file=self.csv, classify=True, on_plot=self.on_plot)

    def final_eval(self):
        """最终评估"""
        for f in self.last, self.best:
            if f.exists():
                strip_optimizer(f)
                if f is self.best:
                    LOGGER.info(f"\nValidating {f}...")
                    self.validator.args.data = self.args.data
                    self.validator.args.plots = self.args.plots
                    self.metrics = self.validator(model=f)
                    self.metrics.pop("fitness", None)
                    self.run_callbacks("on_fit_epoch_end")

        # 导出 LLM 友好的 JSON 格式验证结果
        from ultralytics.utils.llm_export import export_final_val_llm_json

        try:
            export_final_val_llm_json(self)
        except Exception as e:
            LOGGER.warning(f"LLM JSON export failed: {e}")

    def plot_training_samples(self, batch: Dict[str, torch.Tensor], ni: int):
        """绘制训练样本"""
        batch["batch_idx"] = torch.arange(len(batch["img"]))
        plot_images(
            images=batch["img"],
            batch_idx=batch["batch_idx"],
            cls=batch["cls"],
            fname=self.save_dir / f"train_batch{ni}.jpg",
            on_plot=self.on_plot,
        )
