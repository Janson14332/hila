import argparse
import copy
import os
import os.path as osp
import time
import torch
import torch.nn.functional as F
from collections import defaultdict
from PIL import Image
import numpy as np

import mmcv as mmcv
from mmcv.runner import init_dist
from mmcv.utils import Config, DictAction, get_git_hash

from mmseg import __version__
from mmseg.apis import set_random_seed, train_segmentor
from mmseg.datasets import build_dataset
from mmseg.models import build_segmentor
from mmseg.utils import collect_env, get_root_logger

print("GPU DEBUG", torch.cuda.device_count())


class DynamicTokenPruner:
    """针对SegFormer-MIT-B1优化的Token修剪器（修复蒙版错位）"""

    def __init__(self, pruning_ratio=0.3, vis_dir='token_merge_vis'):
        self.pruning_ratio = pruning_ratio
        self.vis_dir = vis_dir
        os.makedirs(osp.join(vis_dir, 'merge_masks'), exist_ok=True)
        self.vis_counter = defaultdict(int)
        # MIT-B1模型各stage的下采样倍数（固定值，从模型结构获取）
        self.stage_strides = [4, 8, 16, 32]  # 第0-3阶段的下采样倍数

    def forward(self, x, token_labels, target_classes, img_path=None, stage=0, img_metas=None):
        """
        x: 输入特征 (batch_size, num_stage_tokens, embed_dim)
        token_labels: 当前stage的Token标签
        img_metas: 图像元信息（包含原始尺寸、padding等）
        """
        batch_size, num_stage_tokens, embed_dim = x.shape
        merge_records = []
        target_mask = torch.stack([token_labels == c for c in target_classes]).any(dim=0)
        non_target_mask = ~target_mask

        merged_list = []
        for b in range(batch_size):
            # 提取目标/非目标Token
            target_tokens = x[b][target_mask[b]]
            non_target_tokens = x[b][non_target_mask[b]]
            num_target = len(target_tokens)

            # 合并目标Token
            if num_target > 0:
                num_keep = max(1, int(num_target * (1 - self.pruning_ratio)))
                token_var = torch.var(target_tokens, dim=-1)
                _, top_idx = torch.topk(token_var, k=num_keep, dim=0)
                keep_target = target_tokens[top_idx]
                discard_target = target_tokens[~torch.isin(torch.arange(num_target, device=x.device), top_idx)]
                merged_target = torch.mean(discard_target, dim=0, keepdim=True) if len(
                    discard_target) > 0 else torch.zeros(0, embed_dim, device=x.device)
                merged = torch.cat([keep_target, merged_target, non_target_tokens], dim=0)
            else:
                merged = non_target_tokens
                keep_target = torch.zeros(0, embed_dim, device=x.device)
                discard_target = torch.zeros(0, embed_dim, device=x.device)
                num_keep = 0

            merge_records.append({
                'batch_idx': b, 'stage': stage,
                'num_stage_tokens': num_stage_tokens,
                'num_merged': len(discard_target)
            })

            # 可视化（每100样本一次）
            if img_path is not None and (self.vis_counter[img_path[b]] % 100 == 0) and img_metas is not None:
                self.visualize_merge(
                    img_path=img_path[b],
                    token_labels=token_labels[b],
                    target_mask=target_mask[b],
                    keep_idx=top_idx if num_target > 0 else [],
                    stage=stage,
                    batch_idx=b,
                    num_stage_tokens=num_stage_tokens,
                    img_meta=img_metas[b]  # 单张图像的元信息
                )
            self.vis_counter[img_path[b]] += 1
            merged_list.append(merged)

        # 统一批次尺寸
        max_len = max([len(m) for m in merged_list])
        padded = [torch.cat([m, torch.zeros(max_len - len(m), embed_dim, device=x.device)], dim=0) for m in merged_list]
        return torch.stack(padded, dim=0), merge_records

    def visualize_merge(self, img_path, token_labels, target_mask, keep_idx, stage, batch_idx, num_stage_tokens,
                        img_meta):
        """
        基于图像元信息精确计算坐标，彻底修复蒙版错位
        img_meta: 包含原始图像尺寸、预处理信息的字典
        """
        # 1. 获取图像元信息（关键：从数据预处理中恢复坐标）
        ori_h, ori_w = img_meta['ori_shape'][:2]  # 原始图像尺寸（未预处理）
        pad_h, pad_w = img_meta['pad_shape'][:2]  # 填充后的尺寸
        img_shape = img_meta['img_shape'][:2]  # 缩放后的尺寸（模型输入）
        flip = img_meta.get('flip', False)  # 是否翻转
        flip_direction = img_meta.get('flip_direction', 'horizontal')  # 翻转方向

        # 2. 加载原始图像
        img = Image.open(img_path).convert('RGB')
        img_np = np.array(img)
        img_h, img_w = img_np.shape[:2]

        # 3. 计算当前stage的特征图尺寸和下采样倍数
        stride = self.stage_strides[stage]  # MIT-B1的stage下采样倍数
        feat_h = img_shape[0] // stride  # 特征图高度 = 模型输入高度 / 下采样倍数
        feat_w = img_shape[1] // stride  # 特征图宽度 = 模型输入宽度 / 下采样倍数
        num_tokens = feat_h * feat_w

        # 4. 生成Token的空间坐标 (th, tw)
        token_coords = [(i // feat_w, i % feat_w) for i in range(num_tokens)]

        # 5. 区分不同类型的Token
        target_token_indices = torch.where(target_mask)[0].cpu().numpy()
        non_target_token_indices = torch.where(~target_mask)[0].cpu().numpy()

        # 6. 创建与预处理后尺寸匹配的蒙版
        mask = np.zeros((img_shape[0], img_shape[1], 3), dtype=np.uint8)
        for i in range(num_tokens):
            th, tw = token_coords[i]  # Token在特征图中的坐标

            # 核心修复：基于下采样倍数计算精确坐标
            # 例：stage 0的stride=4 → 每个Token对应4x4像素
            y1 = th * stride
            y2 = (th + 1) * stride
            x1 = tw * stride
            x2 = (tw + 1) * stride

            # 限制在有效图像区域（去除填充部分）
            y1 = max(0, min(y1, img_shape[0]))
            y2 = max(0, min(y2, img_shape[0]))
            x1 = max(0, min(x1, img_shape[1]))
            x2 = max(0, min(x2, img_shape[1]))

            # 绘制蒙版
            if i in target_token_indices:
                # 绿色：目标类别中被保留的Token
                if len(keep_idx) > 0 and (i - target_token_indices[0]) in keep_idx.cpu().numpy():
                    mask[y1:y2, x1:x2, 1] = 255
                # 红色：目标类别中被合并的Token
                else:
                    mask[y1:y2, x1:x2, 0] = 255
            # 蓝色：非目标类别Token
            else:
                mask[y1:y2, x1:x2, 2] = 255

        # 7. 反向补偿数据预处理（关键步骤）
        # 7.1 移除填充区域
        mask = mask[:img_shape[0], :img_shape[1]]
        # 7.2 反向翻转
        if flip:
            if flip_direction == 'horizontal':
                mask = np.fliplr(mask)
            elif flip_direction == 'vertical':
                mask = np.flipud(mask)
        # 7.3 缩放到原始图像尺寸
        mask = Image.fromarray(mask).resize((ori_w, ori_h), Image.BILINEAR)
        mask = np.array(mask)

        # 8. 叠加蒙版到原始图像
        overlay = (img_np * 0.7 + mask * 0.3).astype(np.uint8)

        # 9. 保存结果
        img_name = osp.basename(img_path).split('.')[0]
        save_path = osp.join(self.vis_dir, 'merge_masks', f'{img_name}_stage{stage}_batch{batch_idx}.png')
        Image.fromarray(overlay).save(save_path)
        print(f"蒙版已保存: {save_path}")

    def get_valid_shape(self, num_tokens):
        sqrt_n = int(num_tokens ** 0.5)
        for h in range(sqrt_n, 0, -1):
            if num_tokens % h == 0:
                return h, num_tokens // h
        return 1, num_tokens


def modify_model_for_token_merge(model, tome_ratio, target_classes, vis_dir, logger):
    """
    修改模型以支持Token合并（MIT-B1专用）
    """
    if 'MixVisionTransformer' not in model.backbone.__class__.__name__:
        logger.warning("模型可能不是SegFormer，Token合并功能可能受限")
        return model

    orig_forward = model.backbone.forward
    pruner = DynamicTokenPruner(pruning_ratio=tome_ratio, vis_dir=vis_dir)

    def new_forward(x, data_samples=None):
        outs = orig_forward(x)  # 原始backbone输出
        new_outs = []
        img_paths = [sample.img_path for sample in data_samples] if data_samples else None
        img_metas = [sample.metainfo for sample in data_samples] if data_samples else None  # 获取图像元信息

        if model.training and data_samples is not None:
            # 检查是否包含目标类别
            has_target = False
            for sample in data_samples:
                seg_map = sample.gt_sem_seg.data
                if torch.stack([seg_map == c for c in target_classes]).any():
                    has_target = True
                    break
            if not has_target:
                return outs

            # 为每个stage生成匹配的Token标签
            stage_token_labels = []
            for stage, out in enumerate(outs):
                # 获取当前stage的下采样倍数（MIT-B1专用）
                stride = pruner.stage_strides[stage]
                feat_h, feat_w = out.shape[2:]

                # 生成与当前stage匹配的Token标签
                token_labels = []
                for sample in data_samples:
                    seg_map = sample.gt_sem_seg.data
                    # 下采样到当前stage的特征图尺寸（使用与模型一致的下采样方式）
                    seg_down = F.interpolate(
                        seg_map.unsqueeze(0).float(),
                        size=(feat_h, feat_w),
                        mode='nearest'
                    ).squeeze(0).long()
                    token_labels.append(seg_down.flatten())
                stage_token_labels.append(torch.stack(token_labels, dim=0))

        # 处理每个stage的Token合并
        for stage, out in enumerate(outs):
            if model.training and data_samples is not None and has_target:
                b, c, feat_h, feat_w = out.shape
                tokens = out.flatten(2).permute(0, 2, 1)  # (B, num_tokens, C)

                # 应用合并（传入图像元信息用于坐标计算）
                merged_tokens, merge_records = pruner.forward(
                    tokens,
                    token_labels=stage_token_labels[stage],
                    target_classes=target_classes,
                    img_path=img_paths,
                    stage=stage,
                    img_metas=img_metas  # 传递元信息
                )

                # 转换回特征图
                new_num = merged_tokens.shape[1]
                new_h, new_w = pruner.get_valid_shape(new_num)
                merged_feat = merged_tokens.permute(0, 2, 1).reshape(b, c, new_h, new_w)
                if merged_feat.shape[2:] != (feat_h, feat_w):
                    merged_feat = F.interpolate(merged_feat, size=(feat_h, feat_w), mode='bilinear')
                new_outs.append(merged_feat)
            else:
                new_outs.append(out)

        return tuple(new_outs)

    # 重写模型方法
    def new_extract_feat(inputs, data_samples=None):
        return new_forward(inputs, data_samples)

    model.extract_feat = new_extract_feat

    def new_loss(inputs, data_samples):
        x = model.extract_feat(inputs, data_samples)
        return model.decode_head.loss(x, data_samples, train_cfg=model.train_cfg)

    model.loss = new_loss

    logger.info(f"已启用MIT-B1 Token合并: 类别={target_classes}, 比例={tome_ratio}")
    return model


def parse_args():
    parser = argparse.ArgumentParser(description='Train a segmentor with optional token merging')
    parser.add_argument('config', help='train config file path')
    parser.add_argument('--work-dir', help='the dir to save logs and models')
    parser.add_argument(
        '--load-from', help='the checkpoint file to load weights from')
    parser.add_argument(
        '--resume-from', help='the checkpoint file to resume from')
    parser.add_argument(
        '--no-validate',
        action='store_true',
        help='whether not to evaluate the checkpoint during training')
    group_gpus = parser.add_mutually_exclusive_group()
    group_gpus.add_argument(
        '--gpus',
        type=int,
        help='number of gpus to use '
             '(only applicable to non-distributed training)')
    group_gpus.add_argument(
        '--gpu-ids',
        type=int,
        nargs='+',
        help='ids of gpus to use '
             '(only applicable to non-distributed training)')
    parser.add_argument('--seed', type=int, default=1, help='random seed')
    parser.add_argument(
        '--deterministic',
        action='store_true',
        help='whether to set deterministic options for CUDNN backend.')
    parser.add_argument(
        '--options', nargs='+', action=DictAction, help='custom options')
    parser.add_argument(
        '--launcher',
        choices=['none', 'pytorch', 'slurm', 'mpi'],
        default='none',
        help='job launcher')
    parser.add_argument('--local_rank', type=int, default=0)

    # Token合并相关参数
    parser.add_argument(
        '--enable-token-merge',
        action='store_true',
        help='Enable token merging for SegFormer-MIT-B1')
    parser.add_argument(
        '--tome-ratio',
        type=float,
        default=0.3,
        help='Token merging ratio (default: 0.3)')
    parser.add_argument(
        '--target-classes',
        type=int,
        nargs='+',
        default=[4],
        help='Target classes for token merging (default: [4])')
    parser.add_argument(
        '--vis-dir',
        default='token_merge_vis',
        help='Directory for token merge visualization')

    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)

    return args


def main():
    args = parse_args()

    cfg = Config.fromfile(args.config)
    if args.options is not None:
        cfg.merge_from_dict(args.options)
    # set cudnn_benchmark
    if cfg.get('cudnn_benchmark', False):
        torch.backends.cudnn.benchmark = True

    # work_dir is determined in this priority: CLI > segment in file > filename
    if args.work_dir is not None:
        # update configs according to CLI args if args.work_dir is not None
        cfg.work_dir = args.work_dir
    elif cfg.get('work_dir', None) is None:
        # use config filename as default work_dir if cfg.work_dir is None
        cfg.work_dir = osp.join('./work_dirs',
                                osp.splitext(osp.basename(args.config))[0])
    if args.load_from is not None:
        cfg.load_from = args.load_from
    if args.resume_from is not None:
        cfg.resume_from = args.resume_from
    if args.gpu_ids is not None:
        cfg.gpu_ids = args.gpu_ids
    else:
        cfg.gpu_ids = range(1) if args.gpus is None else range(args.gpus)

    # init distributed env first, since logger depends on the dist info.
    if args.launcher == 'none':
        distributed = False
    else:
        distributed = True
        init_dist(args.launcher, **cfg.dist_params)

    # create work_dir
    mmcv.mkdir_or_exist(osp.abspath(cfg.work_dir))
    # dump config
    cfg.dump(osp.join(cfg.work_dir, osp.basename(args.config)))
    # init the logger before other steps
    timestamp = time.strftime('%Y%m%d_%H%M%S', time.localtime())
    log_file = osp.join(cfg.work_dir, f'{timestamp}.log')
    logger = get_root_logger(log_file=log_file, log_level=cfg.log_level)

    # init the meta dict to record some important information such as
    # environment info and seed, which will be logged
    meta = dict()
    # log env info
    env_info_dict = collect_env()
    env_info = '\n'.join([f'{k}: {v}' for k, v in env_info_dict.items()])
    dash_line = '-' * 60 + '\n'
    logger.info('Environment info:\n' + dash_line + env_info + '\n' +
                dash_line)
    meta['env_info'] = env_info

    # log some basic info
    logger.info(f'Distributed training: {distributed}')
    logger.info(f'Config:\n{cfg.pretty_text}')

    # set random seeds
    if args.seed is not None:
        logger.info(f'Set random seed to {args.seed}, deterministic: '
                    f'{args.deterministic}')
        set_random_seed(args.seed, deterministic=args.deterministic)
    cfg.seed = args.seed
    meta['seed'] = args.seed
    meta['exp_name'] = osp.basename(args.config)

    model = build_segmentor(
        cfg.model,
        train_cfg=cfg.get('train_cfg'),
        test_cfg=cfg.get('test_cfg'))

    # 应用Token合并功能（如果启用）
    if args.enable_token_merge:
        logger.info("Token merging is enabled")
        # 创建可视化目录
        vis_dir = osp.join(cfg.work_dir, args.vis_dir)
        os.makedirs(vis_dir, exist_ok=True)

        model = modify_model_for_token_merge(
            model=model,
            tome_ratio=args.tome_ratio,
            target_classes=args.target_classes,
            vis_dir=vis_dir,
            logger=logger
        )

        # 记录Token合并配置到meta
        meta['token_merge'] = {
            'enabled': True,
            'ratio': args.tome_ratio,
            'target_classes': args.target_classes,
            'vis_dir': vis_dir
        }
    else:
        logger.info("Token merging is disabled")
        meta['token_merge'] = {'enabled': False}

    # logger.info(model)

    datasets = [build_dataset(cfg.data.train)]

    if len(cfg.workflow) == 2:
        val_dataset = copy.deepcopy(cfg.data.val)
        val_dataset.pipeline = cfg.data.train.pipeline
        datasets.append(build_dataset(val_dataset))
    if cfg.checkpoint_config is not None:
        # save mmseg version, config file content and class names in
        # checkpoints as meta data
        cfg.checkpoint_config.meta = dict(
            mmseg_version=f'{__version__}+{get_git_hash()[:7]}',
            config=cfg.pretty_text,
            CLASSES=datasets[0].CLASSES,
            PALETTE=datasets[0].PALETTE,
            **meta.get('token_merge', {})  # 添加Token合并信息到checkpoint
        )
    # add an attribute for visualization convenience
    model.CLASSES = datasets[0].CLASSES
    train_segmentor(
        model,
        datasets,
        cfg,
        distributed=distributed,
        validate=(not args.no_validate),
        timestamp=timestamp,
        meta=meta)

    # 如果有wandb，调用finish
    try:
        import wandb
        wandb.finish()
    except:
        pass  # 如果没有安装wandb或没有初始化，忽略


if __name__ == '__main__':
    main()