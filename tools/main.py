"""Train the full PhysQuery model and evaluate its validation-selected checkpoint."""

import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import math
import yaml
import argparse
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from datetime import datetime
import logging

from phystllm.models.physt_llm import PhySTLLM
from phystllm.metrics import metric


# ============================================================================
# EMA (Exponential Moving Average of weights)
# ============================================================================
# 为什么加这个：你日志里的典型现象是"train loss 一路平滑下降、valid MAE 在
# 17.5–20 反复震荡刷不动最优"——这是权重轨迹在极小值附近抖动的表现。对权重做
# 指数滑动平均，等价于在权重空间做时间平滑，通常能把 valid 曲线的抖动抹平、拿到
# 比"某一步的瞬时权重"更好且更稳的模型。这是交通预测/时序基准上很可靠的一块
# "近乎免费"的提升(SWA/EMA 系)，且完全不改前向、不改任何张量形状，风险极低。
# 评估与最终 checkpoint 都用 EMA 权重；训练本身仍用原始权重继续走。
class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = float(decay)
        self.shadow = {}
        self.backup = {}
        self.register(model)

    def register(self, model):
        self.shadow = {n: p.detach().clone()
                       for n, p in model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def update(self, model):
        d = self.decay
        for n, p in model.named_parameters():
            if p.requires_grad and n in self.shadow:
                # shadow = d*shadow + (1-d)*param
                self.shadow[n].mul_(d).add_(p.detach(), alpha=1.0 - d)

    def store(self, model):
        """备份当前(训练用)权重，以便 eval 完再换回来。"""
        self.backup = {n: p.detach().clone()
                       for n, p in model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def copy_to(self, model):
        """把 EMA 权重写进模型(用于评估/保存)。"""
        for n, p in model.named_parameters():
            if p.requires_grad and n in self.shadow:
                p.data.copy_(self.shadow[n])

    @torch.no_grad()
    def restore(self, model):
        """评估结束后换回训练用权重。"""
        for n, p in model.named_parameters():
            if p.requires_grad and n in self.backup:
                p.data.copy_(self.backup[n])
        self.backup = {}


# ============================================================================
# Config loading / parsing (fixed)
# ============================================================================

def setup_logging(log_file):
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(message)s',
        handlers=[logging.FileHandler(log_file), logging.StreamHandler()],
    )
    return logging.getLogger(__name__)


def load_yaml(file_path):
    with open(file_path, 'r') as f:
        return yaml.safe_load(f)


def parse_args():
    parser = argparse.ArgumentParser(description='PhyST-LLM Training (fixed)')
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--tag', type=str, required=True, help='Experiment tag')
    parser.add_argument('--opts', nargs='+', help='Override config options, key=value')
    parser.add_argument('--dry_run', action='store_true',
                         help='Smoke-test the pipeline with tiny synthetic data (no real data needed)')
    return parser.parse_args()


def parse_value(value):
    """
    Robustly parse a string value into bool / int / float / str.

    IMPORTANT: uses Python's built-in int()/float() via try/except rather
    than manual character checks -- this is what correctly handles
    scientific notation like '1e-4' (which a naive
    `value.replace('.', '').isdigit()` check would miss, since after
    stripping the dot you're left with '1e-4' minus dot = '1e-4', which
    still contains the letter 'e' and fails `.isdigit()`).
    """
    if not isinstance(value, str):
        return value
    low = value.lower()
    if low == 'true':
        return True
    if low == 'false':
        return False
    if low in ('none', 'null'):
        return None
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        pass
    return value


def override_config(config, opts):
    """Override nested config keys from --opts key.subkey=value strings."""
    if opts is None:
        return config
    for opt in opts:
        key, value = opt.split('=', 1)
        keys = key.split('.')
        current = config
        for k in keys[:-1]:
            if k not in current or not isinstance(current[k], dict):
                current[k] = {}
            current = current[k]
        current[keys[-1]] = parse_value(value)
    return config


# Fields that MUST end up numeric regardless of how they were written in
# the YAML file or on the command line. This is a defensive second layer
# on top of parse_value(), so that even a stray unparsed string (e.g. from
# a future manual YAML edit using `1e-4` notation again) can't silently
# break the optimizer / training loop the way it did before.
_FLOAT_FIELDS = [
    ('train', 'lr'), ('train', 'weight_decay'), ('train', 'max_grad_norm'),
    ('train', 'mask_value'), ('train', 'koopman_loss_weight'),
    ('train', 'lr_factor'), ('train', 'lr_min'),
    ('train', 'lr_new'), ('train', 'lr_gpt2'),
    ('model', 'koopman_constraint_strength'), ('model', 'lora_dropout'),
    ('data', 'train_ratio'), ('data', 'valid_ratio'),
]
_INT_FIELDS = [
    ('train', 'epochs'), ('train', 'patience'), ('train', 'batch_size'),
    ('train', 'eval_batch_size'), ('train', 'lr_patience'), ('train', 'seed'),
    ('model', 'gpt2_layers'), ('model', 'hidden_dim'), ('model', 'num_last_u_layers'),
    ('model', 'koopman_dim'), ('model', 'koopman_hidden_dim'),
    ('data', 'input_len'), ('data', 'output_len'),
]


def sanitize_config(config):
    """Force-cast known numeric fields; ignore fields that aren't present."""
    for section, key in _FLOAT_FIELDS:
        if section in config and key in config[section]:
            try:
                config[section][key] = float(config[section][key])
            except (TypeError, ValueError):
                pass
    for section, key in _INT_FIELDS:
        if section in config and key in config[section]:
            try:
                config[section][key] = int(config[section][key])
            except (TypeError, ValueError):
                pass
    return config


def create_experiment_dir(base_dir, tag):
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    exp_dir = os.path.join(base_dir, f'{tag}_{timestamp}')
    os.makedirs(exp_dir, exist_ok=True)
    return exp_dir


# ============================================================================
# Data loading
# ============================================================================

def _default_ratio_for_dataset(dataset_name):
    """PEMS03/04/07/08(及其变体如 25pct) 用 6:2:2 —— STSGCN/ASTGNN 系列的标准划分。
    METR-LA / PEMS-BAY 用 7:1:2 —— DCRNN/GraphWaveNet 系列的标准划分。
    只在该数据集没有 index.npz 时才会用到这个比例。"""
    name = dataset_name.lower()
    if 'metr' in name or 'bay' in name:
        return 0.7, 0.1
    return 0.6, 0.2


def _try_load_index_npz(data_dir, dataset_name, input_len, output_len):
    """尝试加载官方 index.npz 划分文件。找不到或格式无法识别时返回 None，
    调用方会安全回退到按比例切分——不会因为格式猜错而崩溃或悄悄用错划分。

    已知的常见格式（按尝试顺序）：
      (a) 每个 split 是 (N,3) 数组，每行 [start, end, y_end]：
          history = data[start:end]（应有 end-start == input_len），
          future  = data[end:y_end]（应有 y_end-end == output_len）。
          这是 STEP / D2STGNN / BasicTS 等近期交通预测代码库的标准格式。
      (b) 每个 split 是 (N,2) 数组，每行 [start, end]：
          history = data[start:end]，future 紧接其后 output_len 步。
      (c) 每个 split 是 (2,) 或 (1,2)：只给了这个 split 覆盖的原始时间范围
          [start, end)，需要在这段范围内自己滑窗（等价于官方划分只是给了
          三段边界，而不是给了每个窗口）。
    """
    idx_path = os.path.join(data_dir, dataset_name, 'index.npz')
    if not os.path.exists(idx_path):
        logging.info(f'  未找到 {idx_path}，将使用比例划分')
        return None

    raw = np.load(idx_path, allow_pickle=True)
    logging.info(f'  找到 index.npz，keys={list(raw.files)}')
    for k in raw.files:
        arr = np.asarray(raw[k])
        logging.info(f'    {k}: shape={arr.shape} dtype={arr.dtype}'
                      + (f' 前2行={arr[:2].tolist()}' if arr.size else ' (空)'))

    key_groups = [('train', 'val', 'test'), ('train', 'valid', 'test'),
                  ('train_index', 'val_index', 'test_index')]
    found = None
    for tr_k, va_k, te_k in key_groups:
        if tr_k in raw.files and va_k in raw.files and te_k in raw.files:
            found = {'train': np.asarray(raw[tr_k]), 'val': np.asarray(raw[va_k]),
                     'test': np.asarray(raw[te_k])}
            logging.info(f'  index.npz 键名匹配: {(tr_k, va_k, te_k)}')
            break
    if found is None:
        logging.warning(f'  index.npz 存在但键名无法识别(尝试过 {key_groups})，'
                        f'回退到比例划分。')
        return None
    return found


def _windows_from_index_array(traffic_data, tod_full, dow_full, index_arr,
                               input_len, output_len):
    """把 index.npz 里某个 split 的数组，转换成 (X, Xt, Xd, y)。
    自动识别 (N,3)/(N,2)/(2,) 三种格式（见 _try_load_index_npz 的说明）。"""
    index_arr = np.asarray(index_arr)

    # 格式 (c): 只给了这个 split 的整体时间范围边界 [start, end)
    if index_arr.shape == (2,) or index_arr.shape == (1, 2):
        s, e = int(index_arr.reshape(-1)[0]), int(index_arr.reshape(-1)[1])
        logging.info(f'    识别为边界格式: 该 split 覆盖时间步 [{s}, {e})，内部自行滑窗')
        X, Xt, Xd, y = [], [], [], []
        for i in range(s, e - input_len - output_len + 1):
            X.append(traffic_data[i:i + input_len])
            Xt.append(tod_full[i:i + input_len])
            Xd.append(dow_full[i:i + input_len])
            y.append(traffic_data[i + input_len:i + input_len + output_len])
        return (np.asarray(X, dtype=np.float32), np.asarray(Xt, dtype=np.int64),
                np.asarray(Xd, dtype=np.int64), np.asarray(y, dtype=np.float32))

    # 格式 (a)/(b): 每行是一个窗口
    if index_arr.ndim != 2 or index_arr.shape[1] not in (2, 3):
        raise ValueError(
            f'index.npz 里的划分数组形状无法识别: {index_arr.shape}，'
            f'期望 (N,2)/(N,3)/(2,)。请检查数据集的 index.npz 内容，'
            f'或删掉该文件改用比例划分。')

    X, Xt, Xd, y = [], [], [], []
    bad = 0
    for row in index_arr:
        s, e = int(row[0]), int(row[1])
        ye = int(row[2]) if index_arr.shape[1] == 3 else e + output_len
        if (e - s) != input_len or (ye - e) != output_len:
            bad += 1
            continue
        if s < 0 or ye > len(traffic_data):
            bad += 1
            continue
        X.append(traffic_data[s:e])
        Xt.append(tod_full[s:e])
        Xd.append(dow_full[s:e])
        y.append(traffic_data[e:ye])
    if bad > 0:
        logging.warning(f'    index.npz 中有 {bad}/{len(index_arr)} 条窗口的长度'
                        f'与 input_len={input_len}/output_len={output_len} 不符或越界，已跳过')
    return (np.asarray(X, dtype=np.float32), np.asarray(Xt, dtype=np.int64),
            np.asarray(Xd, dtype=np.int64), np.asarray(y, dtype=np.float32))


def load_dataset(data_dir, dataset_name, input_len, output_len,
                 fallback_train_ratio=None, fallback_valid_ratio=None,
                 steps_per_day=288):
    """统一的数据加载入口：优先用官方 index.npz 划分，没有则按比例切分。
    比例划分时，若未显式传入 fallback_train_ratio/valid_ratio，
    按数据集自动选择 6:2:2（PEMS系列）或 7:1:2（METR-LA/PEMS-BAY）。

    返回: (X_train, Xt_train, Xd_train, y_train,
           X_valid, Xt_valid, Xd_valid, y_valid,
           X_test,  Xt_test,  Xd_test,  y_test,
           adj_mx, mean_ch0, std_ch0, N, C, split_method)
    其中 X/y 已经做过 z-score 归一化（统计量只从训练集算）。
    """
    data_file = os.path.join(data_dir, dataset_name, f'{dataset_name}.npz')
    data = np.load(data_file, allow_pickle=True)
    traffic_data = data['data'] if 'data' in data.files else data[data.files[0]]
    if traffic_data.ndim == 2:
        traffic_data = traffic_data[..., None]
    traffic_data = traffic_data.astype(np.float32)

    adj_file = os.path.join(data_dir, dataset_name, 'adj.npy')
    adj_mx = np.load(adj_file) if os.path.exists(adj_file) else None

    logging.info(f'Data shape: {traffic_data.shape}')
    T, N, C = traffic_data.shape

    abs_idx = np.arange(T)
    tod_full = (abs_idx % steps_per_day).astype(np.int64)
    dow_full = ((abs_idx // steps_per_day) % 7).astype(np.int64)

    # ---- 优先尝试官方 index.npz ----
    index_dict = _try_load_index_npz(data_dir, dataset_name, input_len, output_len)

    if index_dict is not None:
        split_method = 'index.npz'
        logging.info('  使用 index.npz 官方划分构造窗口...')
        X_train, Xt_train, Xd_train, y_train = _windows_from_index_array(
            traffic_data, tod_full, dow_full, index_dict['train'], input_len, output_len)
        X_valid, Xt_valid, Xd_valid, y_valid = _windows_from_index_array(
            traffic_data, tod_full, dow_full, index_dict['val'], input_len, output_len)
        X_test, Xt_test, Xd_test, y_test = _windows_from_index_array(
            traffic_data, tod_full, dow_full, index_dict['test'], input_len, output_len)
    else:
        tr_ratio = fallback_train_ratio
        va_ratio = fallback_valid_ratio
        if tr_ratio is None or va_ratio is None:
            tr_ratio, va_ratio = _default_ratio_for_dataset(dataset_name)
        split_method = f'比例划分 {tr_ratio:.1f}:{va_ratio:.1f}:{1-tr_ratio-va_ratio:.1f}'
        logging.info(f'  index.npz 不可用，改用{split_method}')

        train_size = int(T * tr_ratio)
        valid_size = int(T * va_ratio)
        train_raw = traffic_data[:train_size]
        valid_raw = traffic_data[train_size:train_size + valid_size]
        test_raw = traffic_data[train_size + valid_size:]
        tod_tr, tod_va, tod_te = (tod_full[:train_size], tod_full[train_size:train_size + valid_size],
                                  tod_full[train_size + valid_size:])
        dow_tr, dow_va, dow_te = (dow_full[:train_size], dow_full[train_size:train_size + valid_size],
                                  dow_full[train_size + valid_size:])

        X_train, Xt_train, Xd_train, y_train = create_sequences(
            train_raw, tod_tr, dow_tr, input_len, output_len)
        X_valid, Xt_valid, Xd_valid, y_valid = create_sequences(
            valid_raw, tod_va, dow_va, input_len, output_len)
        X_test, Xt_test, Xd_test, y_test = create_sequences(
            test_raw, tod_te, dow_te, input_len, output_len)

    for split_name, X_split in [('train', X_train), ('valid', X_valid), ('test', X_test)]:
        if len(X_split) == 0:
            raise ValueError(
                f"'{split_name}' split 在切分/滑窗后得到 0 个样本。"
                f"若使用的是 index.npz，请检查其内容是否与 input_len={input_len}/"
                f"output_len={output_len} 匹配；若使用比例划分，请检查该数据集"
                f"总时间步数是否足够。")

    # ---- z-score：统计量只从训练集的窗口数据算，避免验证/测试集信息泄露 ----
    mean = X_train.mean(axis=(0, 1, 2), keepdims=True)          # (1,1,1,C)
    std = X_train.std(axis=(0, 1, 2), keepdims=True) + 1e-8

    def _norm(a):
        return (a - mean.reshape(1, 1, 1, C)) / std.reshape(1, 1, 1, C)

    X_train, y_train = _norm(X_train), _norm(y_train)
    X_valid, y_valid = _norm(X_valid), _norm(y_valid)
    X_test, y_test = _norm(X_test), _norm(y_test)

    mean_ch0 = float(mean.reshape(-1)[0])
    std_ch0 = float(std.reshape(-1)[0])

    logging.info(f'  划分方式: {split_method}')
    logging.info(f'  Train/Valid/Test 窗口数: {len(X_train)}/{len(X_valid)}/{len(X_test)}')

    return (X_train, Xt_train, Xd_train, y_train,
            X_valid, Xt_valid, Xd_valid, y_valid,
            X_test, Xt_test, Xd_test, y_test,
            adj_mx, mean_ch0, std_ch0, N, C, split_method)


def create_sequences(data, tod, dow, input_len, output_len):
    # 同步滑窗：X 是输入窗口的观测；Xt/Xd 是【同一输入窗口】的 ToD/DoW 索引
    # (每个样本形状 (input_len,))；y 是紧随其后的 output_len 步预测目标。
    # 三者共用同一个起点 i，保证逐帧对齐。
    X, Xt, Xd, y = [], [], [], []
    for i in range(len(data) - input_len - output_len + 1):
        X.append(data[i:i + input_len])
        Xt.append(tod[i:i + input_len])
        Xd.append(dow[i:i + input_len])
        y.append(data[i + input_len:i + input_len + output_len])
    return (np.asarray(X, dtype=np.float32),
            np.asarray(Xt, dtype=np.int64),
            np.asarray(Xd, dtype=np.int64),
            np.asarray(y, dtype=np.float32))


def make_synthetic_data(input_len, output_len, num_nodes=20, num_features=3,
                        num_samples=64, steps_per_day=288):
    """Tiny random dataset for --dry_run smoke testing.
    Returns mean_ch0=0.0, std_ch0=1.0 (identity transform) since this is
    just random data with no meaningful real-world scale."""
    X = np.random.randn(num_samples, input_len, num_nodes, num_features).astype(np.float32)
    y = np.random.randn(num_samples, output_len, num_nodes, num_features).astype(np.float32)
    # 随机但合法的时间索引，仅供 use_time_features=True 时 --dry_run 也能跑通
    Xt = np.random.randint(0, steps_per_day, size=(num_samples, input_len)).astype(np.int64)
    Xd = np.random.randint(0, 7, size=(num_samples, input_len)).astype(np.int64)
    return X, Xt, Xd, y, num_nodes, num_features


# ============================================================================
# AMP / TF32 setup
# ============================================================================

def setup_precision(train_cfg, logger):
    """Reads both the new flag names (amp/amp_dtype/tf32) the user passed,
    and the old ones (use_amp) for backward compatibility."""
    amp_enabled = bool(train_cfg.get('amp', train_cfg.get('use_amp', False)))
    amp_dtype_str = str(train_cfg.get('amp_dtype', 'bf16')).lower()
    amp_dtype = torch.bfloat16 if amp_dtype_str == 'bf16' else torch.float16
    tf32_enabled = bool(train_cfg.get('tf32', False))

    if tf32_enabled and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        logger.info('TF32 enabled')

    if amp_enabled:
        logger.info(f'AMP enabled, dtype={amp_dtype_str}')

    use_scaler = amp_enabled and amp_dtype == torch.float16
    return amp_enabled, amp_dtype, use_scaler


# ============================================================================
# Train / eval
# ============================================================================

def train_epoch(model, loader, optimizer, device, logger, amp_enabled, amp_dtype,
                 scaler, max_grad_norm, koopman_weight, loss_type='mae', mask_value_norm=None,
                 ema=None):
    """
    loss_type:  'mae' -> masked L1  |  'mse' -> masked L2  |  'huber' -> masked Huber(MetaDG用的)
    mask_value_norm: 归一化空间下的 mask 阈值。为 None 时不掩码(退化到普通 MSE/MAE)。
                    对交通流数据强烈建议开启，且 mask_value_norm 应基于训练集统计量
                    换算，主循环里已算好。
    """
    model.train()
    total_loss = 0.0
    device_type = 'cuda' if device.type == 'cuda' else 'cpu'

    for batch_idx, (x, tod, dow, y) in enumerate(loader):
        x = x.to(device, non_blocking=True)
        tod = tod.to(device, non_blocking=True)
        dow = dow.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type=device_type, dtype=amp_dtype, enabled=amp_enabled):
            pred, loss_koopman = model(x, tod=tod, dow=dow)

            # 只对主预测通道(channel 0)、且真值> mask_value_norm 的位置算loss。
            # 和 eval 的 masked MAE/MAPE 完全对齐。
            if mask_value_norm is not None:
                pred0 = pred[..., 0]
                y0 = y[..., 0]
                valid = y0 > mask_value_norm
                if loss_type == 'mse':
                    per_elem = (pred0 - y0) ** 2
                elif loss_type == 'huber':
                    per_elem = nn.functional.huber_loss(pred0, y0, reduction='none', delta=1.0)
                elif loss_type == 'mae_mse':
                    per_elem = (pred0 - y0).abs() + (pred0 - y0) ** 2
                else:  # 默认 'mae'
                    per_elem = (pred0 - y0).abs()
                task_loss = (per_elem * valid.float()).sum() / valid.float().sum().clamp_min(1.0)
            else:
                if loss_type == 'mse':
                    task_loss = nn.functional.mse_loss(pred, y)
                elif loss_type == 'huber':
                    task_loss = nn.functional.huber_loss(pred, y, delta=1.0)
                elif loss_type == 'mae_mse':
                    task_loss = nn.functional.l1_loss(pred, y) + nn.functional.mse_loss(pred, y)
                else:
                    task_loss = nn.functional.l1_loss(pred, y)

            total_loss_batch = task_loss + koopman_weight * loss_koopman

        if scaler is not None:
            scaler.scale(total_loss_batch).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            total_loss_batch.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()

        # ★EMA：每个 optimizer.step() 之后更新一次滑动平均权重。
        if ema is not None:
            ema.update(model)

        total_loss += total_loss_batch.item()

        if (batch_idx + 1) % max(1, len(loader) // 10) == 0:
            logger.info(f'  Batch {batch_idx + 1}/{len(loader)}: '
                        f'Loss={total_loss_batch.item():.4f} '
                        f'(task={task_loss.item():.4f}, koop={float(loss_koopman):.4f})')

    return total_loss / max(1, len(loader))


def _masked_metric_for_slice(pred_slice, true_slice, mean_ch0, std_ch0, mask_value):
    """
    对给定的(归一化空间下的) pred/true 切片计算真实单位下的 masked MAE/RMSE/MAPE/WMAPE。
    mask 判断在归一化空间做（见 eval_epoch 的详细说明），避免浮点round-trip噪声。
    """
    mask_value_norm = (mask_value - mean_ch0) / std_ch0
    valid_mask = true_slice > mask_value_norm

    pred_real = pred_slice * std_ch0 + mean_ch0
    true_real = true_slice * std_ch0 + mean_ch0

    pred_valid = torch.masked_select(pred_real, valid_mask)
    true_valid = torch.masked_select(true_real, valid_mask)

    mae, mape, rmse, wmape = metric(pred_valid, true_valid, mask_value=None)
    return {'mae': mae, 'rmse': rmse, 'mape': mape, 'wmape': wmape}


@torch.no_grad()
def eval_epoch(model, loader, device, mean_ch0, std_ch0, mask_value=0.0, horizons=(3, 6, 12)):
    """
    评估一整个loader，返回一个dict：
        {
          'overall':    {mae, rmse, mape, wmape}   -- 12步整体平均
          'horizon_3':  {mae, rmse, mape, wmape}   -- 只看第3步 (15分钟)
          'horizon_6':  {mae, rmse, mape, wmape}   -- 只看第6步 (30分钟)
          'horizon_12': {mae, rmse, mape, wmape}   -- 只看第12步 (60分钟)
        }
    horizons 里超过 output_len 的会被跳过。

    做法（和参考实现的 metric() 一致，另加了一处关键的浮点精度修复）：
      1. 先把所有batch的预测和目标收集起来、拼接成一个大tensor（保留
         output_len这一维，而不是提前拍平），这样才能在拼接完之后再对
         "整体"和"某个具体预测步"分别切片算指标。
      2. 只取 channel 0（主预测目标，和参考文件的约定一致）。
      3. 反归一化回真实单位（乘std加mean），这样MAE/RMSE才是有意义的
         真实交通流量纲，能跟你之前消融实验里的14.85这类数字比较。
      4. 【关键修复】mask 判断必须在"归一化空间"里做，而不是拿"反归一化后
         的真实单位值"去跟 mask_value 比较。原因：一个原始值恰好为0的样本，
         经过 归一化 -> 反归一化 这一趟浮点数往返运算，(0-mean)/std*std+mean
         在数学上应该精确等于0，但受限于float32精度，实际算出来的结果有
         不小概率是一个类似 3e-5 的极小正数（约5%的mean/std组合下会出现）。
         这个"漏网"的正数依然满足 true > 0，不会被mask过滤，但MAPE拿它当
         分母时，误差会被放大几万甚至上百万倍。
    """
    model.eval()
    all_preds, all_trues = [], []

    for x, tod, dow, y in loader:
        x = x.to(device, non_blocking=True)
        tod = tod.to(device, non_blocking=True)
        dow = dow.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        pred, _ = model(x, tod=tod, dow=dow)

        # 保留 (B, output_len) 两维，只去掉节点维和channel维方便后续横向拼接。
        # pred/y 原始形状 (B, output_len, N, C) -> 取channel 0 -> (B, output_len, N)
        # 【★加速】立刻搬回 CPU，避免整个 valid/test 集在 GPU 上堆着，挤压
        # 下一个 batch 的显存空间；这样 eval_batch_size 可以顶到很大。
        # .float() 防止 AMP 下 pred 是 bf16/fp16，后续 metric 计算需要 fp32 精度。
        all_preds.append(pred[..., 0].detach().float().cpu())
        all_trues.append(y[..., 0].detach().float().cpu())

    all_preds = torch.cat(all_preds, dim=0)  # (total_B, output_len, N)
    all_trues = torch.cat(all_trues, dim=0)

    output_len = all_preds.shape[1]

    results = {}
    results['overall'] = _masked_metric_for_slice(all_preds, all_trues, mean_ch0, std_ch0, mask_value)

    for h in horizons:
        if h < 1 or h > output_len:
            continue  # 配置的horizon超出了output_len，跳过
        step_idx = h - 1  # horizon是"第几步"（从1数），转成0-indexed
        pred_h = all_preds[:, step_idx, :]
        true_h = all_trues[:, step_idx, :]
        results[f'horizon_{h}'] = _masked_metric_for_slice(pred_h, true_h, mean_ch0, std_ch0, mask_value)

    return results


# ============================================================================
# Main
# ============================================================================

def main():
    args = parse_args()

    config = load_yaml(args.config)
    config = override_config(config, args.opts)
    config = sanitize_config(config)

    # ---- 固定随机种子：同一份 config 多次跑应当得到可比较/可复现的结果 ----
    # 通过 --opts train.seed=xx 指定，不指定则默认 42。
    seed = int(config.get('train', {}).get('seed', 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # 关掉 cudnn 的非确定性算法选择，避免同一份 config 换一次跑结果就飘。
    # 【★加速】默认走 benchmark 模式（更快，seed 已经固定，结果"大致复现"够用）。
    # 只在需要逐比特复现时通过 --opts train.strict_reproducible=true 打开。
    # cudnn.benchmark=True 会让 cudnn 在首个 batch 时自动挑最快的卷积算法，
    # 对于固定输入尺寸的训练通常有 10–25% 加速。
    strict_repro = bool(config.get('train', {}).get('strict_reproducible', False))
    torch.backends.cudnn.deterministic = strict_repro
    torch.backends.cudnn.benchmark = not strict_repro

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    exp_dir = create_experiment_dir('experiments', args.tag)
    logger = setup_logging(os.path.join(exp_dir, 'train.log'))

    logger.info(f'Experiment: {args.tag}')
    logger.info('=' * 70)
    logger.info(f'  Random seed:            {seed}')
    logger.info(f'  strict_reproducible:    {strict_repro}')
    logger.info(f'  cudnn.deterministic:    {torch.backends.cudnn.deterministic}')
    logger.info(f'  cudnn.benchmark:        {torch.backends.cudnn.benchmark}')
    logger.info('=' * 70)
    logger.info(f'Device: {device}')
    logger.info(f'Experiment dir: {exp_dir}')
    logger.info(f'Config: {json.dumps(config, indent=2)}')

    input_len = config['data']['input_len']
    output_len = config['data']['output_len']
    # 时间戳周期：一天多少个采样点（PEMS 5 分钟 -> 288）。ToD/DoW 用它换算。
    # 与模型侧 model_cfg['steps_per_day'] 保持同一来源，避免两边不一致。
    steps_per_day = int(config['model'].get('steps_per_day',
                        config['data'].get('steps_per_day', 288)))

    # ---- Data ----
    if args.dry_run:
        logger.info('*** DRY RUN: using tiny synthetic data, no real dataset needed ***')
        X_train, Xt_train, Xd_train, y_train, num_nodes, num_features = make_synthetic_data(
            input_len, output_len, steps_per_day=steps_per_day)
        X_valid, Xt_valid, Xd_valid, y_valid = (X_train[:16], Xt_train[:16], Xd_train[:16], y_train[:16])
        X_test, Xt_test, Xd_test, y_test = (X_train[:16], Xt_train[:16], Xd_train[:16], y_train[:16])
        adj_mx = None
        mean_ch0, std_ch0 = 0.0, 1.0  # 合成随机数据没有真实量纲，用恒等变换
        config['train']['epochs'] = min(int(config['train'].get('epochs', 2)), 2)
        config['train']['batch_size'] = min(int(config['train'].get('batch_size', 8)), 8)
    else:
        logger.info('Loading data...')
        (X_train, Xt_train, Xd_train, y_train,
         X_valid, Xt_valid, Xd_valid, y_valid,
         X_test, Xt_test, Xd_test, y_test,
         adj_mx, mean_ch0, std_ch0, num_nodes, num_features, split_method) = load_dataset(
            config['data']['data_dir'],
            config['data']['dataset'],
            input_len, output_len,
            fallback_train_ratio=config['data'].get('train_ratio'),
            fallback_valid_ratio=config['data'].get('valid_ratio'),
            steps_per_day=steps_per_day,
        )
        logger.info(f'★ 实际使用的划分方式: {split_method}')

    logger.info(f'Train: {X_train.shape}, Valid: {X_valid.shape}, Test: {X_test.shape}')

    batch_size = int(config['train']['batch_size'])
    # 评估用更大的 batch 提速 —— 评估阶段不 backward、不占激活值内存，
    # 完全可以用比训练大几倍的 batch 一次跑完更多样本。
    eval_batch_size = int(config['train'].get('eval_batch_size', batch_size * 4))

    # ---- DataLoader 复现性保障 ----
    # (1) Generator 锁死 shuffle 的采样顺序。没有它，即使 torch.manual_seed
    #     固定了，DataLoader 内部仍有自己的 Generator 状态，不同次跑
    #     shuffle 出来的 batch 顺序会不一样。
    # (2) worker_init_fn 让每个 DataLoader worker 也用可复现的种子。
    #     即使 num_workers=0 也没害处。
    def _seed_worker(worker_id):
        worker_seed = torch.initial_seed() % 2**32
        np.random.seed(worker_seed)
        random.seed(worker_seed)
    dl_generator = torch.Generator()
    dl_generator.manual_seed(seed)

    # 【★加速】DataLoader 加 num_workers / pin_memory / persistent_workers。
    # 之前默认 num_workers=0，GPU 每算完一个 batch 都要停下来等 CPU 喂下一个，
    # GPU 利用率会周期性掉到 0。TensorDataset 数据全在内存里，4 个 worker 足够。
    # persistent_workers=True 避免每个 epoch 重启 worker 进程。
    # pin_memory=True 让 host->device 的传输更快（配合 non_blocking=True 就是异步拷贝）。
    num_workers = int(config['train'].get('num_workers', 4))
    pin = torch.cuda.is_available()
    persistent = num_workers > 0
    common_dl_kwargs = dict(num_workers=num_workers, pin_memory=pin,
                             persistent_workers=persistent,
                             worker_init_fn=_seed_worker)

    # TensorDataset 张量顺序固定为 (x, tod, dow, y)，与 train_epoch / eval_epoch
    # 里的 `for ..., (x, tod, dow, y) in loader` 解包严格对应，改这里务必同步改那两处。
    def _ds(X, Xt, Xd, Y):
        return TensorDataset(torch.from_numpy(X), torch.from_numpy(Xt),
                             torch.from_numpy(Xd), torch.from_numpy(Y))

    train_loader = DataLoader(_ds(X_train, Xt_train, Xd_train, y_train),
                               batch_size=batch_size, shuffle=True, drop_last=True,
                               generator=dl_generator, **common_dl_kwargs)
    valid_loader = DataLoader(_ds(X_valid, Xt_valid, Xd_valid, y_valid),
                               batch_size=eval_batch_size, shuffle=False,
                               **common_dl_kwargs)
    test_loader = DataLoader(_ds(X_test, Xt_test, Xd_test, y_test),
                              batch_size=eval_batch_size, shuffle=False,
                              **common_dl_kwargs)

    if len(train_loader) == 0:
        raise ValueError(
            f'Training set too small for batch_size={batch_size} '
            f'(got {len(X_train)} samples). Reduce batch_size or increase data.'
        )

    # ---- Model ----
    logger.info('Creating model...')
    model = PhySTLLM(config['model'], config['data'], num_nodes, num_features, adj_mx=adj_mx).to(device)

    summary = model.parameter_summary()
    logger.info(f'Model parameters: Total={summary["total_params"]}, '
                f'Trainable={summary["trainable_params"]}, '
                f'using_real_gpt2={summary["using_real_gpt2"]}, '
                f'hidden_dim={summary["hidden_dim"]}')
    logger.info(f'Initial gates: g_graph(learn-vs-road)={summary["gate_g_graph"]:.4f}, '
                f'beta_content-physics={summary["gate_beta_content_physics"]:.4f} '
                f'(will be logged again, learned, at the end of training)')

    if config['model'].get('use_gpt2', False) and not summary['using_real_gpt2']:
        logger.warning(
            '*** model.use_gpt2=true was requested but the REAL pretrained GPT-2 '
            'could not be loaded (see warnings above) -- training is running with '
            'a randomly-initialized fallback transformer instead. Results will NOT '
            'reflect pretrained language knowledge. ***'
        )

    # ---- Precision (AMP / TF32) ----
    amp_enabled, amp_dtype, use_scaler = setup_precision(config['train'], logger)
    # GradScaler is safe to construct even without CUDA -- when enabled=False
    # (bf16 or AMP off) it's just a no-op pass-through, no CUDA calls happen.
    scaler = torch.cuda.amp.GradScaler(enabled=use_scaler) if use_scaler else None

    # ---- Optimizer ----
    # ★分层学习率：新模块(Koopman/Token投影/ST-MoE/预测头/门控) 用较大的 lr，
    # GPT-2 解冻部分(LayerNorm/wpe/last-U blocks) 用较小的 lr，避免新模块
    # 早期随机初始化的大梯度把预训练权重"带偏"(灾难性遗忘)。
    #   train.lr           : 兼容旧配置的总体 lr；当 lr_new / lr_gpt2 未指定时，
    #                        lr_new = lr, lr_gpt2 = lr / 10。
    #   train.lr_new       : 新模块的 lr (可选)
    #   train.lr_gpt2      : GPT-2 解冻部分的 lr (可选)
    base_lr = float(config['train']['lr'])
    lr_new = float(config['train'].get('lr_new', base_lr))
    lr_gpt2 = float(config['train'].get('lr_gpt2', base_lr / 10.0))
    weight_decay = float(config['train'].get('weight_decay', 1e-4))

    # 用模型自己暴露的 param_groups()，它知道 GPT-2 参数散落在哪些模块里；
    # 从 main.py 外部靠名字匹配容易漏。
    param_groups = model.param_groups(lr_new=lr_new, lr_gpt2=lr_gpt2, weight_decay=weight_decay)
    for pg in param_groups:
        n_params = sum(p.numel() for p in pg['params'])
        logger.info(f"  Optimizer group '{pg['name']}': lr={pg['lr']:.2e}, "
                    f"{n_params:,} params ({len(pg['params'])} tensors)")
    optimizer = torch.optim.AdamW(param_groups)
    max_grad_norm = float(config['train'].get('max_grad_norm', 5.0))
    koopman_weight = float(config['train'].get('koopman_loss_weight', 0.1))

    # ---- Loss 选择：默认 masked MAE（交通预测的标配，DCRNN/STGCN 等都用 MAE） ----
    # 训练用 MSE、评估用 MAE 会导致训练时对高流量样本过分敏感，且损失函数
    # 和评估指标不对齐；这里改成默认 masked L1，可以通过 train.loss_type=mse 恢复旧行为。
    loss_type = str(config['train'].get('loss_type', 'mae')).lower()
    logger.info(f'  Task loss: {loss_type.upper()}  (Koopman-loss weight = {koopman_weight})')

    mask_value = float(config['train'].get('mask_value', 0.0))

    # ---- 学习率调度 ----
    # 症状：train loss 一路平滑下降，但 valid MAE 在一个区间里反复微弱震荡、
    # 长时间刷新不了最优；恒定学习率没法让模型在后期收得更精细。
    # 之前用 ReduceLROnPlateau 想解决这个，但它靠“连续 N 个 epoch 没改善”触发衰减，
    # 而 valid MAE 恰好在反复微弱刷新最优 -> num_bad_epochs 不停清零 -> 衰减永远不触发
    # （日志里 45 个 epoch LR 一直是 5e-4 就是这个原因）。
    # 现在默认改用 CosineAnnealingLR：不看指标、每个 epoch 平滑退火，直接绕开该问题。
    #   lr_min：退火下限 eta_min（cosine 与 plateau 都用它作为 LR 下界）
    lr_min = float(config['train'].get('lr_min', 1e-6))
    # ★默认改成 CosineAnnealingLR。之前 LR 一直卡在 5e-4 降不下来的根因是：
    #   ReduceLROnPlateau 的 num_bad_epochs 只要被 valid MAE 的一次微弱刷新
    #   就清零，而后期 valid MAE 恰好在反复微弱刷新最优，导致衰减永远不触发。
    #   cosine 不看指标、每个 epoch 按 (1+cos)/2 平滑退火，直接绕开这个问题。
    #   两个参数组(new_modules / gpt2_finetune)各自以自身初始 lr 为基准退火到 eta_min。
    #   想退回旧行为：--opts train.lr_scheduler=plateau
    sched_type = str(config['train'].get('lr_scheduler', 'cosine')).lower()
    if sched_type == 'plateau':
        lr_patience = int(config['train'].get('lr_patience', 8))
        lr_factor = float(config['train'].get('lr_factor', 0.5))
        lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=lr_factor, patience=lr_patience, min_lr=lr_min
        )
        logger.info(f'  LR scheduler: ReduceLROnPlateau(patience={lr_patience}, '
                    f'factor={lr_factor}, min_lr={lr_min:.2e})')
    else:
        # ★warmup + cosine（新默认）。用 LambdaLR 对"每个参数组各自的 base_lr"施加
        #   同一个乘子：前 warmup_epochs 个 epoch 线性从 0 爬到 1(保护 GPT-2 解冻
        #   部分不被早期大梯度带偏)，之后按 cosine 平滑退火到 base_lr*min_ratio。
        #   min_ratio 由 lr_min/lr_new 换算，使 new 组的地板≈lr_min、gpt2 组按比例
        #   更低——这比单一绝对 eta_min 更合理(gpt2 组本就该降得更狠)。
        #   plateau 那条老路径保持不变；想退回可 --opts train.lr_scheduler=plateau。
        t_max = int(config['train'].get('lr_t_max', config['train']['epochs']))
        warmup_epochs = int(config['train'].get('warmup_epochs', 3))
        warmup_epochs = max(0, min(warmup_epochs, max(0, t_max - 1)))
        min_ratio = float(lr_min) / max(float(lr_new), 1e-12)
        min_ratio = min(max(min_ratio, 0.0), 1.0)

        def _lr_lambda(epoch):
            if warmup_epochs > 0 and epoch < warmup_epochs:
                return float(epoch + 1) / float(warmup_epochs)
            prog = (epoch - warmup_epochs) / max(1, (t_max - warmup_epochs))
            prog = min(max(prog, 0.0), 1.0)
            cos = 0.5 * (1.0 + math.cos(math.pi * prog))
            return min_ratio + (1.0 - min_ratio) * cos

        lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
        logger.info(f'  LR scheduler: warmup({warmup_epochs}ep)+cosine '
                    f'(T_max={t_max}, floor≈{min_ratio:.4g}×base_lr, '
                    f'lr_new floor≈{min_ratio*lr_new:.2e})')

    # 想看哪几个预测步的单独指标：默认 3/6/12 步(对应5分钟间隔数据的
    # 15分钟/30分钟/60分钟)，这是交通预测论文里的标配报告方式。
    # 可以在yaml里用 data.eval_horizons: [3, 6, 12] 覆盖。
    eval_horizons = tuple(int(h) for h in config['data'].get('eval_horizons', [3, 6, 12]))

    # ★ 模型选择标准：默认按 12-step(60分钟) MAE 选最优 checkpoint，
    #   而不是按 12 步平均(overall) MAE。这是因为 overall 是 3/6/12 步的
    #   平均，选出来的"最佳模型"不一定是 12-step 意义上最好的那个——
    #   3-step 通常更容易预测、误差更小，平均值会被 3-step 的低误差拉低，
    #   掩盖 12-step 的表现。想切回旧行为(按 overall 选)，在 yaml 里设
    #   train.select_metric: overall  （也可以写 select_metric: 6 只按6步选）
    select_metric = str(config['train'].get('select_metric', 'horizon_12')).strip()
    select_key = f'horizon_{select_metric}' if select_metric.isdigit() else select_metric

    def format_horizon_line(results):
        """把 eval_epoch() 返回的dict格式化成一行好读的日志"""
        parts = []
        for key in ['overall'] + [f'horizon_{h}' for h in eval_horizons if f'horizon_{h}' in results]:
            m = results[key]
            label = 'Overall' if key == 'overall' else key.replace('horizon_', '') + '-step'
            parts.append(f'{label}: MAE={m["mae"]:.4f} RMSE={m["rmse"]:.4f} MAPE={m["mape"]*100:.2f}%')
        return ' | '.join(parts)

    # ---- EMA（权重滑动平均）----
    # 默认开启；dry_run 时自动关掉(只跑 1–2 epoch，EMA 还没脱离初始化，指标没意义)。
    # 想关掉：--opts train.use_ema=false。decay 越接近 1 平滑越强(默认 0.999)。
    use_ema = bool(config['train'].get('use_ema', True)) and not args.dry_run
    ema_decay = float(config['train'].get('ema_decay', 0.999))
    ema = EMA(model, decay=ema_decay) if use_ema else None
    if ema is not None:
        logger.info(f'  EMA enabled: decay={ema_decay} '
                    f'(评估与最终 checkpoint 用 EMA 权重；训练权重照常更新)')
    else:
        logger.info('  EMA disabled')

    # ---- Training loop ----
    best_mae = float('inf')
    patience_count = 0
    patience = int(config['train'].get('patience', 20))
    best_ckpt = os.path.join(exp_dir, 'best_model.pt')

    # ---- 提前算好归一化空间下的 mask 阈值，训练/评估用同一套 ----
    mask_value_norm = (mask_value - mean_ch0) / std_ch0

    # ---- 防护检查: select_key 对应的 horizon 必须真的在 eval_horizons 里，
    #      否则第一次 eval_epoch 拿到的 dict 里没有这个键，训练到一半才崩溃 ----
    if select_key != 'overall':
        _h = int(select_key.replace('horizon_', ''))
        if _h not in eval_horizons:
            raise ValueError(
                f"train.select_metric='{select_metric}' 对应 horizon={_h}，"
                f"但 data.eval_horizons={list(eval_horizons)} 里没有这一步。"
                f"请把 {_h} 加进 eval_horizons，或换一个 select_metric。")
    logger.info(f'★ 模型选择标准: 按 {select_key} 的 MAE 选最优 checkpoint '
                f'(想改成按 overall 选，在 yaml 里设 train.select_metric: overall)')

    for epoch in range(int(config['train']['epochs'])):
        train_loss = train_epoch(model, train_loader, optimizer, device, logger,
                                  amp_enabled, amp_dtype, scaler, max_grad_norm,
                                  koopman_weight, loss_type=loss_type,
                                  mask_value_norm=mask_value_norm, ema=ema)

        # ★用 EMA 权重评估(并在命中最优时保存的也是 EMA 权重)，训练权重先备份。
        if ema is not None:
            ema.store(model)
            ema.copy_to(model)

        valid_results = eval_epoch(model, valid_loader, device, mean_ch0, std_ch0,
                                    mask_value, horizons=eval_horizons)
        valid_mae = valid_results[select_key]['mae']

        lr_before = optimizer.param_groups[0]['lr']
        # ReduceLROnPlateau 需要喂 valid 指标；warmup+cosine(LambdaLR) 只按 epoch 递进。
        is_plateau = isinstance(lr_scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau)
        if is_plateau:
            lr_scheduler.step(valid_mae)
        else:
            lr_scheduler.step()
        lr_after = optimizer.param_groups[0]['lr']

        logger.info(f'Epoch {epoch + 1:03d} | Train Loss={train_loss:.4f} | '
                    f'Valid {format_horizon_line(valid_results)} | LR={lr_after:.2e}')
        if is_plateau and lr_after < lr_before:
            logger.info(f'  -> Valid MAE plateaued, LR reduced: '
                        f'{lr_before:.2e} -> {lr_after:.2e}')

        should_stop = False
        if valid_mae < best_mae:
            best_mae = valid_mae
            patience_count = 0
            torch.save(model.state_dict(), best_ckpt)   # 此刻模型里是 EMA 权重
            logger.info(f'  -> Best {select_key} MAE improved to {best_mae:.4f}, model saved')
        else:
            patience_count += 1
            if patience_count >= patience:
                logger.info(f'Early stopping at epoch {epoch + 1}')
                should_stop = True

        # ★评估/保存结束，换回训练用权重继续下一个 epoch。
        if ema is not None:
            ema.restore(model)

        if should_stop:
            break

    # ---- Test ----
    logger.info('Evaluating on test set...')
    model.load_state_dict(torch.load(best_ckpt, map_location=device))

    final_summary = model.parameter_summary()
    logger.info(f'Learned gates (from best checkpoint): '
                f'g_graph(learn-vs-road)={final_summary["gate_g_graph"]:.4f}, '
                f'beta_content-physics={final_summary["gate_beta_content_physics"]:.4f}')
    test_results = eval_epoch(model, test_loader, device, mean_ch0, std_ch0,
                               mask_value, horizons=eval_horizons)

    logger.info('=' * 70)
    logger.info(f'Final Test Results (real units, masked true<=%.4g excluded) '
                f'[checkpoint selected by best {select_key}]' % mask_value)
    logger.info('=' * 70)
    for key in ['overall'] + [f'horizon_{h}' for h in eval_horizons if f'horizon_{h}' in test_results]:
        m = test_results[key]
        label = f'Overall (avg over all {config["data"]["output_len"]} steps)' if key == 'overall' \
            else f'Horizon {key.replace("horizon_", "")} ({int(key.replace("horizon_", "")) * 5} min ahead)'
        logger.info(f'  {label:<32s} MAE={m["mae"]:8.4f}  RMSE={m["rmse"]:8.4f}  '
                    f'MAPE={m["mape"]*100:6.2f}%  WMAPE={m["wmape"]*100:6.2f}%')
    logger.info('=' * 70)

    test_metrics = {}
    for key, m in test_results.items():
        test_metrics[key] = {
            'mae': float(m['mae']),
            'rmse': float(m['rmse']),
            'mape_pct': float(m['mape'] * 100),
            'wmape_pct': float(m['wmape'] * 100),
        }
    test_metrics['learned_gates'] = {
        'g_graph_learn_vs_road': final_summary['gate_g_graph'],
        'beta_content_vs_physics': final_summary['gate_beta_content_physics'],
    }
    with open(os.path.join(exp_dir, 'test_metrics.json'), 'w') as f:
        json.dump(test_metrics, f, indent=2)
    with open(os.path.join(exp_dir, 'config_used.json'), 'w') as f:
        json.dump(config, f, indent=2)

    logger.info(f'Experiment complete. Results saved to {exp_dir}')

    if args.dry_run:
        logger.info('*** DRY RUN finished successfully -- the pipeline runs end-to-end. ***')


if __name__ == '__main__':
    main()
