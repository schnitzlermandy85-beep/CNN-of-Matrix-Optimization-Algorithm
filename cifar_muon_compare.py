"""
CIFAR-10 / CIFAR-100 optimizer comparison.

The experiment keeps one CIFAR-sized ResNet-like model fixed and compares:
    1. manual SGD
    2. manual AdamW
    3. manual Muon-AdamW

No torch.optim optimizer is used. Gradients are still produced by PyTorch autograd.

Quick correctness check:
    python cifar_muon_compare.py --fake-data --datasets cifar10 --optimizers sgd adamw muon_adamw \
        --epochs 1 --limit-train-batches 2 --limit-test-batches 1 --batch-size 16 --width 32
"""

import argparse
import copy
import csv
import json
import math
import os
import platform
import random
import time
from dataclasses import dataclass
from itertools import islice
from typing import Optional
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(".matplotlib_cache").resolve()))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(".cache").resolve()))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset


CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)
CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD = (0.2675, 0.2565, 0.2761)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)



def sync_device(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def autocast_context(device, enabled):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return torch.autocast(device_type=device.type, enabled=False)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1, dropout=0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return F.relu(out, inplace=True)


class CIFARResNet(nn.Module):
    """
    A moderately larger CIFAR model.

    With width=64 and blocks=(3, 3, 3, 3), it has about 17M parameters.
    Use width=16 or width=32 for fast smoke tests.
    """

    def __init__(self, num_classes, width=64, blocks=(3, 3, 3, 3), dropout=0.05):
        super().__init__()
        self.in_channels = width
        self.stem = nn.Sequential(
            nn.Conv2d(3, width, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
        )
        self.layer1 = self._make_layer(width, blocks[0], stride=1, dropout=dropout)
        self.layer2 = self._make_layer(width * 2, blocks[1], stride=2, dropout=dropout)
        self.layer3 = self._make_layer(width * 4, blocks[2], stride=2, dropout=dropout)
        self.layer4 = self._make_layer(width * 8, blocks[3], stride=2, dropout=dropout)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(width * 8, num_classes)

    def _make_layer(self, out_channels, num_blocks, stride, dropout):
        layers = [BasicBlock(self.in_channels, out_channels, stride=stride, dropout=dropout)]
        self.in_channels = out_channels
        for _ in range(1, num_blocks):
            layers.append(BasicBlock(out_channels, out_channels, stride=1, dropout=dropout))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class ManualSGD:
    def __init__(self, params, lr=0.05, momentum=0.9, weight_decay=5e-4):
        self.params = list(params)
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.step_count = 0
        self.velocity = {}

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def step(self):
        self.step_count += 1
        for p in self.params:
            if p.grad is None:
                continue
            grad = p.grad
            if self.weight_decay != 0:
                grad = grad.add(p, alpha=self.weight_decay)
            if self.momentum > 0:
                v = self.velocity.get(p)
                if v is None:
                    v = torch.zeros_like(p)
                    self.velocity[p] = v
                v.mul_(self.momentum).add_(grad)
                grad = v
            p.add_(grad, alpha=-self.lr)


class ManualAdamW:
    def __init__(
        self,
        params,
        lr=0.001,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=5e-4,
    ):
        self.params = list(params)
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.step_count = 0
        self.m = {}
        self.v = {}

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def step(self):
        self.step_count += 1
        bias_correction1 = 1.0 - self.beta1 ** self.step_count
        bias_correction2 = 1.0 - self.beta2 ** self.step_count
        for p in self.params:
            if p.grad is None:
                continue
            if self.weight_decay != 0:
                p.mul_(1.0 - self.lr * self.weight_decay)
            grad = p.grad
            m = self.m.get(p)
            v = self.v.get(p)
            if m is None:
                m = torch.zeros_like(p)
                v = torch.zeros_like(p)
                self.m[p] = m
                self.v[p] = v
            m.mul_(self.beta1).add_(grad, alpha=1.0 - self.beta1)
            v.mul_(self.beta2).addcmul_(grad, grad, value=1.0 - self.beta2)
            m_hat = m / bias_correction1
            v_hat = v / bias_correction2
            p.addcdiv_(m_hat, v_hat.sqrt().add_(self.eps), value=-self.lr)


def zeropower_via_newtonschulz5(grad, steps=5, eps=1e-7):
    """
    Orthogonalize a 2D gradient matrix with Newton-Schulz iterations.

    This is the core Muon-style update. Convolution kernels are flattened to
    (out_channels, in_channels * kh * kw) before this function is called.
    """
    original_dtype = grad.dtype
    x = grad.float()
    if x.ndim != 2:
        raise ValueError("Muon orthogonalization expects a 2D matrix")
    if x.size(0) > x.size(1):
        x = x.T
        transposed = True
    else:
        transposed = False

    x = x / (x.norm() + eps)
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(steps):
        xx_t = x @ x.T
        x = a * x + (b * xx_t + c * xx_t @ xx_t) @ x

    if transposed:
        x = x.T
    return x.to(dtype=original_dtype)


class ManualMuonAdamW:
    """
    Use Muon for matrix-like parameters and AdamW for vector/scalar parameters.

    Matrix-like means param.ndim >= 2, including Conv2d and Linear weights.
    BatchNorm parameters and biases are optimized by AdamW.
    """

    def __init__(
        self,
        named_params,
        lr=0.01,
        adamw_lr=0.001,
        momentum=0.95,
        weight_decay=5e-4,
        adamw_betas=(0.9, 0.999),
        adamw_eps=1e-8,
        ns_steps=5,
    ):
        self.matrix_params = []
        self.other_params = []
        self.matrix_names = []
        self.other_names = []
        for name, param in named_params:
            if not param.requires_grad:
                continue
            if param.ndim >= 2:
                self.matrix_names.append(name)
                self.matrix_params.append(param)
            else:
                self.other_names.append(name)
                self.other_params.append(param)

        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.ns_steps = ns_steps
        self.step_count = 0
        self.velocity = {}
        self.adamw = ManualAdamW(
            self.other_params,
            lr=adamw_lr,
            betas=adamw_betas,
            eps=adamw_eps,
            weight_decay=weight_decay,
        )

    def zero_grad(self):
        for p in self.matrix_params:
            p.grad = None
        self.adamw.zero_grad()

    @torch.no_grad()
    def step(self):
        self.step_count += 1
        for p in self.matrix_params:
            if p.grad is None:
                continue
            if self.weight_decay != 0:
                p.mul_(1.0 - self.lr * self.weight_decay)

            grad = p.grad
            v = self.velocity.get(p)
            if v is None:
                v = torch.zeros_like(p)
                self.velocity[p] = v
            v.mul_(self.momentum).add_(grad)

            update = v.reshape(v.shape[0], -1)
            update = zeropower_via_newtonschulz5(update, steps=self.ns_steps)
            update = update.reshape_as(p)
            scale = max(1.0, math.sqrt(p.numel() / p.shape[0]))
            p.add_(update, alpha=-self.lr * scale)

        self.adamw.step()


def build_optimizer(name, model, args):
    if name == "sgd":
        return ManualSGD(
            model.parameters(),
            lr=args.sgd_lr,
            momentum=args.sgd_momentum,
            weight_decay=args.weight_decay,
        )
    if name == "adamw":
        return ManualAdamW(
            model.parameters(),
            lr=args.adamw_lr,
            betas=(args.adamw_beta1, args.adamw_beta2),
            eps=args.adamw_eps,
            weight_decay=args.weight_decay,
        )
    if name == "muon_adamw":
        return ManualMuonAdamW(
            model.named_parameters(),
            lr=args.muon_lr,
            adamw_lr=args.muon_adamw_lr,
            momentum=args.muon_momentum,
            weight_decay=args.weight_decay,
            adamw_betas=(args.adamw_beta1, args.adamw_beta2),
            adamw_eps=args.adamw_eps,
            ns_steps=args.muon_ns_steps,
        )
    raise ValueError(f"Unknown optimizer: {name}")


def get_transforms(dataset, aug='auto', fake_data=False):
    if dataset == "cifar10":
        mean, std = CIFAR10_MEAN, CIFAR10_STD
    elif dataset == "cifar100":
        mean, std = CIFAR100_MEAN, CIFAR100_STD
    else:
        raise ValueError(dataset)

    if aug == "auto":
        aug = "simple" if fake_data else "strong"

    if aug == "simple":
        train_transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )
    elif aug == "basic":
        train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    elif aug == "strong":
        train_transform = transforms.Compose(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.AutoAugment(transforms.AutoAugmentPolicy.CIFAR10),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
                transforms.RandomErasing(p=0.20, scale=(0.02, 0.12), ratio=(0.3, 3.3)),
            ]
        )
    else:
        raise ValueError(f"Unknown augmentation mode: {aug}")

    test_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    return train_transform, test_transform


def load_data(dataset, data_dir, fake_data=False, aug="auto"):
    dataset_cls, num_classes = {
        "cifar10": (torchvision.datasets.CIFAR10, 10),
        "cifar100": (torchvision.datasets.CIFAR100, 100),
    }[dataset]
    train_transform, eval_transform = get_transforms(dataset, aug=aug, fake_data=fake_data)
    if fake_data:
        train_set = torchvision.datasets.FakeData(
            size=512, image_size=(3, 32, 32), num_classes=num_classes,
            transform=train_transform,
        )
        test_set = torchvision.datasets.FakeData(
            size=128, image_size=(3, 32, 32), num_classes=num_classes,
            transform=eval_transform, random_offset=len(train_set),
        )
    else:
        train_set = dataset_cls(root=data_dir, train=True, download=True, transform=train_transform)
        test_set = dataset_cls(root=data_dir, train=False, download=True, transform=eval_transform)
    # Share the image arrays, never the stochastic transform.
    val_set = copy.copy(train_set)
    val_set.transform = eval_transform
    return train_set, val_set, test_set, num_classes


def make_loaders(data, args, seed, device):
    train_set, val_set, test_set, _ = data
    n_val = round(len(train_set) * args.val_fraction)
    if not 0 < n_val < len(train_set):
        raise ValueError("--val-fraction must leave at least one training and one validation sample")
    order = torch.randperm(len(train_set), generator=torch.Generator().manual_seed(seed)).tolist()
    train_set = Subset(train_set, order[n_val:])
    val_set = Subset(val_set, order[:n_val])

    def loader(ds, shuffle=False):
        return DataLoader(
            ds, batch_size=args.batch_size, shuffle=shuffle, num_workers=args.num_workers,
            pin_memory=device.type == "cuda", persistent_workers=args.num_workers > 0,
            generator=torch.Generator().manual_seed(seed),
        )

    return loader(train_set, shuffle=True), loader(val_set), loader(test_set)


def cosine_lr(base_lr, epoch, epochs, warmup_epochs=0):
    # Use the start of the epoch. The schedule reaches zero *after* training.
    if warmup_epochs and epoch <= warmup_epochs:
        return base_lr * epoch / warmup_epochs
    progress = (epoch - 1 - warmup_epochs) / max(1, epochs - warmup_epochs)
    return 0.5 * base_lr * (1.0 + math.cos(math.pi * progress))


def set_optimizer_lr(optimizer, name, lr_scale):
    if name == "sgd":
        optimizer.lr *= lr_scale
    elif name == "adamw":
        optimizer.lr *= lr_scale
    elif name == "muon_adamw":
        optimizer.lr *= lr_scale
        optimizer.adamw.lr *= lr_scale


def reset_optimizer_lr(optimizer, name, args):
    if name == "sgd":
        optimizer.lr = args.sgd_lr
    elif name == "adamw":
        optimizer.lr = args.adamw_lr
    elif name == "muon_adamw":
        optimizer.lr = args.muon_lr
        optimizer.adamw.lr = args.muon_adamw_lr


def current_lrs(optimizer, name):
    if name == "sgd":
        return f"{optimizer.lr:.6g}"
    if name == "adamw":
        return f"{optimizer.lr:.6g}"
    return f"muon={optimizer.lr:.6g}, adamw={optimizer.adamw.lr:.6g}"


def batch_metrics(loss_sum, correct, total):
    if total == 0:
        raise RuntimeError("No usable examples; check data, batch limits and non-finite gradients")
    loss = loss_sum.item() / total
    if not math.isfinite(loss):
        raise FloatingPointError("Non-finite average loss")
    return loss, 100.0 * correct.item() / total


def train_one_epoch(model, loader, criterion, optimizer, device, limit_batches=None,
                    amp=False, grad_clip=0.0, fail_on_nan=False, channels_last=False):
    model.train()
    loss_sum = torch.zeros((), device=device)
    correct = torch.zeros((), device=device, dtype=torch.long)
    total = skipped = 0
    for batch_idx, (inputs, targets) in enumerate(islice(loader, limit_batches)):
        inputs = inputs.to(device, non_blocking=True)
        if channels_last:
            inputs = inputs.contiguous(memory_format=torch.channels_last)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad()
        with autocast_context(device, amp):
            outputs = model(inputs)
            loss = criterion(outputs, targets)
        loss.backward()

        # One host synchronization per batch, not one per trainable tensor.
        if grad_clip > 0:
            finite = torch.isfinite(nn.utils.clip_grad_norm_(model.parameters(), grad_clip))
        else:
            finite = torch.stack([
                torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None
            ]).all()
        if not (torch.isfinite(loss.detach()) & finite):
            skipped += 1
            optimizer.zero_grad()
            if fail_on_nan:
                raise FloatingPointError(f"Non-finite loss or gradients at batch {batch_idx}")
            continue

        optimizer.step()
        total += targets.size(0)
        loss_sum += loss.detach() * targets.size(0)
        correct += outputs.detach().argmax(dim=1).eq(targets).sum()

    avg_loss, acc = batch_metrics(loss_sum, correct, total)
    return avg_loss, acc, skipped, total


@torch.inference_mode()
def evaluate(model, loader, criterion, device, limit_batches=None, amp=False, channels_last=False):
    model.eval()
    loss_sum = torch.zeros((), device=device)
    correct = torch.zeros((), device=device, dtype=torch.long)
    total = 0
    for inputs, targets in islice(loader, limit_batches):
        inputs = inputs.to(device, non_blocking=True)
        if channels_last:
            inputs = inputs.contiguous(memory_format=torch.channels_last)
        targets = targets.to(device, non_blocking=True)
        with autocast_context(device, amp):
            outputs = model(inputs)
            loss = criterion(outputs, targets)
        total += targets.size(0)
        loss_sum += loss * targets.size(0)
        correct += outputs.argmax(dim=1).eq(targets).sum()
    avg_loss, acc = batch_metrics(loss_sum, correct, total)
    return avg_loss, acc, total


def cuda_memory_mb(device):
    if device.type != "cuda":
        return 0.0
    sync_device(device)
    return torch.cuda.max_memory_allocated(device) / (1024 ** 2)


@dataclass
class RunResult:
    seed: int
    dataset: str
    optimizer: str
    epoch: int
    train_loss: float
    train_acc: float
    val_loss: float
    val_acc: float
    epoch_time: float
    elapsed_time: float
    peak_memory_mb: float
    lr: str
    skipped_batches: int
    train_samples: int
    val_samples: int
    train_seconds: float
    test_loss: Optional[float] = None
    test_acc: Optional[float] = None
    test_samples: Optional[int] = None


def batch_shapes(num_samples, batch_size, limit_batches=None):
    """Distinct batch sizes reached by an epoch with drop_last=False."""
    full, tail = divmod(num_samples, batch_size)
    shapes = []
    if full and (limit_batches is None or limit_batches > 0):
        shapes.append(batch_size)
    if tail and (limit_batches is None or limit_batches > full):
        shapes.append(tail)
    return shapes


def warmup_model(model, optimizer_name, num_classes, train_size, val_size, args,
                 criterion, eval_criterion, train_opts, shared):
    """Exercise a throwaway copy using only synthetic examples and split sizes."""
    repeats = args.cuda_warmup_batches
    if not repeats:
        return
    device = shared["device"]
    warm = copy.deepcopy(model)

    def sample(size):
        inputs = torch.randn(size, 3, 32, 32, device=device)
        labels = torch.randint(num_classes, (size,), device=device)
        return inputs, labels

    if not args.warmup_all_shapes:
        # Preserve the original timing protocol, including reuse of one full batch.
        train_one_epoch(warm, [sample(args.batch_size)] * repeats, criterion,
                        build_optimizer(optimizer_name, warm, args), **train_opts)
        return

    def synthetic_batches(num_samples, limit):
        for size in batch_shapes(num_samples, args.batch_size, limit):
            for _ in range(repeats):
                yield sample(size)

    train_one_epoch(warm, synthetic_batches(train_size, args.limit_train_batches),
                    criterion, build_optimizer(optimizer_name, warm, args), **train_opts)
    evaluate(warm, synthetic_batches(val_size, args.limit_val_batches), eval_criterion, **shared)


def run_one_experiment(seed, dataset, optimizer_name, data, args, device, output_dir):
    train_loader, val_loader, test_loader = make_loaders(data, args, seed, device)
    set_seed(seed)
    model = CIFARResNet(num_classes=data[-1], width=args.width, blocks=tuple(args.blocks),
                        dropout=args.dropout).to(device)
    if args.channels_last:
        model.to(memory_format=torch.channels_last)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    eval_criterion = nn.CrossEntropyLoss()
    shared = dict(device=device, amp=args.amp, channels_last=args.channels_last)
    train_opts = dict(**shared, grad_clip=args.grad_clip, fail_on_nan=args.fail_on_nan)
    if device.type == "cuda" and args.cuda_warmup_batches:
        warmup_model(model, optimizer_name, data[-1], len(train_loader.dataset),
                     len(val_loader.dataset), args, criterion, eval_criterion, train_opts, shared)
    set_seed(seed)
    optimizer = build_optimizer(optimizer_name, model, args)
    sync_device(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    rows = []
    prefix = output_dir / f"seed{seed}_{dataset}_{optimizer_name}"
    start = time.perf_counter()
    best = None
    for epoch in range(1, args.epochs + 1):
        reset_optimizer_lr(optimizer, optimizer_name, args)
        if args.cosine_lr:
            scale = cosine_lr(1.0, epoch, args.epochs, args.warmup_epochs)
            set_optimizer_lr(optimizer, optimizer_name, scale)

        epoch_start = time.perf_counter()
        train_loss, train_acc, skipped, n_train = train_one_epoch(
            model, train_loader, criterion, optimizer,
            limit_batches=args.limit_train_batches, **train_opts,
        )
        train_seconds = time.perf_counter() - epoch_start
        val_loss, val_acc, n_val = evaluate(
            model, val_loader, eval_criterion, limit_batches=args.limit_val_batches, **shared,
        )
        end = time.perf_counter()
        row = RunResult(
            seed=seed, dataset=dataset, optimizer=optimizer_name, epoch=epoch,
            train_loss=train_loss, train_acc=train_acc, val_loss=val_loss, val_acc=val_acc,
            epoch_time=end - epoch_start, elapsed_time=end - start,
            peak_memory_mb=cuda_memory_mb(device), lr=current_lrs(optimizer, optimizer_name),
            skipped_batches=skipped, train_samples=n_train, val_samples=n_val,
            train_seconds=train_seconds,
        )
        rows.append(row)
        if best is None or val_acc > best.val_acc:
            best = row
            # A CPU snapshot also works when --no-save-model is used.
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
            if not args.no_save_model:
                torch.save(dict(seed=seed, dataset=dataset, optimizer=optimizer_name,
                                epoch=epoch, val_acc=val_acc, model_state=best_state),
                           f"{prefix}_best.pt")
        print(
            f"seed {seed} | {dataset} | {optimizer_name} | epoch {epoch}/{args.epochs} | "
            f"train loss {train_loss:.4f} | train acc {train_acc:.2f}% | "
            f"val loss {val_loss:.4f} | val acc {val_acc:.2f}% | "
            f"{row.epoch_time:.1f}s | {n_train / train_seconds:.0f} train images/s | "
            f"peak {row.peak_memory_mb:.1f} MB | skipped {skipped} | lr {row.lr}"
        )

    if not args.no_save_model:
        torch.save(dict(seed=seed, dataset=dataset, optimizer=optimizer_name,
                        epoch=args.epochs, best_epoch=best.epoch, best_val_acc=best.val_acc,
                        model_state=model.state_dict()), f"{prefix}_last.pt")

    model.load_state_dict(best_state)
    best.test_loss, best.test_acc, best.test_samples = evaluate(
        model, test_loader, eval_criterion, limit_batches=args.limit_test_batches, **shared,
    )
    print(f"seed {seed} / {dataset} / {optimizer_name}: selected epoch {best.epoch}, "
          f"val {best.val_acc:.2f}%, test {best.test_acc:.2f}% ({best.test_samples} samples)")
    return rows


def save_csv(rows, output_dir):
    path = output_dir / "metrics.csv"
    fieldnames = list(RunResult.__dataclass_fields__.keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row.__dict__)
    print(f"Saved metrics: {path}")


def summarize_rows(rows):
    summary = []
    grouped = {}
    for row in rows:
        grouped.setdefault((row.seed, row.dataset, row.optimizer), []).append(row)
    for (seed, dataset, optimizer), opt_rows in grouped.items():
        opt_rows = sorted(opt_rows, key=lambda r: r.epoch)
        best = max(opt_rows, key=lambda r: r.val_acc)
        final = opt_rows[-1]
        first_loss = opt_rows[0].train_loss
        final_loss = final.train_loss
        summary.append(
            {
                "seed": seed,
                "dataset": dataset,
                "optimizer": optimizer,
                "best_epoch": best.epoch,
                "best_val_acc": best.val_acc,
                "final_val_acc": final.val_acc,
                "test_acc": best.test_acc,
                "test_loss": best.test_loss,
                "test_samples": best.test_samples,
                "train_images_per_second": sum(r.train_samples for r in opt_rows) / sum(
                    r.train_seconds for r in opt_rows
                ),
                "final_train_loss": final.train_loss,
                "train_loss_drop": first_loss - final_loss,
                "total_time": final.elapsed_time,
                "avg_epoch_time": sum(r.epoch_time for r in opt_rows) / len(opt_rows),
                "peak_memory_mb": max(r.peak_memory_mb for r in opt_rows),
                "skipped_batches": sum(r.skipped_batches for r in opt_rows),
            }
        )
    return summary


def save_summary(rows, output_dir):
    summary = summarize_rows(rows)
    if not summary:
        return
    path = output_dir / "summary.csv"
    fieldnames = list(summary[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary)
    print(f"Saved summary: {path}")


def save_summary_mean_std(rows, output_dir):
    summary = summarize_rows(rows)
    if not summary:
        return
    metric_names = [
        "best_val_acc",
        "final_val_acc",
        "test_acc",
        "test_loss",
        "train_images_per_second",
        "final_train_loss",
        "train_loss_drop",
        "total_time",
        "avg_epoch_time",
        "peak_memory_mb",
        "skipped_batches",
    ]
    grouped = {}
    for item in summary:
        grouped.setdefault((item["dataset"], item["optimizer"]), []).append(item)

    out_rows = []
    for (dataset, optimizer), items in grouped.items():
        out = {
            "dataset": dataset,
            "optimizer": optimizer,
            "num_seeds": len(items),
            "seeds": " ".join(str(item["seed"]) for item in items),
        }
        for metric in metric_names:
            values = np.array([float(item[metric]) for item in items], dtype=np.float64)
            out[f"{metric}_mean"] = values.mean().item()
            out[f"{metric}_std"] = values.std(ddof=1).item() if len(values) > 1 else 0.0
        out_rows.append(out)

    path = output_dir / "summary_mean_std.csv"
    fieldnames = list(out_rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)
    print(f"Saved seed mean/std summary: {path}")


def plot_results(rows, output_dir):
    import matplotlib.pyplot as plt
    if not rows:
        return
    grouped = {}
    for row in rows:
        grouped.setdefault(row.dataset, {}).setdefault(row.optimizer, []).append(row)

    for dataset, by_optimizer in grouped.items():
        fig, axes = plt.subplots(2, 3, figsize=(17, 9))
        axes = axes.ravel()
        best_labels = []
        best_values = []
        best_errors = []

        for optimizer_name, opt_rows in by_optimizer.items():
            by_epoch = {}
            for row in opt_rows:
                by_epoch.setdefault(row.epoch, []).append(row)
            epochs = sorted(by_epoch)
            train_loss_mean = [np.mean([r.train_loss for r in by_epoch[e]]) for e in epochs]
            val_loss_mean = [np.mean([r.val_loss for r in by_epoch[e]]) for e in epochs]
            train_acc_mean = [np.mean([r.train_acc for r in by_epoch[e]]) for e in epochs]
            val_acc_mean = [np.mean([r.val_acc for r in by_epoch[e]]) for e in epochs]
            epoch_time_mean = [np.mean([r.epoch_time for r in by_epoch[e]]) for e in epochs]
            memory_mean = [np.mean([r.peak_memory_mb for r in by_epoch[e]]) for e in epochs]

            axes[0].plot(epochs, train_loss_mean, marker="o", label=optimizer_name)
            axes[1].plot(epochs, val_loss_mean, marker="o", label=optimizer_name)
            axes[2].plot(epochs, train_acc_mean, marker="o", linestyle="--", label=f"{optimizer_name} train")
            axes[2].plot(epochs, val_acc_mean, marker="o", label=f"{optimizer_name} validation")
            axes[3].plot(epochs, epoch_time_mean, marker="o", label=optimizer_name)
            axes[4].plot(epochs, memory_mean, marker="o", label=optimizer_name)

            seed_bests = []
            for seed in sorted({r.seed for r in opt_rows}):
                seed_rows = [r for r in opt_rows if r.seed == seed]
                seed_bests.append(next(r.test_acc for r in seed_rows if r.test_acc is not None))
            best_labels.append(optimizer_name)
            best_values.append(float(np.mean(seed_bests)))
            best_errors.append(float(np.std(seed_bests, ddof=1)) if len(seed_bests) > 1 else 0.0)

        titles = [
            f"{dataset.upper()} Train Loss",
            f"{dataset.upper()} Validation Loss",
            f"{dataset.upper()} Accuracy",
            "Epoch Time",
            "Peak CUDA Memory",
            "Test Accuracy at Selected Epoch",
        ]
        ylabels = ["Loss", "Loss", "Accuracy (%)", "Seconds", "MB", "Accuracy (%)"]
        for ax, title, ylabel in zip(axes, titles, ylabels):
            ax.set_title(title)
            ax.set_xlabel("Epoch")
            ax.set_ylabel(ylabel)
            ax.grid(True, alpha=0.3)

        axes[5].set_xlabel("Optimizer")
        axes[5].bar(
            best_labels,
            best_values,
            yerr=best_errors,
            capsize=4,
            color=["#4c78a8", "#f58518", "#54a24b"][: len(best_labels)],
        )
        for idx, value in enumerate(best_values):
            axes[5].text(idx, value, f"{value:.2f}%", ha="center", va="bottom", fontsize=9)
        axes[0].legend()
        axes[1].legend()
        axes[2].legend(fontsize=8)
        axes[3].legend()
        axes[4].legend()

        fig.tight_layout()
        path = output_dir / f"{dataset}_optimizer_comparison_detailed.png"
        fig.savefig(path, dpi=170, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved detailed plot: {path}")


def save_config(args, device, output_dir, param_counts):
    config = {
        "args": vars(args),
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "param_counts": param_counts,
        "notes": {
            "optimizer_implementation": "manual parameter updates, no torch.optim",
            "muon_param_rule": "param.ndim >= 2 uses Muon; vector/scalar params use AdamW",
        },
    }
    path = output_dir / "config.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    print(f"Saved config: {path}")

def parse_args():
    parser = argparse.ArgumentParser(description="CIFAR-10/100 manual optimizer comparison")
    parser.add_argument("--datasets", nargs="+", default=["cifar10", "cifar100"], choices=["cifar10", "cifar100"])
    parser.add_argument("--optimizers", nargs="+", default=["sgd", "adamw", "muon_adamw"], choices=["sgd", "adamw", "muon_adamw"])
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--output-dir", default="./runs/compare")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42, help="Single-seed shortcut kept for compatibility")
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="Run multiple random seeds and report mean/std")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--fake-data", action="store_true", help="Use FakeData for quick code-path tests")
    parser.add_argument("--limit-train-batches", type=int, default=None)
    parser.add_argument("--limit-test-batches", type=int, default=None)
    parser.add_argument("--limit-val-batches", type=int, default=None)
    parser.add_argument("--val-fraction", type=float, default=0.10)
    parser.add_argument("--channels-last", action="store_true", help="Use NHWC storage for the model and batches")
    parser.add_argument("--deterministic", action="store_true", help="Require deterministic PyTorch algorithms")
    parser.add_argument("--no-plot", action="store_true", help="Write CSV without requiring matplotlib")
    parser.add_argument("--no-save-model", action="store_true")

    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--blocks", nargs=4, type=int, default=[3, 3, 3, 3])
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--aug", default="auto", choices=["auto", "simple", "basic", "strong"], help="auto uses simple augmentation for fake data and strong augmentation for real data")
    parser.add_argument("--amp", action="store_true", help="Use CUDA bfloat16 autocast to reduce memory and speed up training")
    parser.add_argument("--cuda-warmup-batches", type=int, default=1, help="Warm up CUDA before measured training for fairer timing")
    parser.add_argument("--warmup-all-shapes", action="store_true",
                        help="Warm up each used train and validation batch size, including tails")
    parser.add_argument("--grad-clip", type=float, default=0.0, help="Clip gradient norm when > 0")
    parser.add_argument("--fail-on-nan", action="store_true", help="Raise immediately if loss or gradients become non-finite")

    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--sgd-lr", type=float, default=0.05)
    parser.add_argument("--sgd-momentum", type=float, default=0.9)
    parser.add_argument("--adamw-lr", type=float, default=0.001)
    parser.add_argument("--adamw-beta1", type=float, default=0.9)
    parser.add_argument("--adamw-beta2", type=float, default=0.999)
    parser.add_argument("--adamw-eps", type=float, default=1e-8)
    parser.add_argument("--muon-lr", type=float, default=0.01)
    parser.add_argument("--muon-adamw-lr", type=float, default=0.001)
    parser.add_argument("--muon-momentum", type=float, default=0.95)
    parser.add_argument("--muon-ns-steps", type=int, default=5)
    parser.add_argument("--cosine-lr", action="store_true")
    parser.add_argument("--warmup-epochs", type=int, default=0)
    args = parser.parse_args()
    for name in ("epochs", "batch_size", "width", "limit_train_batches", "limit_val_batches",
                 "limit_test_batches", "muon_ns_steps"):
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error(f"{name} must be positive")
    if not 0 <= args.warmup_epochs <= args.epochs or args.cuda_warmup_batches < 0:
        parser.error("invalid warmup settings")
    if min(args.blocks) < 1 or args.num_workers < 0 or not 0 < args.val_fraction < 1:
        parser.error("invalid model depth, worker count or validation fraction")
    for values in (args.datasets, args.optimizers, args.seeds or [args.seed]):
        if len(set(values)) != len(values):
            parser.error("duplicate datasets, optimizers and seeds are not allowed")
    return args

def choose_device(name):
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but torch.backends.mps.is_available() is False")
    return torch.device(name)


def main():
    args = parse_args()
    if args.seeds is None:
        args.seeds = [args.seed]
    else:
        args.seed = args.seeds[0]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(args.deterministic)
    torch.backends.cudnn.benchmark = not args.deterministic
    device = choose_device(args.device)
    if args.amp and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("--amp requires CUDA with bfloat16 support; omit for FP32")

    print("=" * 80)
    print("CIFAR-10 / CIFAR-100 optimizer comparison")
    print("=" * 80)
    print(f"Device: {device}")
    print(f"Datasets: {', '.join(args.datasets)}")
    print(f"Optimizers: {', '.join(args.optimizers)}")
    print(f"Seeds: {args.seeds}")
    print(f"Epochs: {args.epochs}, batch size: {args.batch_size}, fake data: {args.fake_data}")
    print(f"Model: CIFARResNet width={args.width}, blocks={tuple(args.blocks)}")

    param_counts = {}
    for num_classes in sorted({10 if d == "cifar10" else 100 for d in args.datasets}):
        model = CIFARResNet(
            num_classes=num_classes,
            width=args.width,
            blocks=tuple(args.blocks),
            dropout=args.dropout,
        )
        param_counts[str(num_classes)] = count_parameters(model)
        print(f"Initial model for {num_classes} classes: {param_counts[str(num_classes)]:,} trainable params")
    save_config(args, device, output_dir, param_counts)

    all_rows = []
    for dataset in args.datasets:
        data = load_data(dataset, args.data_dir, args.fake_data, args.aug)
        for seed in args.seeds:
            for optimizer_name in args.optimizers:
                rows = run_one_experiment(seed, dataset, optimizer_name, data, args, device, output_dir)
                all_rows.extend(rows)
                # Preserve completed runs if a later optimizer fails.
                save_csv(all_rows, output_dir)
                save_summary(all_rows, output_dir)
                save_summary_mean_std(all_rows, output_dir)
        del data

    if not args.no_plot:
        plot_results(all_rows, output_dir)
    print("Done.")


if __name__ == "__main__":
    main()
