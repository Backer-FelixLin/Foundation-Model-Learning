"""Unit 7 A组代码的可导入版本，供Unit 8 Notebook复用。

导入本模块仅定义模型与函数，不读取数据，也不启动训练。
build_model_A()创建未训练模型；train_model_A()显式重新训练A组。
"""

from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision.datasets import FashionMNIST
from torchvision.transforms import ToTensor


DEVICE = torch.device("cpu")
BATCH_SIZE = 128
DATA_ROOT = (
    Path(__file__).resolve().parents[1]
    / "Unit2_Datasets_and_DataLoaders"
    / "data"
)


class FashionDropoutMLP(nn.Module):
    def __init__(self, p=0.0):
        super().__init__()
        self.flatten = nn.Flatten(start_dim=1)
        self.fc1 = nn.Linear(784, 256)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p)
        self.fc2 = nn.Linear(256, 10)

    def forward(self, X):
        X_flat = self.flatten(X)
        H = self.relu(self.fc1(X_flat))
        H = self.dropout(H)
        return self.fc2(H)


def build_model_A():
    """按Unit 7的共同起点创建p=0的未训练模型，不恢复旧会话参数。"""
    generator = torch.Generator().manual_seed(42)
    initial_W1 = torch.randn(
        784, 256, generator=generator, dtype=torch.float32
    ) * 0.01
    initial_W2 = torch.randn(
        256, 10, generator=generator, dtype=torch.float32
    ) * 0.01

    model = FashionDropoutMLP(p=0.0).to(
        device=DEVICE, dtype=torch.float32
    )
    with torch.no_grad():
        model.fc1.weight.copy_(initial_W1.T)
        model.fc1.bias.zero_()
        model.fc2.weight.copy_(initial_W2.T)
        model.fc2.bias.zero_()
    return model


def make_loaders(data_root=None):
    """创建原50000/10000划分；每次调用均重建种子为123的训练加载器。"""
    root = DATA_ROOT if data_root is None else Path(data_root)
    full_train = FashionMNIST(
        root=str(root), train=True, transform=ToTensor(), download=False
    )
    train_dataset, val_dataset = random_split(
        full_train,
        [50000, 10000],
        generator=torch.Generator().manual_seed(42),
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(123),
        drop_last=False,
        num_workers=0,
    )
    train_eval_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
    )
    return train_loader, train_eval_loader, val_loader, list(full_train.classes)


def train_one_epoch(model, loader, loss_fn, optimizer):
    model.train()
    for X, y in loader:
        X, y = X.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        logits = model(X)
        loss = loss_fn(logits, y)
        loss.backward()
        optimizer.step()


def evaluate(model, loader, loss_fn):
    model.eval()
    loss_sum, correct_sum, sample_count = 0.0, 0, 0
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            logits = model(X)
            n = y.numel()
            loss_sum += loss_fn(logits, y).item() * n
            correct_sum += (logits.argmax(dim=1) == y).sum().item()
            sample_count += n
    return loss_sum / sample_count, correct_sum / sample_count


def train_model_A(num_epochs=10, data_root=None):
    """在调用者会话中重新训练A组，返回模型、日志、验证加载器、类别名。

    复现本项目的A组配置时使用num_epochs=10。本函数不运行官方测试集，
    不写入参数文件；后续保存与加载练习在Notebook中完成。
    """
    model = build_model_A()
    train_loader, train_eval_loader, val_loader, classes = make_loaders(data_root)
    loss_fn = nn.CrossEntropyLoss(reduction="mean")
    optimizer = torch.optim.SGD(
        model.parameters(), lr=0.1, momentum=0.0, weight_decay=0.0
    )
    torch.manual_seed(2026)
    history = []

    for epoch in range(num_epochs):
        train_one_epoch(model, train_loader, loss_fn, optimizer)
        train_loss, train_acc = evaluate(model, train_eval_loader, loss_fn)
        val_loss, val_acc = evaluate(model, val_loader, loss_fn)
        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
        })
        print(
            f"A (p=0.0), epoch {epoch + 1:02d}: "
            f"train loss {train_loss:.4f}, acc {train_acc:.2%}; "
            f"val loss {val_loss:.4f}, acc {val_acc:.2%}"
        )

    return model, history, val_loader, classes
