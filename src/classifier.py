import json
import sys
import time

import torch
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms as T

from config import CLASSES, MODELS_DIR, get_device, set_seed
from data import load_split
# ---------- PART 1: images ----------
SIZE = 224
NORMALIZE = T.Compose([T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

FULL = T.Compose([T.Resize((SIZE, SIZE)), NORMALIZE])                        # the whole image
CROP = T.Compose([T.RandomResizedCrop(SIZE, scale=(0.15, 1.0)), NORMALIZE])  # a random region
TRAIN = T.Compose([T.RandomHorizontalFlip(), T.RandomChoice([FULL, CROP])])  # half and half


class SceneDataset(Dataset):
    def __init__(self, df, transform):
        self.paths, self.labels = df["path"].tolist(), df["label"].tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        image = Image.open(self.paths[i]).convert("RGB")
        return self.transform(image), self.labels[i]
# ---------- PART 2: model ----------
def build_model(pretrained=True):
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)                    # knows 1,000 ImageNet classes
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))    # new last layer: our 6 classes
    return model

# ---------- PART 3: training ----------
def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss, correct = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        scores = model(x)                                # 1. predict
        loss = nn.functional.cross_entropy(scores, y)    # 2. measure the error
        optimizer.zero_grad()
        loss.backward()                                  # 3. find how to correct each weight
        optimizer.step()                                 # 4. correct the weights a little
        total_loss += loss.item() * len(y)
        correct += (scores.argmax(1) == y).sum().item()
    return total_loss / len(loader.dataset), correct / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = 0
    for x, y in loader:
        correct += (model(x.to(device)).argmax(1).cpu() == y).sum().item()
    return correct / len(loader.dataset)


def train(epochs=3, quick=False):
    set_seed()
    device = get_device()
    train_df, val_df = load_split("classifier"), load_split("val")
    n_train, n_val = len(train_df), len(val_df)
    if quick:                                            # small test: few images, 1 epoch
        train_df, val_df, epochs = train_df.sample(320, random_state=0), val_df.sample(160, random_state=0), 1

    train_loader = DataLoader(SceneDataset(train_df, TRAIN), batch_size=64, shuffle=True, num_workers=2)
    val_loader = DataLoader(SceneDataset(val_df, FULL), batch_size=64, num_workers=2)
    model = build_model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    best, history = 0.0, []
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        loss, train_acc = train_one_epoch(model, train_loader, optimizer, device)
        t1 = time.time()
        val_acc = evaluate(model, val_loader, device)
        t2 = time.time()
        print(f"Epoch {epoch}/{epochs} | loss {loss:.3f} | train {train_acc:.1%} | validation {val_acc:.1%} | {t2 - t0:.0f}s")
        if quick:
            minutes = ((t1 - t0) * n_train / 320 + (t2 - t1) * n_val / 160) / 60
            print(f"Quick test OK. One full epoch: about {minutes:.0f} min on this computer ({device})")
            return
        history.append({"epoch": epoch, "loss": loss, "train_acc": train_acc, "val_acc": val_acc})
        (MODELS_DIR / "history.json").write_text(json.dumps(history))
        if val_acc > best:                               # keep only the best version
            best = val_acc
            torch.save(model.state_dict(), MODELS_DIR / "classifier.pt")
            print("   best so far, saved")

# ---------- PART 4: results ----------
def load_classifier(device=None):
    """The trained classifier, frozen. DQN will use it in the next steps."""
    device = device or get_device()
    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(MODELS_DIR / "classifier.pt", map_location=device))
    for p in model.parameters():
        p.requires_grad = False                          # frozen: the weights cannot change
    return model.to(device).eval()


@torch.no_grad()
def predict(model, df, transform, device):
    set_seed()                                           # same random crops every time
    predictions = []
    for x, _ in DataLoader(SceneDataset(df, transform), batch_size=64):
        predictions += model(x.to(device)).argmax(1).tolist()
    return predictions


def report():
    from viz import plot_confusion_matrix, plot_training_curves

    device = get_device()
    model, val_df = load_classifier(device), load_split("val")
    labels = val_df["label"].tolist()

    full = predict(model, val_df, FULL, device)
    crop = predict(model, val_df, CROP, device)
    full_ok = sum(a == b for a, b in zip(full, labels))
    crop_ok = sum(a == b for a, b in zip(crop, labels))
    print(f"Full images : {full_ok}/{len(labels)} correct = {full_ok / len(labels):.2%}  <- DQN must beat this")
    print(f"Random crops: {crop_ok}/{len(labels)} correct = {crop_ok / len(labels):.2%}")
    print(classification_report(labels, full, target_names=CLASSES, digits=3))

    plot_training_curves(json.loads((MODELS_DIR / "history.json").read_text()))
    plot_confusion_matrix(confusion_matrix(labels, full))


if __name__ == "__main__":
    if "--report" in sys.argv:
        report()
    else:
        train(quick="--quick" in sys.argv)