from __future__ import annotations

import argparse
import csv
import random
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModelForImageClassification


STATIC_ASL_LABELS = [
    "a",
    "b",
    "c",
    "d",
    "e",
    "f",
    "g",
    "h",
    "i",
    "k",
    "l",
    "m",
    "n",
    "o",
    "p",
    "q",
    "r",
    "s",
    "t",
    "u",
    "v",
    "w",
    "x",
    "y",
]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
BACKEND_DIR = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Sample:
    path: Path | None
    label_id: int
    pixels: list[int] | None = None


class ASLAlphabetDataset(Dataset):
    def __init__(self, samples: list[Sample], transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        if sample.path is not None:
            image = Image.open(sample.path).convert("RGB")
        elif sample.pixels is not None:
            image = Image.new("L", (28, 28))
            image.putdata(sample.pixels)
            image = image.convert("RGB")
        else:
            raise ValueError("Sample has neither image path nor pixels.")

        if self.transform is not None:
            image = self.transform(image)
        return image, sample.label_id


def normalize_label(value: str) -> str:
    return value.strip().lower().replace("-", "_").replace(" ", "_")


def load_image_folder_samples(root: Path, label_to_id: dict[str, int]) -> list[Sample]:
    samples: list[Sample] = []
    for class_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        label = normalize_label(class_dir.name)
        if label not in label_to_id:
            continue
        for path in class_dir.rglob("*"):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                samples.append(Sample(path=path, label_id=label_to_id[label]))
    return samples


def load_sign_mnist_samples(csv_path: Path, label_to_id: dict[str, int]) -> list[Sample]:
    samples: list[Sample] = []
    # Sign MNIST uses numeric labels 0-25, excluding 9/J and 25/Z.
    numeric_to_letter = {index: chr(ord("a") + index) for index in range(26)}
    with csv_path.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            letter = numeric_to_letter[int(row["label"])]
            if letter not in label_to_id:
                continue
            pixels = [int(row[f"pixel{i}"]) for i in range(1, 785)]
            samples.append(Sample(path=None, pixels=pixels, label_id=label_to_id[letter]))
    return samples


def build_transforms(image_size: int):
    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.75, 1.0)),
            transforms.RandomRotation(degrees=12),
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.15),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize(image_size + 32),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return train_transform, eval_transform


def collate_batch(batch):
    images, labels = zip(*batch)
    return {
        "pixel_values": torch.stack(images),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def evaluate(model, dataloader, device) -> tuple[float, float]:
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0.0
    criterion = torch.nn.CrossEntropyLoss()
    with torch.no_grad():
        for batch in dataloader:
            pixel_values = batch["pixel_values"].to(device)
            labels = batch["labels"].to(device)
            logits = model(pixel_values=pixel_values).logits
            loss = criterion(logits, labels)
            predictions = logits.argmax(dim=1)
            correct += int((predictions == labels).sum().item())
            total += int(labels.numel())
            loss_sum += float(loss.item()) * int(labels.numel())
    return loss_sum / max(total, 1), correct / max(total, 1)


def train(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    label_to_id = {label: index for index, label in enumerate(STATIC_ASL_LABELS)}
    id_to_label = {index: label for label, index in label_to_id.items()}

    samples: list[Sample] = []
    if args.train_dir:
        samples.extend(load_image_folder_samples(Path(args.train_dir), label_to_id))
    if args.sign_mnist_train_csv:
        samples.extend(load_sign_mnist_samples(Path(args.sign_mnist_train_csv), label_to_id))

    if not samples:
        raise SystemExit("No training samples found. Provide --train-dir or --sign-mnist-train-csv.")

    train_transform, eval_transform = build_transforms(args.image_size)

    if args.val_dir:
        train_samples = samples
        val_samples = load_image_folder_samples(Path(args.val_dir), label_to_id)
        if not val_samples:
            raise SystemExit("No validation samples found in --val-dir.")
    elif args.sign_mnist_test_csv:
        train_samples = samples
        val_samples = load_sign_mnist_samples(Path(args.sign_mnist_test_csv), label_to_id)
    else:
        val_count = max(1, int(len(samples) * args.val_split))
        train_count = len(samples) - val_count
        generator = torch.Generator().manual_seed(args.seed)
        train_subset, val_subset = random_split(samples, [train_count, val_count], generator=generator)
        train_samples = list(train_subset)
        val_samples = list(val_subset)

    train_dataset = ASLAlphabetDataset(train_samples, transform=train_transform)
    val_dataset = ASLAlphabetDataset(val_samples, transform=eval_transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_batch,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_batch,
    )

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")

    model_source = args.model_name_or_path
    model = AutoModelForImageClassification.from_pretrained(
        model_source,
        num_labels=len(STATIC_ASL_LABELS),
        id2label=id_to_label,
        label2id=label_to_id,
        ignore_mismatched_sizes=True,
    )
    model.to(device)

    if args.freeze_backbone_epochs > 0:
        for name, parameter in model.named_parameters():
            if "classifier" not in name and "head" not in name:
                parameter.requires_grad = False

    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=args.fp16 and device.type == "cuda")
    criterion = torch.nn.CrossEntropyLoss()

    best_accuracy = 0.0
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        if epoch == args.freeze_backbone_epochs + 1:
            for parameter in model.parameters():
                parameter.requires_grad = True
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.finetune_learning_rate, weight_decay=args.weight_decay)

        model.train()
        running_loss = 0.0
        seen = 0
        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", unit="batch")
        for batch in progress:
            pixel_values = batch["pixel_values"].to(device)
            labels = batch["labels"].to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=args.fp16 and device.type == "cuda"):
                logits = model(pixel_values=pixel_values).logits
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            batch_size = int(labels.numel())
            running_loss += float(loss.item()) * batch_size
            seen += batch_size
            progress.set_postfix(loss=f"{running_loss / max(seen, 1):.4f}")

        val_loss, val_accuracy = evaluate(model, val_loader, device)
        print(f"Epoch {epoch}: val_loss={val_loss:.4f} val_accuracy={val_accuracy:.4%}")

        if val_accuracy >= best_accuracy:
            best_accuracy = val_accuracy
            model.save_pretrained(output_dir, safe_serialization=True)
            processor = AutoImageProcessor.from_pretrained(args.processor_name_or_path or model_source)
            processor.size = {"shortest_edge": args.image_size}
            processor.save_pretrained(output_dir)
            # No optimizer file is saved; the backend only needs model weights/config/processor.
            print(f"Saved best model to {output_dir} ({best_accuracy:.4%})")

    print(f"Best validation accuracy: {best_accuracy:.4%}")


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune an ASL alphabet image classifier.")
    parser.add_argument("--train-dir", help="Folder with class subfolders, e.g. asl_alphabet_train/A.")
    parser.add_argument("--val-dir", help="Optional validation folder with class subfolders.")
    parser.add_argument("--sign-mnist-train-csv", help="Optional Sign MNIST training CSV.")
    parser.add_argument("--sign-mnist-test-csv", help="Optional Sign MNIST test CSV.")
    parser.add_argument("--model-name-or-path", default="facebook/convnext-tiny-224")
    parser.add_argument("--processor-name-or-path", default=None)
    parser.add_argument("--output-dir", default=str(BACKEND_DIR / "data" / "models" / "asl_model"))
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--finetune-learning-rate", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--freeze-backbone-epochs", type=int, default=2)
    parser.add_argument("--val-split", type=float, default=0.15)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
