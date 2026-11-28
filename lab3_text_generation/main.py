
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from model import TextGenerationModel


# ============================================================
# НАСТРОЙКИ
# ============================================================

SEED = 42

DATASET_PATH = Path("dataset/warandpeace.txt")
MODEL_DIR = Path("models")
RESULTS_DIR = Path("results")

BATCH_SIZE = 64
SEQ_LENGTH = 100

EMBEDDING_DIM = 128
HIDDEN_DIM = 256
NUM_LAYERS = 2
DROPOUT = 0.2

EPOCHS = 30
STEPS_PER_EPOCH = 300
VALIDATION_STEPS = 50

LEARNING_RATE = 0.001

MODEL_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)


# ============================================================
# ВОСПРОИЗВОДИМОСТЬ
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

print("Устройство:", DEVICE)


# ============================================================
# ЗАГРУЗКА И ПОДГОТОВКА ТЕКСТА
# ============================================================

def load_text():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Не найден файл: {DATASET_PATH}"
        )

    text = DATASET_PATH.read_text(
        encoding="utf-8"
    )

    text = text.replace("\ufeff", "")
    text = text.replace("\r\n", "\n")

    print("\n========== ДАННЫЕ ==========")
    print("Количество символов:", len(text))

    return text


def prepare_data(text):
    chars = sorted(set(text))

    char_to_idx = {
        char: idx
        for idx, char in enumerate(chars)
    }

    idx_to_char = {
        idx: char
        for char, idx in char_to_idx.items()
    }

    encoded = np.array(
        [char_to_idx[char] for char in text],
        dtype=np.int64
    )

    split_index = int(len(encoded) * 0.9)

    train_data = torch.tensor(
        encoded[:split_index],
        dtype=torch.long
    )

    val_data = torch.tensor(
        encoded[split_index:],
        dtype=torch.long
    )

    print("Размер словаря:", len(chars))
    print("Обучающих символов:", len(train_data))
    print("Валидационных символов:", len(val_data))

    with open(
        MODEL_DIR / "vocabulary.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            chars,
            file,
            ensure_ascii=False,
            indent=2
        )

    return train_data, val_data, char_to_idx, idx_to_char


# ============================================================
# ФОРМИРОВАНИЕ ПАКЕТОВ
# ============================================================

def get_batch(data):
    max_start = len(data) - SEQ_LENGTH - 1

    starts = torch.randint(
        0,
        max_start,
        (BATCH_SIZE,)
    )

    x = torch.stack([
        data[start:start + SEQ_LENGTH]
        for start in starts
    ])

    y = torch.stack([
        data[start + 1:start + SEQ_LENGTH + 1]
        for start in starts
    ])

    return x.to(DEVICE), y.to(DEVICE)


# ============================================================
# ОБУЧЕНИЕ
# ============================================================

def train_model(model, train_data, val_data):
    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    history = {
        "train_loss": [],
        "val_loss": []
    }

    best_val_loss = float("inf")

    print("\n========== ОБУЧЕНИЕ ==========")

    for epoch in range(EPOCHS):
        model.train()

        train_losses = []

        for step in range(STEPS_PER_EPOCH):
            x, y = get_batch(train_data)

            optimizer.zero_grad()

            logits, _ = model(x)

            loss = criterion(
                logits.reshape(-1, logits.size(-1)),
                y.reshape(-1)
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            train_losses.append(loss.item())

        train_loss = float(np.mean(train_losses))

        # Валидация
        model.eval()

        val_losses = []

        with torch.no_grad():
            for _ in range(VALIDATION_STEPS):
                x, y = get_batch(val_data)

                logits, _ = model(x)

                loss = criterion(
                    logits.reshape(-1, logits.size(-1)),
                    y.reshape(-1)
                )

                val_losses.append(loss.item())

        val_loss = float(np.mean(val_losses))

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        print(
            f"Эпоха {epoch + 1:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss

            torch.save(
                model.state_dict(),
                MODEL_DIR / "best_model.pth"
            )

            print("  -> Сохранена лучшая модель")

    print("\nОбучение завершено.")
    print("Минимальный Validation Loss:", best_val_loss)

    return history


# ============================================================
# ГЕНЕРАЦИЯ ТЕКСТА
# ============================================================

def generate_text(
    model,
    start_text,
    char_to_idx,
    idx_to_char,
    max_length=500,
    temperature=0.8,
    top_k=20
):
    model.eval()

    # Начальная фраза должна состоять из известных символов.
    unknown = [
        char for char in start_text
        if char not in char_to_idx
    ]

    if unknown:
        raise ValueError(
            f"Неизвестные символы в начальной фразе: {unknown}"
        )

    input_ids = [
        char_to_idx[char]
        for char in start_text
    ]

    generated = list(start_text)

    with torch.no_grad():
        for _ in range(max_length):
            context = input_ids[-SEQ_LENGTH:]

            x = torch.tensor(
                [context],
                dtype=torch.long,
                device=DEVICE
            )

            logits, _ = model(x)

            next_logits = logits[0, -1, :]

            next_logits = next_logits / temperature

            if top_k is not None:
                values, _ = torch.topk(
                    next_logits,
                    min(top_k, next_logits.numel())
                )

                threshold = values[-1]

                next_logits[next_logits < threshold] = -float("inf")

            probabilities = torch.softmax(
                next_logits,
                dim=-1
            )

            next_idx = torch.multinomial(
                probabilities,
                num_samples=1
            ).item()

            input_ids.append(next_idx)
            generated.append(idx_to_char[next_idx])

    return "".join(generated)


# ============================================================
# ГРАФИК ОБУЧЕНИЯ
# ============================================================

def save_training_plot(history):
    plt.figure(figsize=(10, 6))

    epochs = range(1, EPOCHS + 1)

    plt.plot(
        epochs,
        history["train_loss"],
        marker="o",
        label="Train Loss"
    )

    plt.plot(
        epochs,
        history["val_loss"],
        marker="o",
        label="Validation Loss"
    )

    plt.xlabel("Эпоха")
    plt.ylabel("Loss")
    plt.title("Обучение символьной LSTM-модели")

    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "training_loss.png",
        dpi=150
    )

    plt.close()


# ============================================================
# ГЛАВНАЯ ПРОГРАММА
# ============================================================

def main():
    text = load_text()

    (
        train_data,
        val_data,
        char_to_idx,
        idx_to_char
    ) = prepare_data(text)

    model = TextGenerationModel(
        vocab_size=len(char_to_idx),
        embedding_dim=EMBEDDING_DIM,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT
    ).to(DEVICE)

    print("\nКоличество параметров модели:",
          sum(p.numel() for p in model.parameters()))

    history = train_model(
        model,
        train_data,
        val_data
    )

    # Загружаем лучшую модель
    model.load_state_dict(
        torch.load(
            MODEL_DIR / "best_model.pth",
            map_location=DEVICE
        )
    )

    save_training_plot(history)

    # Сохраняем историю обучения
    with open(
        RESULTS_DIR / "training_history.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            history,
            file,
            ensure_ascii=False,
            indent=2
        )

    # Генерация текста
    prompts = [
        "Князь Андрей",
        "Пьер",
        "Война и мир"
    ]

    generated_results = []

    print("\n========== ГЕНЕРАЦИЯ ТЕКСТА ==========")

    for prompt in prompts:
        generated = generate_text(
            model,
            prompt,
            char_to_idx,
            idx_to_char,
            max_length=500,
            temperature=0.8,
            top_k=20
        )

        generated_results.append(
            f"НАЧАЛЬНАЯ ФРАЗА: {prompt}\n\n"
            f"{generated}\n\n"
            f"{'=' * 70}\n"
        )

        print("\n", generated, "\n")

    with open(
        RESULTS_DIR / "generated_text.txt",
        "w",
        encoding="utf-8"
    ) as file:
        file.writelines(generated_results)

    print("\nВсе результаты сохранены.")
    print("Модель:", MODEL_DIR / "best_model.pth")
    print("График:", RESULTS_DIR / "training_loss.png")
    print("Генерация:", RESULTS_DIR / "generated_text.txt")


if __name__ == "__main__":
    main()
