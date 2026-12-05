import cv2
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import pyplot as plt
from torch import optim
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from greenville import paths
from greenville.networks.AutoEncoderModel import AutoEncoder

IMAGE_SIZE = (360, 160)  # (width, height) as expected by cv2.resize
FRAME_STRIDE = 8  # keep every Nth frame of each video
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
CHECKPOINT_EVERY = 10  # epochs
CHECKPOINT_PATH = paths.MODELS_DIR / "checkpoint.pth"
BEST_WEIGHTS_PATH = paths.MODELS_DIR / "autoencoder_best_weights.pth"


def load_video_frames(video_path, stride):
    video = cv2.VideoCapture(str(video_path))
    frames = []
    index = 0
    while True:
        if index % stride == 0:
            ret, frame = video.read()
            if not ret:
                break
            frame = cv2.resize(frame, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        elif not video.grab():
            break
        index += 1
    video.release()
    return frames


class ImageDataset(Dataset):
    def __init__(self, frames):
        # Stored as uint8 on the CPU; converted to float per item to keep memory low
        self.images = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        return self.images[idx].float() / 255.0


def create_dataloaders(device):
    video_paths = sorted(p for p in paths.RAW_VIDEOS_DIR.iterdir() if p.suffix.lower() == ".mp4")
    frames_per_video = [
        load_video_frames(video_path, FRAME_STRIDE)
        for video_path in tqdm(video_paths, desc="Loading videos")
    ]

    # Validate on a whole held-out video so near-identical neighbouring frames never straddle the split
    train_frames = [frame for frames in frames_per_video[:-1] for frame in frames]
    val_frames = frames_per_video[-1]
    print(f"Loaded {len(train_frames)} training frames and {len(val_frames)} validation frames")

    pin_memory = device.type == "cuda"
    train_loader = DataLoader(ImageDataset(train_frames), batch_size=BATCH_SIZE, shuffle=True, pin_memory=pin_memory)
    val_loader = DataLoader(ImageDataset(val_frames), batch_size=BATCH_SIZE, pin_memory=pin_memory)
    return train_loader, val_loader


def reconstruction_loss(outputs, targets):
    # L1 keeps edges sharp; MSE penalises large errors
    return F.l1_loss(outputs, targets) + F.mse_loss(outputs, targets)


def augment(images):
    # Random brightness/contrast so the model isn't tied to one lighting condition
    gain = torch.empty(images.size(0), 1, 1, 1, device=images.device).uniform_(0.8, 1.2)
    bias = torch.empty_like(gain).uniform_(-0.1, 0.1)
    return (images * gain + bias).clamp(0, 1)


def run_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    with torch.set_grad_enabled(training):
        for images in loader:
            images = images.to(device, non_blocking=True)
            if training:
                images = augment(images)
            loss = reconstruction_loss(model(images), images)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * images.size(0)
    return total_loss / len(loader.dataset)


def build_training_state(device):
    model = AutoEncoder().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=3)
    return model, optimizer, scheduler


def save_checkpoint(model, optimizer, scheduler, epoch, train_losses, val_losses):
    torch.save({
        "epoch": epoch,  # number of completed epochs
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "train_losses": train_losses,
        "val_losses": val_losses,
    }, CHECKPOINT_PATH)


def load_checkpoint(device):
    if not CHECKPOINT_PATH.exists():
        return None
    try:
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
        model, optimizer, scheduler = build_training_state(device)
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])
    except Exception as e:
        print(f"Ignoring existing checkpoint (old format or incompatible model): {type(e).__name__}")
        return None
    return model, optimizer, scheduler, checkpoint


def train(model, optimizer, scheduler, device, start_epoch, target_epochs, train_losses, val_losses):
    print("Preparing dataset")
    train_loader, val_loader = create_dataloaders(device)

    best_val_loss = min(val_losses, default=float("inf"))
    epoch = start_epoch
    with tqdm(total=target_epochs, initial=start_epoch) as pbar:
        for epoch in range(start_epoch, target_epochs):
            train_loss = run_epoch(model, train_loader, device, optimizer)
            val_loss = run_epoch(model, val_loader, device)
            scheduler.step(val_loss)
            train_losses.append(train_loss)
            val_losses.append(val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), BEST_WEIGHTS_PATH)

            if (epoch + 1) % CHECKPOINT_EVERY == 0:
                save_checkpoint(model, optimizer, scheduler, epoch + 1, train_losses, val_losses)

            pbar.update(1)
            pbar.set_description(f"Train {train_loss:.4f} | Val {val_loss:.4f}")

    save_checkpoint(model, optimizer, scheduler, max(start_epoch, target_epochs), train_losses, val_losses)


def render_test_video(model, device):
    # Output is original (left) next to reconstruction (right)
    video = cv2.VideoCapture(str(paths.TEST_VIDEO))
    width, height = IMAGE_SIZE
    writer = cv2.VideoWriter(
        str(paths.OUTPUTS_DIR / "outputVideo.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"),
        video.get(cv2.CAP_PROP_FPS),
        (width * 2, height),
        True,
    )

    model.eval()
    with torch.no_grad(), tqdm(total=video.get(cv2.CAP_PROP_FRAME_COUNT)) as pbar:
        while True:
            ret, frame = video.read()
            if not ret:
                break
            frame = cv2.resize(frame, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).to(device)[None]
            output = model(tensor).squeeze(0).permute(1, 2, 0).cpu().numpy()
            output = (output * 255).clip(0, 255).astype(np.uint8)
            output_bgr = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)
            writer.write(np.hstack([frame, output_bgr]))
            pbar.update(1)

    video.release()
    writer.release()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        print(f"WARNING: CUDA not available, training on CPU (torch {torch.__version__}, "
              f"built for CUDA: {torch.version.cuda}). Install a CUDA build of PyTorch to use the GPU.")
    state = load_checkpoint(device)

    print("1: Start training a model from scratch (WARNING: overwrites checkpoint)")
    print("2: Continue training from last checkpoint")
    print("3: Save last checkpoint as model")
    print("4: Render test video of checkpoint model")
    print("5: Generate loss image")
    mode_selection = int(input("Please choose from the modes listed above: "))

    if mode_selection == 1:
        epochs = int(input("Please enter the number of epochs you would like to train with: "))
        model, optimizer, scheduler = build_training_state(device)
        train(model, optimizer, scheduler, device, 0, epochs, [], [])
        return

    if state is None:
        print("No usable checkpoint found. Run mode 1 first.")
        return
    model, optimizer, scheduler, checkpoint = state

    if mode_selection == 2:
        epoch_count = checkpoint["epoch"]
        print(f"Continuing from checkpoint {epoch_count}")
        target_epochs = int(input("Please provide the target number of epochs to use: "))
        train(model, optimizer, scheduler, device, epoch_count, target_epochs,
              checkpoint["train_losses"], checkpoint["val_losses"])
    elif mode_selection == 3:
        torch.save(model, paths.MODELS_DIR / "model.pth")
        print("Saved checkpoint as model")
        torch.save(model.state_dict(), paths.MODELS_DIR / "model_weights.pth")
        print("Saved model weights")
    elif mode_selection == 4:
        render_test_video(model, device)
    elif mode_selection == 5:
        plt.plot(checkpoint["train_losses"], label="train")
        plt.plot(checkpoint["val_losses"], label="validation")
        plt.xlabel("epoch")
        plt.ylabel("L1 + MSE loss")
        plt.legend()
        plt.savefig(paths.OUTPUTS_DIR / "loss.png")
    else:
        print("Unrecognized operation, stopping..")
        exit(1)


if __name__ == "__main__":
    main()
        
        
        
    
            
    
        
    
