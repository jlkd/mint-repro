import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.utils.data import DataLoader

from mint.config import SDATConfig, SDATTrainConfig
from mint.data import LiberoChunkDataset, collate
from mint.sdat.tokenizer import SDATTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", default="/home/jykd/Downloads/libero_spatial")
    parser.add_argument("--iters", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--log_every", type=int, default=20)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    sdat_cfg = SDATConfig()
    train_cfg = SDATTrainConfig()
    batch_size = args.batch_size or train_cfg.batch_size

    dataset = LiberoChunkDataset(args.data_root, horizon=sdat_cfg.action_horizon)
    print(f"Loaded {len(dataset)} action chunks from {args.data_root}")

    loader = DataLoader(
        dataset,
        batch_size=min(batch_size, len(dataset)),
        shuffle=True,
        collate_fn=collate,
        num_workers=0,
        drop_last=True,
    )

    model = SDATTokenizer(sdat_cfg).to(device)
    optim = torch.optim.AdamW(
        model.parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay
    )

    step = 0
    running = {"loss": 0.0, "spectral_loss": 0.0, "vq_loss": 0.0, "recon_l1": 0.0}
    while step < args.iters:
        for batch in loader:
            if step >= args.iters:
                break
            actions = batch["actions"].to(device)

            out = model(actions)
            optim.zero_grad()
            out["loss"].backward()
            optim.step()

            for k in running:
                running[k] += out[k].item()
            step += 1

            if step % args.log_every == 0:
                avg = {k: v / args.log_every for k, v in running.items()}
                print(
                    f"step {step}/{args.iters} "
                    f"loss={avg['loss']:.4f} spectral={avg['spectral_loss']:.4f} "
                    f"vq={avg['vq_loss']:.4f} l1={avg['recon_l1']:.4f}"
                )
                running = {k: 0.0 for k in running}

    ckpt_path = Path(__file__).resolve().parents[1] / "checkpoints" / "sdat_libero_spatial.pt"
    ckpt_path.parent.mkdir(exist_ok=True)
    torch.save({"model": model.state_dict(), "config": sdat_cfg}, ckpt_path)
    print(f"Saved checkpoint to {ckpt_path}")


if __name__ == "__main__":
    main()
