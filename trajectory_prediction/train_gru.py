"""Train only on train scenes; select checkpoint by complete dev-cohort ADE."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from gru_model import ResidualGRU, FEATURES, MAX_STEPS


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


@torch.no_grad()
def predict_residuals(model, data, device, batch_size=1024):
    model.eval()
    residuals = np.zeros((len(data['length']), 6, 2), dtype=np.float32)
    selected = np.flatnonzero(data['usable'])
    for start in range(0, len(selected), batch_size):
        idx = selected[start:start+batch_size]
        values = model(torch.from_numpy(data['features'][idx]).to(device),
                       torch.from_numpy(data['length'][idx])).cpu().numpy()
        residuals[idx] = values
    return residuals


def errors_from_residuals(data, residuals):
    xy = data['cv'] + np.einsum('bti,bji->btj', residuals, data['rotation'])
    return np.linalg.norm(xy-data['target_global'], axis=-1), xy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--patience', type=int, default=8)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False, parents=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(2)
    train = load_arrays(args.data/'train.npz')
    dev = load_arrays(args.data/'dev.npz')
    split = json.loads((args.data/'split.json').read_text())
    dataset_report = json.loads((args.data/'train_dataset.json').read_text())
    assert {r['scene'] for r in dataset_report['per_scene']} == set(split['train_scenes']+split['dev_scenes'])
    for name, values in (('train', train), ('dev', dev)):
        report = dataset_report[name]
        assert report['scenes'] == len(split[name+'_scenes'])
        assert report['anchors'] == len(values['labeled'])
        assert set(report['empty_prediction_scenes']) == set(split[name+'_scenes'])-set(values['scene'])
    assert {r['scene'] for r in dataset_report['per_scene'] if r['anchors'] == 0} == set(
        dataset_report['train']['empty_prediction_scenes']+dataset_report['dev']['empty_prediction_scenes'])
    assert set(train['scene']) <= set(split['train_scenes'])
    assert set(dev['scene']) <= set(split['dev_scenes'])
    assert not set(train['scene']) & set(dev['scene'])
    assert not (set(train['scene']) | set(dev['scene'])) & set(split['official_val_scenes'])
    # No val.npz or val result is read by this training program.
    keep = train['labeled'] & train['usable']
    indices = np.flatnonzero(keep)
    dataset = TensorDataset(torch.from_numpy(train['features'][indices]),
                            torch.from_numpy(train['length'][indices]),
                            torch.from_numpy(train['target_residual'][indices]))
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(dataset, batch_size=512, shuffle=True, generator=generator,
                        num_workers=0, drop_last=False)
    model = ResidualGRU(64).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = torch.nn.SmoothL1Loss(beta=1.)
    config = dict(seed=args.seed, hidden_size=64, features=FEATURES, max_steps=MAX_STEPS,
        parameters=sum(p.numel() for p in model.parameters()), epochs_limit=args.epochs,
        patience=args.patience, batch_size=512, learning_rate=1e-3, weight_decay=1e-4,
        objective='Uniform-anchor SmoothL1 on local CV residual, beta=1m',
        selection='Minimum dev mean ADE@3s over ALL labeled dev anchors, including CV fallbacks',
        short_history_fallback='Fewer than 3 observations or observed span <0.9s -> CV',
        training_anchors=int(keep.sum()), dev_labeled_anchors=int(dev['labeled'].sum()),
        train_scenes=len(split['train_scenes']), dev_scenes=len(split['dev_scenes']),
        train_scenes_with_predictions=len(set(train['scene'])),
        dev_scenes_with_predictions=len(set(dev['scene'])),
        torch_version=torch.__version__, device=args.device,
        device_name=torch.cuda.get_device_name() if args.device.startswith('cuda') else 'CPU',
        source_sha256={p.name: sha256(p) for p in (Path(__file__), Path(__file__).parent/'gru_model.py',
                                                   Path(__file__).parent/'build_gru_dataset.py')},
        dataset_sha256={name: sha256(args.data/name) for name in
                        ('train.npz', 'dev.npz', 'split.json', 'train_dataset.json')})
    (args.output/'config.json').write_text(json.dumps(config, indent=2))
    dev_mask = dev['labeled']
    baseline_errors = np.linalg.norm(dev['cv']-dev['target_global'], axis=-1)
    best_ade = float(baseline_errors[dev_mask].mean())
    best_epoch, stale, records = 0, 0, []

    def checkpoint(epoch, ade):
        torch.save(dict(state_dict=model.state_dict(), config=config, epoch=epoch, dev_ade_m=ade),
                   args.output/'best.pt')

    checkpoint(0, best_ade)
    print(f'CV initialization dev ADE={best_ade:.6f}; training {len(dataset)} anchors', flush=True)
    for epoch in range(1, args.epochs+1):
        model.train()
        tick, total_loss, count = time.perf_counter(), 0., 0
        for features, lengths, targets in loader:
            optimizer.zero_grad(set_to_none=True)
            predicted = model(features.to(args.device), lengths)
            loss = loss_fn(predicted, targets.to(args.device))
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            total_loss += float(loss.detach()) * len(features)
            count += len(features)
        residuals = predict_residuals(model, dev, args.device)
        errors, _ = errors_from_residuals(dev, residuals)
        ade = float(errors[dev_mask].mean())
        if not np.isfinite(ade):
            raise RuntimeError('Non-finite development metric')
        record = dict(epoch=epoch, loss=total_loss/count, dev_ade_m=ade,
                      dev_fde_3s_m=float(errors[dev_mask, -1].mean()),
                      elapsed_s=time.perf_counter()-tick)
        if ade < best_ade - 1e-5:
            best_ade, best_epoch, stale = ade, epoch, 0
            checkpoint(epoch, ade)
        else:
            stale += 1
        record['selected'] = best_epoch == epoch
        records.append(record)
        (args.output/'history.json').write_text(json.dumps(records, indent=2))
        print(json.dumps(record), flush=True)
        if stale >= args.patience:
            break
    report = dict(best_epoch=best_epoch, dev_ade_m=best_ade,
                  dev_cv_ade_m=float(baseline_errors[dev_mask].mean()), epochs_run=len(records),
                  checkpoint_sha256=sha256(args.output/'best.pt'), parameters=config['parameters'],
                  model_frozen_before_val=True, val_used_for_selection=False)
    (args.output/'training_summary.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
