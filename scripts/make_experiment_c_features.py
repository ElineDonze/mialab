"""Experiment C (E12): separates the training goal from the layer resolution of the learned features.

The U-Net features (trained to segment, full resolution) beat the autoencoder features (trained to rebuild the
image, 1/4 resolution). Two new feature sets change only the resolution:

- ``--kind unet_low`` (part a): the 16 stored ``unet_single`` maps, averaged over a 5 x 5 x 5 box and kept at
  every 4th voxel, i.e. the stride-4 grid of the autoencoder bottleneck (value i at voxel 4 * i). The pipeline
  upsamples them linearly, as the autoencoder features. Needs only numpy/scipy (CPU, no network).
- ``--kind ae_full`` (part b): the last hidden layer of the autoencoder's decoder (16 channels after the ReLU,
  before the output convolution), at full resolution, as the U-Net features. Uses the trained autoencoder
  (scripts/train_autoencoder.py); nothing is trained here. A CPU is enough.

Both are stored for the training and the test subjects (features only; the test labels are never read).
Feature groups: ``deep_unet_single_low`` and ``deep_autoencoder_full`` (mialab/features/deep.py).

    python scripts/make_experiment_c_features.py --kind unet_low
    python scripts/make_experiment_c_features.py --kind ae_full --device cpu
"""
import argparse
import json
import os
import sys
import timeit

import numpy as np
import scipy.ndimage

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mialab.features.deep as deep  # noqa: E402
import mialab.utilities.config as cfg  # noqa: E402
import mialab.utilities.feature_cache as fcache  # noqa: E402
import mialab.utilities.paths as paths  # noqa: E402

BOX = 5  # odd, so the box is centred on the kept voxel


def unet_low(cache, subject: str) -> tuple:
    """The unet_single maps of one subject at stride 4 (box average, then every 4th voxel)."""
    source = deep.stored_path(os.path.join(cache.root, subject), 'unet_single')
    if not os.path.exists(source):
        raise FileNotFoundError(f'{source} is missing: run scripts/train_unet_features.py --fold all --single')
    with np.load(source) as stored:
        maps, shape, fit = stored['maps'], stored['shape'], stored['fit_subjects']
    low = np.stack([scipy.ndimage.uniform_filter(m.astype(np.float32), size=BOX, mode='nearest')
                    [::deep.STRIDE, ::deep.STRIDE, ::deep.STRIDE] for m in maps])
    return low.astype(np.float16), shape, fit


def main(args):
    config = cfg.load_config(args.config)
    network = {'unet_low': 'unet_single_low', 'ae_full': 'autoencoder_full'}[args.kind]
    caches = [fcache.FeatureCache(config, split, args.data_dir, args.cache_dir) for split in ('train', 'test')]
    start = timeit.default_timer()

    if args.kind == 'ae_full':
        import torch
        from extract_deep_features import pad_end
        from train_autoencoder import AutoEncoder, load_subject
        if args.device == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('No GPU found; pass --device cpu')
        torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
        model_path = os.path.join(args.cache_dir, caches[0].prep_key,
                                  f'deep_autoencoder_v{deep.EXTRACTION_VERSION}.pt')
        if not os.path.exists(model_path):
            raise FileNotFoundError(f'{model_path} is missing: run scripts/train_autoencoder.py first')
        saved = torch.load(model_path, map_location='cpu', weights_only=False)
        model = AutoEncoder().to(args.device)
        model.load_state_dict(saved['state_dict'])
        model.eval()
        hidden = torch.nn.Sequential(model.encoder, *list(model.decoder)[:-1])  # stops before the output conv
        fit_subjects = np.array(saved['fit_subjects'])

    info = {'network': network, 'kind': args.kind, 'subjects': {}}
    for cache in caches:
        cache.ensure_preprocessed(cache.subject_ids)
        for subject in cache.subject_ids:
            path = deep.stored_path(os.path.join(cache.root, subject), network)
            if os.path.exists(path) and not args.overwrite:
                continue
            t0 = timeit.default_timer()
            if args.kind == 'unet_low':
                maps, shape, fit = unet_low(cache, subject)
            else:
                volume, _ = load_subject(cache, subject)
                with torch.inference_mode():
                    x = torch.from_numpy(pad_end(volume, (1, 2, 3)))[None].to(args.device)
                    out = hidden(x)[0]
                z, y, w = volume.shape[1:]
                maps = out[:, :z, :y, :w].half().cpu().numpy()
                shape, fit = np.array(volume.shape[1:]), fit_subjects
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = path + f'.tmp{os.getpid()}.npz'
            np.savez(tmp, maps=maps, shape=np.array(shape), network=network, fit_subjects=fit)
            os.replace(tmp, path)
            info['subjects'][subject] = {'split': cache.split,
                                         'stored': list(maps.shape),
                                         'seconds': round(timeit.default_timer() - t0, 1)}
            print(f'  {subject}: stored {maps.shape} ({timeit.default_timer() - t0:.0f} s)', flush=True)

    info['seconds'] = round(timeit.default_timer() - start)
    info['box'] = BOX if args.kind == 'unet_low' else None
    print(json.dumps(info, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Stores the experiment C features (E12)')
    parser.add_argument('--kind', choices=('unet_low', 'ae_full'), required=True)
    parser.add_argument('--config', type=str, default=os.path.join(paths.REPO_DIR, 'configs', 'default.toml'))
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--overwrite', action='store_true', help='Recompute stored features.')
    parser.add_argument('--data_dir', type=str, default=paths.DATA_DIR)
    parser.add_argument('--cache_dir', type=str, default=paths.CACHE_DIR)
    main(parser.parse_args())
