"""Deep features: per-voxel features from pretrained convolutional networks (16 features per network).

Three networks with the same architecture (ResNet-50) but different pretraining data are compared:

- ``deep_resnet_imagenet``: 2D, natural photos (ImageNet, torchvision weights)
- ``deep_radimagenet``: 2D, radiology images (RadImageNet: CT, MRI, ultrasound)
- ``deep_medicalnet``: 3D, medical volumes (MedicalNet, Tencent)

The two 2D networks are also used in two 2.5D variants (``_25d``: the neighbouring axial slices as the 3 colour
channels; ``_3planes``: axial, coronal and sagittal slices, see scripts/extract_deep_features.py).

The networks are not trained or fine-tuned; they only describe the image around each voxel. Running them needs
PyTorch, so it is done once by ``scripts/extract_deep_features.py`` (a separate environment, see
``requirements-deep.txt``) and stored next to the cached images. The feature groups here only load the stored
features and need no PyTorch.

How the stored features are made (see the script for details):

1. T1w and T2w are passed through the network separately (2D networks: axial slice by slice).
2. Hypercolumns: the outputs of ``layer1`` (stride 4) and ``layer2`` (stride 8, upsampled to stride 4) are
   concatenated, so every position has local and slightly more global descriptors.
3. PCA reduces the channels to 16. The PCA is fitted on the 20 training subjects only (images, never labels);
   the test subjects are only projected.
4. The 16 maps are stored at stride 4 (value i at voxel 4 * i) and upsampled to the image grid here (linear
   interpolation).

``deep_autoencoder`` is different: a small 3D autoencoder trained on our 20 training subjects
(scripts/train_autoencoder.py); its 16 bottleneck maps are stored in the same way (stride 4 in all axes, no PCA).

No labels are used anywhere, so the groups are not fold dependent.
"""
import os

import numpy as np
import scipy.ndimage

from mialab.features import FeatureGroup

#: Increase when the extraction changes (layers, input scaling, PCA); old stored features are then not used.
EXTRACTION_VERSION = 1
N_COMPONENTS = 16
STRIDE = 4  # stored grid: every 4th voxel along the downsampled axes

#: network name -> axes of the image array (z, y, x) that are downsampled by the network
NETWORKS = {
    'resnet_imagenet': (1, 2),   # 2D on axial slices: y and x
    'radimagenet': (1, 2),
    'medicalnet': (0, 1, 2),     # 3D
    'resnet_imagenet_25d': (1, 2),         # 2.5D: neighbouring axial slices as the 3 colour channels
    'radimagenet_25d': (1, 2),
    'resnet_imagenet_3planes': (0, 1, 2),  # 2.5D: axial, coronal and sagittal slices, every 4th voxel
    'radimagenet_3planes': (0, 1, 2),
    'autoencoder': (0, 1, 2),    # 3D autoencoder trained on our training subjects (scripts/train_autoencoder.py)
    'unet': (),                  # supervised 3D U-Net, stored at full resolution (scripts/train_unet_features.py)
    'unet_prob': (),             # its 6 softmax probabilities, full resolution
    'unet_single': (),           # hidden layer of ONE U-Net trained on all 20 training subjects (final test only)
    # experiment C (E12): training goal vs layer resolution (scripts/make_experiment_c_features.py)
    'unet_single_low': (0, 1, 2),  # the 16 unet_single maps brought to the stride-4 grid of the autoencoder
    'autoencoder_full': (),        # last hidden decoder layer of the autoencoder (16 ch., full resolution)
    # layer comparison: one layer of the ImageNet ResNet-50 on axial slices instead of layer1 + layer2
    'resnet_imagenet_layer1': (1, 2),
    'resnet_imagenet_layer2': (1, 2),
    'resnet_imagenet_layer3': (1, 2),
    'resnet_imagenet_layer4': (1, 2),
}


def stored_path(subject_dir: str, network: str) -> str:
    """The file with the stored features of one subject and network."""
    return os.path.join(subject_dir, 'deep', f'{network}_v{EXTRACTION_VERSION}.npz')


def upsample(maps: np.ndarray, axes: tuple, shape: tuple) -> np.ndarray:
    """Upsamples stored maps (components first) by STRIDE along ``axes`` to the image ``shape``.

    Stored value i lies at voxel STRIDE * i (the networks pad only at the end, and the centre of their stride-4
    outputs is the input voxel 4 * i), so voxel v reads the stored grid at v / STRIDE with linear interpolation.
    """
    if not axes:  # stored at full resolution
        return maps.astype(np.float32)
    matrix = np.array([1.0 / STRIDE if axis in axes else 1.0 for axis in range(3)])
    result = np.empty((maps.shape[0],) + tuple(shape), dtype=np.float32)
    for i, component in enumerate(maps):
        result[i] = scipy.ndimage.affine_transform(component.astype(np.float32), matrix, output_shape=tuple(shape),
                                                   order=1, mode='nearest')
    return result


class _DeepFeatures(FeatureGroup):
    """Loads the stored features of one pretrained network (``n_components`` of the 16 PCA components)."""

    network = ''
    defaults = {'n_components': N_COMPONENTS}
    version = EXTRACTION_VERSION

    def __init__(self, **params):
        super().__init__(**params)
        if not 1 <= self.params['n_components'] <= N_COMPONENTS:
            raise ValueError(f'n_components of "{self.name}" must be between 1 and {N_COMPONENTS}')

    def compute(self, images):
        raise RuntimeError(f'Feature group "{self.name}" needs the subject folder (compute_for_subject)')

    def compute_for_subject(self, images, subject_dir):
        path = stored_path(subject_dir, self.network)
        if not os.path.exists(path):
            raise FileNotFoundError(f'{path} is missing. Run scripts/extract_deep_features.py --network '
                                    f'{self.network} first (see ubelix/extract_deep_features.sbatch)')
        with np.load(path) as stored:
            maps = stored['maps'][:self.params['n_components']]
            shape = tuple(int(s) for s in stored['shape'])
        expected = images['T1w'].GetSize()[::-1]
        if shape != expected:
            raise ValueError(f'{path} was made for an image of shape {shape}, but the image has shape {expected}')
        maps = upsample(maps, NETWORKS[self.network], shape)
        return {f'pc{i + 1:02d}': maps[i] for i in range(len(maps))}


class ResNetImageNet(_DeepFeatures):
    """ResNet-50 pretrained on ImageNet (natural photos), applied to axial slices."""
    name = 'deep_resnet_imagenet'
    network = 'resnet_imagenet'


class RadImageNet(_DeepFeatures):
    """ResNet-50 pretrained on RadImageNet (radiology images), applied to axial slices."""
    name = 'deep_radimagenet'
    network = 'radimagenet'


class ResNetImageNet25D(_DeepFeatures):
    """ResNet-50 (ImageNet) on axial slices, with the neighbouring slices as colour channels (2.5D)."""
    name = 'deep_resnet_imagenet_25d'
    network = 'resnet_imagenet_25d'


class RadImageNet25D(_DeepFeatures):
    """ResNet-50 (RadImageNet) on axial slices, with the neighbouring slices as colour channels (2.5D)."""
    name = 'deep_radimagenet_25d'
    network = 'radimagenet_25d'


class ResNetImageNet3Planes(_DeepFeatures):
    """ResNet-50 (ImageNet) on axial, coronal and sagittal slices (2.5D)."""
    name = 'deep_resnet_imagenet_3planes'
    network = 'resnet_imagenet_3planes'


class RadImageNet3Planes(_DeepFeatures):
    """ResNet-50 (RadImageNet) on axial, coronal and sagittal slices (2.5D)."""
    name = 'deep_radimagenet_3planes'
    network = 'radimagenet_3planes'


class MedicalNet(_DeepFeatures):
    """3D ResNet-50 pretrained by MedicalNet on 23 medical datasets."""
    name = 'deep_medicalnet'
    network = 'medicalnet'


class AutoEncoder(_DeepFeatures):
    """Bottleneck of a small 3D autoencoder trained on the training subjects (images only, no labels).

    Not pretrained elsewhere: scripts/train_autoencoder.py trains it and stores its 16 bottleneck maps (no PCA).
    """
    name = 'deep_autoencoder'
    network = 'autoencoder'


class _ResNetImageNetLayer(_DeepFeatures):
    """One layer of the ImageNet ResNet-50 on axial slices (layer comparison), PCA to 16 at the layer's stride."""


class ResNetImageNetLayer1(_ResNetImageNetLayer):
    """Layer1 only (stride 4, 2 x 256 channels)."""
    name = 'deep_resnet_imagenet_layer1'
    network = 'resnet_imagenet_layer1'


class ResNetImageNetLayer2(_ResNetImageNetLayer):
    """Layer2 only (stride 8, 2 x 512 channels)."""
    name = 'deep_resnet_imagenet_layer2'
    network = 'resnet_imagenet_layer2'


class ResNetImageNetLayer3(_ResNetImageNetLayer):
    """Layer3 only (stride 16, 2 x 1024 channels)."""
    name = 'deep_resnet_imagenet_layer3'
    network = 'resnet_imagenet_layer3'


class ResNetImageNetLayer4(_ResNetImageNetLayer):
    """Layer4 only (stride 32, 2 x 2048 channels)."""
    name = 'deep_resnet_imagenet_layer4'
    network = 'resnet_imagenet_layer4'


class UNet(_DeepFeatures):
    """Last decoder layer (16 channels) of a small supervised 3D U-Net (MONAI DynUNet), trained with labels.

    The U-Net uses labels, so every subject gets its features from an out-of-fold model that never saw it:
    a training subject from the U-Net trained on the other 4 CV folds, a test subject from the U-Net trained on
    all 20 training subjects (scripts/train_unet_features.py). For the pipeline the group is therefore not fold
    dependent. Limitation: the CV results are slightly optimistic, because the U-Nets that made the features of
    the random forest's training subjects saw the labels of the validation fold. The test results are clean.

    Not valid for stacking (kept to document this): the 16 hidden channels mean something different in every
    U-Net, so the random forest is trained on channels of some models and applied to those of another one.
    Use ``deep_unet_prob`` instead.
    """
    name = 'deep_unet'
    network = 'unet'


class UNetSingle(_DeepFeatures):
    """Last decoder layer (16 channels) of ONE U-Net, trained on all 20 training subjects, for every subject.

    One model for all subjects, so the channels mean the same everywhere (unlike :class:`UNet`). The U-Net saw
    the labels of the training subjects, so their features are a bit better than those of unseen subjects (Dice
    0.88 vs 0.85, mostly in the small structures). A cross-validation on these features would leak the labels of
    the validation fold, so the group is used with ``pipeline.py --final-test`` only.
    """
    name = 'deep_unet_single'
    network = 'unet_single'
    final_test_only = True  # pipeline.py refuses a cross-validation with this group


class UNetSingleLow(_DeepFeatures):
    """Experiment C (a): the 16 :class:`UNetSingle` maps at the autoencoder's resolution.

    Each map is averaged over a 5 x 5 x 5 box and kept at every 4th voxel (stride 4 in all axes, as the
    autoencoder bottleneck), then upsampled linearly like the autoencoder. Only the resolution changes, so this
    tests whether the U-Net features win because of their full resolution. Final test only, as UNetSingle.
    """
    name = 'deep_unet_single_low'
    network = 'unet_single_low'
    final_test_only = True


class AutoEncoderFull(_DeepFeatures):
    """Experiment C (b): the last hidden decoder layer of the autoencoder (16 channels, full resolution).

    Same autoencoder as :class:`AutoEncoder` (no labels, trained to rebuild the image), but the layer has the
    resolution of the U-Net features. Tests whether the autoencoder loses only because of its low resolution.
    """
    name = 'deep_autoencoder_full'
    network = 'autoencoder_full'


class UNetProb(_DeepFeatures):
    """The 6 softmax probabilities of the out-of-fold U-Nets (background + 5 tissues); see :class:`UNet`.

    Unlike the hidden channels, the probabilities mean the same in every U-Net, so this is the valid stacking
    variant (as in auto-context: the random forest gets the first model's tissue probabilities as features).
    """
    name = 'deep_unet_prob'
    network = 'unet_prob'
    defaults = {'n_components': 6}
    LABELS = ('background', 'white_matter', 'grey_matter', 'hippocampus', 'amygdala', 'thalamus')

    def compute_for_subject(self, images, subject_dir):
        maps = super().compute_for_subject(images, subject_dir)
        return {f'p_{label}': value for label, value in zip(self.LABELS, maps.values())}
