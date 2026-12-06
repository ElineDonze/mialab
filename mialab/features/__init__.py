"""Feature groups: one file per group, switched on and off in the experiment config.

How to add a new feature group (see CONTRIBUTING.md for the full rules):

1. Create a new file in this folder, e.g. ``texture.py``, with a subclass of :class:`FeatureGroup`.
2. Give it a unique ``name``, the ``defaults`` of its parameters, and implement :meth:`FeatureGroup.compute`.
3. Add the class to ``GROUPS`` at the bottom of this file.
4. Switch it on in a config file: ``[features] texture = true``, and change parameters in
   ``[feature_params.texture]``.

Every group returns one scalar image per feature. The images are in atlas space (all subjects are registered to
the MNI atlas), so every voxel of every subject has the same size and position.
"""
import typing as t

import numpy as np
import SimpleITK as sitk


class FeatureGroup:
    """Base class of a feature group.

    Attributes:
        name (str): The unique name of the group, used in the config file and in the feature names.
        defaults (dict): The default value of every parameter of the group.
        enabled_by_default (bool): Whether the group is switched on when the config does not mention it.
        fold_dependent (bool): True if the group learns something from the training subjects (for example a
            probabilistic atlas built from their labels). Such a group is fitted again in every cross-validation
            fold, on the training subjects of that fold only, so no information of the validation subjects leaks
            into the features.
        version (int): Increase this number when you change the computation of a group. The cached features of the
            old version are then not used any more.
    """

    name = ''
    defaults = {}
    enabled_by_default = False
    fold_dependent = False
    version = 1

    def __init__(self, **params):
        unknown = set(params) - set(self.defaults)
        if unknown:
            raise KeyError(f'Unknown parameter(s) {sorted(unknown)} for feature group "{self.name}". '
                           f'Valid parameters: {sorted(self.defaults)}')
        self.params = {**self.defaults, **params}

    def fit(self, train_ids: t.List[str], context: 'FitContext'):
        """Learns from the training subjects. Only called if ``fold_dependent`` is True.

        The pipeline calls ``fit`` once for the validation (or test) subjects, with all training subjects of the
        fold, and once for every training subject, with the other training subjects only (leave-one-out). So no
        subject ever gets features from something that was learned from its own labels.

        Args:
            train_ids (list of str): The ids of the subjects to learn from.
            context (FitContext): Gives access to the pre-processed images of these subjects, including labels.
        """
        raise NotImplementedError(f'Feature group "{self.name}" is fold dependent but has no fit method')

    def compute(self, images: t.Dict[str, sitk.Image]) -> t.Dict[str, t.Union[sitk.Image, np.ndarray]]:
        """Computes the features of one subject.

        Args:
            images (dict): The pre-processed images of the subject: 'T1w', 'T2w' and 'BrainMask'. The labels
                ('GroundTruth') are never passed, so a feature can not use them by accident.

        Returns:
            dict: One entry per feature, in a fixed order: the feature name and a scalar image (or a numpy array
                with the shape of ``sitk.GetArrayFromImage`` of the input images).
        """
        raise NotImplementedError

    def compute_for_subject(self, images: t.Dict[str, sitk.Image],
                            subject_dir: str) -> t.Dict[str, t.Union[sitk.Image, np.ndarray]]:
        """Computes the features of one subject; called by the feature cache.

        Most groups only need the images and use :meth:`compute`. Groups that load features computed elsewhere
        (e.g. the deep features, see deep.py) override this method to read them from the subject's cache folder.
        """
        return self.compute(images)


class FitContext:
    """Gives a fold-dependent feature group access to the pre-processed images of the training subjects.

    Images are kept in memory after the first use, because leave-one-out fitting reads them many times.
    """

    def __init__(self, load_image: t.Callable[[str, str], sitk.Image]):
        self._load_image = load_image
        self._memory = {}

    def image(self, subject_id: str, name: str) -> sitk.Image:
        """Returns one pre-processed image of a training subject: 'T1w', 'T2w', 'BrainMask' or 'GroundTruth'."""
        key = (subject_id, name)
        if key not in self._memory:
            self._memory[key] = self._load_image(subject_id, name)
        return self._memory[key]


# The groups are imported here, after FeatureGroup is defined, because they subclass it.
from mialab.features import baseline, deep, glcm, gradient_multiscale, intensity_smoothed, offset, spatial, texture  # noqa: E402,E501

#: All feature groups, in the order of their columns in the feature matrix.
GROUPS = {group.name: group for group in [
    baseline.Coordinates,             # 3 features (baseline)
    baseline.Intensity,               # 2 features (baseline)
    baseline.GradientIntensity,       # 2 features (baseline)
    intensity_smoothed.IntensitySmoothed,      # 6 features
    gradient_multiscale.GradientMultiscale,    # 8 features
    texture.Texture,                  # 32 features
    spatial.Spatial,                  # 6 features, fitted inside each fold
    glcm.Glcm,                        # 20 features (GLCM texture, PyRadiomics definitions)
    deep.ResNetImageNet,              # 16 features, pretrained 2D network (natural photos)
    deep.RadImageNet,                 # 16 features, pretrained 2D network (radiology images)
    deep.MedicalNet,                  # 16 features, pretrained 3D network (medical volumes)
    deep.ResNetImageNet25D,           # 16 features each: 2.5D variants of the two 2D networks
    deep.RadImageNet25D,
    deep.ResNetImageNet3Planes,
    deep.RadImageNet3Planes,
    deep.AutoEncoder,                 # 16 features, 3D autoencoder trained on the training subjects
    deep.UNet,                        # 16 features, supervised 3D U-Net hidden layer (not valid for stacking)
    deep.UNetProb,                    # 6 features, its tissue probabilities (out-of-fold models)
    deep.UNetSingle,                  # 16 features, hidden layer of one U-Net on all training subjects (test only)
    deep.ResNetImageNetLayer1,        # 16 features each: one ImageNet ResNet-50 layer (layer comparison)
    deep.ResNetImageNetLayer2,
    deep.ResNetImageNetLayer3,
    deep.ResNetImageNetLayer4,
    deep.UNetSingleLow,               # experiment C: unet_single at the autoencoder's stride 4 (test only)
    deep.AutoEncoderFull,             # experiment C: last hidden decoder layer of the autoencoder, full resolution
    offset.OffsetIntensity,           # 64 features (32 random offsets on T1w and T2w)
    offset.OffsetAtlas,               # 40 features (atlas at 8 random offsets), fitted inside each fold
]}


def create(name: str, params: dict = None) -> FeatureGroup:
    """Creates the feature group with the given name and parameters."""
    if name not in GROUPS:
        raise KeyError(f'Unknown feature group "{name}". Valid groups: {", ".join(GROUPS)}')
    return GROUPS[name](**(params or {}))
