from torch import nn
from ops.basic_ops import ConsensusModule
from ops.transforms import *
from torchvision.transforms import Compose
from torch.nn.init import normal_, constant_
import torchvision
import numpy as np


class TSN(nn.Module):
    def __init__(self,
                 num_class,
                 num_segments,
                 modality,
                 base_model='resnet101',
                 new_length=None,
                 consensus_type='avg',
                 before_softmax=True,
                 dropout=0.8,
                 img_feature_dim=256,
                 crop_num=1,
                 partial_bn=True,
                 print_spec=True,
                 pretrain='imagenet',
                 tam=False,
                 fc_lr5=False,
                 non_local=False,
                 tsm=False):  # <-- Añadido soporte para TSM
        super(TSN, self).__init__()
        self.modality = modality
        self.num_segments = num_segments
        self.reshape = True
        self.before_softmax = before_softmax
        self.dropout = dropout
        self.crop_num = crop_num
        self.consensus_type = consensus_type
        self.img_feature_dim = img_feature_dim
        self.pretrain = pretrain

        self.tam = tam
        self.tsm = tsm  # <-- Nuevo atributo
        self.base_model_name = base_model
        self.fc_lr5 = fc_lr5
        self.non_local = non_local

        self.is_shift = False
        self.shift_place = 'blockres'
        self.shift_div = 8

        if not before_softmax and consensus_type != 'avg':
            raise ValueError("Only avg consensus can be used after Softmax")

        self.new_length = 1 if modality == "RGB" else 5 if new_length is None else new_length

        if print_spec:
            print((f"""
                   Initializing TSN with base model: {base_model}.
                   TSN Configurations:
                   input_modality:     {self.modality}
                   num_segments:       {self.num_segments}
                   new_length:         {self.new_length}
                   consensus_module:   {consensus_type}
                   dropout_ratio:      {self.dropout}
                   img_feature_dim:    {self.img_feature_dim}
                   """))

        self._prepare_base_model(base_model)
        feature_dim = self._prepare_tsn(num_class)

        if self.modality == 'Flow':
            print("Converting the ImageNet model to a flow init model")
            self.base_model = self._construct_flow_model(self.base_model)
            print("Done. Flow model ready...")
        elif self.modality == 'RGBDiff':
            print("Converting the ImageNet model to RGB+Diff init model")
            self.base_model = self._construct_diff_model(self.base_model)
            print("Done. RGBDiff model ready.")

        self.consensus = ConsensusModule(consensus_type)

        if not self.before_softmax:
            self.softmax = nn.Softmax()

        self._enable_pbn = partial_bn
        if partial_bn:
            self.partialBN(True)

    def _prepare_base_model(self, base_model):
        print('=> base model: {}'.format(base_model))

        if base_model == 'BNInception':
            from archs.bn_inception import bninception
            self.base_model = bninception(pretrained=self.pretrain)
            self.input_size = self.base_model.input_size
            self.input_mean = self.base_model.mean
            self.input_std = self.base_model.std
            self.base_model.last_layer_name = 'fc'

            if self.is_shift:
                print('Adding temporal shift...')
                self.base_model.build_temporal_ops(
                    self.num_segments,
                    is_temporal_shift=self.shift_place,
                    shift_div=self.shift_div)

            if self.modality == 'Flow':
                self.input_mean = [128]
            elif self.modality == 'RGBDiff':
                self.input_mean = self.input_mean * (1 + self.new_length)

        elif 'resnet' in base_model:
            self.base_model = getattr(torchvision.models, base_model)(pretrained=True)
            self.base_model.last_layer_name = 'fc'
            self.input_size = 224
            self.input_mean = [0.485, 0.456, 0.406]
            self.input_std = [0.229, 0.224, 0.225]

            if self.tam:
                print('Adding temporal adaptive module...')
                from ops.temporal_module import make_temporal_modeling
                make_temporal_modeling(self.base_model,
                                       self.num_segments,
                                       t_kernel_size=3,
                                       t_stride=1,
                                       t_padding=1)

            if self.tsm:
                print('Adding temporal shift module (TSM)...')
                from ops.temporal_shift import make_temporal_shift
                make_temporal_shift(self.base_model, self.num_segments)

            if self.non_local:
                print('Adding non-local module...')
                from ops.non_local import make_non_local
                make_non_local(self.base_model, self.num_segments)
        else:
            raise ValueError('Unknown base model: {}'.format(base_model))

    def _prepare_tsn(self, num_class):
        feature_dim = getattr(self.base_model, self.base_model.last_layer_name).in_features
        if self.dropout == 0:
            setattr(self.base_model, self.base_model.last_layer_name, nn.Linear(feature_dim, num_class))
            self.new_fc = None
        else:
            setattr(self.base_model, self.base_model.last_layer_name, nn.Dropout(p=self.dropout))
            self.new_fc = nn.Linear(feature_dim, num_class)

        std = 0.001
        if self.new_fc is None:
            normal_(getattr(self.base_model, self.base_model.last_layer_name).weight, 0, std)
            constant_(getattr(self.base_model, self.base_model.last_layer_name).bias, 0)
        else:
            if hasattr(self.new_fc, 'weight'):
                normal_(self.new_fc.weight, 0, std)
                constant_(self.new_fc.bias, 0)
        return feature_dim

    def partialBN(self, enable):
        self._enable_pbn = enable

    def forward(self, input, no_reshape=False):
        if not no_reshape:
            sample_len = (3 if self.modality == "RGB" else 2) * self.new_length

            if self.modality == 'RGBDiff':
                sample_len = 3 * self.new_length
                input = self._get_diff(input)

            base_out = self.base_model(input.view((-1, sample_len) + input.size()[-2:]))
        else:
            base_out = self.base_model(input)

        if self.dropout > 0:
            base_out = self.new_fc(base_out)

        if not self.before_softmax:
            base_out = self.softmax(base_out)

        base_out = base_out.view((-1, self.num_segments) + base_out.size()[1:])
        output = self.consensus(base_out)
        return output.squeeze(1)

    def _get_diff(self, input, keep_rgb=False):
        input_c = 3 if self.modality in ["RGB", "RGBDiff"] else 2
        input_view = input.view((-1, self.num_segments, self.new_length + 1, input_c) + input.size()[2:])
        if keep_rgb:
            new_data = input_view.clone()
        else:
            new_data = input_view[:, :, 1:, :, :, :].clone()

        for x in reversed(list(range(1, self.new_length + 1))):
            if keep_rgb:
                new_data[:, :, x, :, :, :] = input_view[:, :, x, :, :, :] - input_view[:, :, x - 1, :, :, :]
            else:
                new_data[:, :, x - 1, :, :, :] = input_view[:, :, x, :, :, :] - input_view[:, :, x - 1, :, :, :]

        return new_data

    def get_augmentation(self, flip=True, dataset='something'):
        if self.modality == 'RGB':
            if flip:
                return torchvision.transforms.Compose([
                    GroupMultiScaleCrop(224, [1, .875, .75, .66]),
                    GroupRandomHorizontalFlip(is_flow=False)
                ])
            else:
                return torchvision.transforms.Compose([
                    GroupMultiScaleCrop(224, [1, .875, .75, .66])
                ])
        elif self.modality == 'Flow':
            if flip:
                return torchvision.transforms.Compose([
                    GroupMultiScaleCrop(224, [1, .875, .75]),
                    GroupRandomHorizontalFlip(is_flow=True)
                ])
            else:
                return torchvision.transforms.Compose([
                    GroupMultiScaleCrop(224, [1, .875, .75])
                ])
        elif self.modality == 'RGBDiff':
            return torchvision.transforms.Compose([
                GroupMultiScaleCrop(224, [1, .875, .75]),
                GroupRandomHorizontalFlip()
            ])
