import argparse
import os

parser = argparse.ArgumentParser(description="HyperSpectral Image Reconstruction Toolbox")

# Hardware specifications
parser.add_argument("--gpu_id", type=str, default='0')

# Data specifications
parser.add_argument('--data_root', type=str, default='../../datasets/', help='dataset directory')

parser.add_argument('--data_path_CAVE', default=None, type=str,
                        help='path of data')
parser.add_argument('--data_path_KAIST', default=None, type=str,
                        help='path of data')

parser.add_argument('--mask_path', default=None, type=str,
                    help='path of mask')
# parser.add_argument('--mask_path', default='/home/zyx22/code/DGSMP/Real/Data/mask.mat', type=str,
#                         help='path of mask')
# Saving specifications
parser.add_argument('--outf', type=str, default='./exp/bisrnet/', help='saving_path')

# Model specifications
parser.add_argument('--method', type=str, default='bisrnet', help='method name')
parser.add_argument('--pretrained_model_path', type=str, default=None, help='pretrained model directory')
parser.add_argument("--input_setting", default='H', metavar='MODE',
                    help='Real training supports only H')
parser.add_argument("--input_mask", default='Mask', metavar='MASK',
                    help='Real training supports only Mask for measurement synthesis')


# Training specifications
parser.add_argument("--size", default=96, type=int, help='cropped patch size')
parser.add_argument("--epoch_sam_num", default=20000, type=int, help='total number of trainset')
parser.add_argument("--seed", default=1, type=int, help='Random_seed')
parser.add_argument('--batch_size', type=int, default=8, help='the number of HSIs per batch')
parser.add_argument("--isTrain", type=str.lower, choices=('true', 'false', '1', '0'), default='true',
                    help='Use true for training. Run real/test_code/test.py for inference.')
parser.add_argument("--max_epoch", type=int, default=500, help='total epoch')
parser.add_argument("--scheduler", choices=('MultiStepLR', 'CosineAnnealingLR'), default='CosineAnnealingLR')
parser.add_argument("--milestones", type=int, nargs='+', default=[50, 100, 150, 200, 250],
                    help='Epochs for MultiStepLR')
parser.add_argument("--gamma", type=float, default=0.1, help='learning rate decay for MultiStepLR')
parser.add_argument("--learning_rate", type=float, default=0.0001)

opt = parser.parse_args()
if opt.input_mask == 'None':
    opt.input_mask = None
opt.isTrain = opt.isTrain in ('true', '1')

opt.data_path_CAVE = opt.data_path_CAVE or os.path.join(opt.data_root, 'CAVE_512_28')
opt.data_path_KAIST = opt.data_path_KAIST or os.path.join(opt.data_root, 'KAIST_CVPR2021')
opt.mask_path = opt.mask_path or os.path.join(opt.data_root, 'TSA_real_data', 'mask.mat')
opt.trainset_num = opt.epoch_sam_num // max(1, (opt.size // 96) ** 2)
