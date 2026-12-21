import argparse

parser = argparse.ArgumentParser(description="HyperSpectral Image Reconstruction Toolbox")


# Hardware specifications
parser.add_argument("--gpu_id", type=str, default='0')

# Data specificationsd
parser.add_argument('--data_root', type=str, default='../../datasets/', help='dataset directory')

# Saving specifications
parser.add_argument('--outf', type=str, default='./exp/bisrnet/', help='saving_path')

# Model specifications
parser.add_argument('--method', type=str, default='bisrnet', help='method name')
parser.add_argument('--pretrained_model_path', type=str, default=None, help='pretrained model directory')
parser.add_argument("--input_setting", default='H', metavar='MODE',
                    help='BiSCI simulation supports H (default) and HM')
parser.add_argument("--input_mask", default='Mask', metavar='MASK',
                    help='Use Mask (default) or None to zero the mask input channels')

# Training specifications
# parser.add_argument('--batch_size', type=int, default=5, help='the number of HSIs per batch')
parser.add_argument('--batch_size', type=int, default=2, help='the number of HSIs per batch')  #dehaust
parser.add_argument("--max_epoch", type=int, default=300, help='total epoch')
parser.add_argument("--scheduler", choices=('MultiStepLR', 'CosineAnnealingLR'), default='CosineAnnealingLR')
parser.add_argument("--milestones", type=int, nargs='+', default=[50, 100, 150, 200, 250],
                    help='Epochs for MultiStepLR')
parser.add_argument("--gamma", type=float, default=0.5, help='learning rate decay for MultiStepLR')
parser.add_argument("--epoch_sam_num", type=int, default=5000, help='the number of samples per epoch')
parser.add_argument("--learning_rate", type=float, default=0.0004)
parser.add_argument("--store_psnr", type=float, default=19)

opt = parser.parse_args()
if opt.input_mask == 'None':
    opt.input_mask = None

# dataset
opt.data_path = f"{opt.data_root}/cave_1024_28/"
opt.mask_path = f"{opt.data_root}/TSA_simu_data/"
opt.test_path = f"{opt.data_root}/TSA_simu_data/Truth/"
