import argparse

parser = argparse.ArgumentParser(description="HyperSpectral Image Reconstruction Toolbox")


# Hardware specifications
parser.add_argument("--gpu_id", type=str, default='0')

# Data specifications
parser.add_argument('--data_root', type=str, default='../../datasets/', help='dataset directory')


# Saving specifications
parser.add_argument('--outf', type=str, default='./results/BiSRNet/', help='saving_path')

# Model specifications
parser.add_argument('--method', type=str, default='bisrnet', help='method name')
parser.add_argument('--pretrained_model_path', type=str, default='model_zoo/Simu_models/bisrnet.pth', help='pretrained model directory')
parser.add_argument("--input_setting", default='H', metavar='MODE',
                    help='BiSCI simulation supports H (default) and HM')
parser.add_argument("--input_mask", default='Mask', metavar='MASK',
                    help='Use Mask (default) or None to zero the mask input channels')

opt = parser.parse_args()
if opt.input_mask == 'None':
    opt.input_mask = None

opt.mask_path = f"{opt.data_root}/TSA_simu_data/"
opt.test_path = f"{opt.data_root}/TSA_simu_data/Truth/"
