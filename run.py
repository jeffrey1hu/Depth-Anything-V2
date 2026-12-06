import argparse
import cv2
import glob
import matplotlib
import numpy as np
import os
import torch
from PIL import Image, ImageDraw, ImageFont

from depth_anything_v2.dpt import DepthAnythingV2
from depth_anything_v2.util.device import resolve_device


def _fit_title_font(draw, text, max_width, initial_size):
    from matplotlib import font_manager

    font_path = font_manager.findfont(font_manager.FontProperties(family='DejaVu Sans', weight='bold'))
    size = max(14, initial_size)
    while size > 14:
        font = ImageFont.truetype(font_path, size)
        box = draw.textbbox((0, 0), text, font=font)
        if box[2] - box[0] <= max_width:
            return font
        size -= 2
    return ImageFont.truetype(font_path, size)


def _add_title_bar(original, depth, gap, device_name):
    width = original.shape[1] + gap + depth.shape[1]
    bar_height = max(56, min(84, width // 32))
    title_bar = np.full((bar_height, width, 3), 245, dtype=np.uint8)
    separator = np.full((original.shape[0], gap, 3), 255, dtype=np.uint8)
    combined = cv2.vconcat([title_bar, cv2.hconcat([original, separator, depth])])

    image = Image.fromarray(cv2.cvtColor(combined, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    titles = [
        ('Original', 0, original.shape[1]),
        (f'Depth Anything V2 · {device_name}', original.shape[1] + gap, depth.shape[1]),
    ]
    for text, x_offset, panel_width in titles:
        font = _fit_title_font(draw, text, int(panel_width * 0.9), int(bar_height * 0.5))
        box = draw.textbbox((0, 0), text, font=font)
        text_width, text_height = box[2] - box[0], box[3] - box[1]
        x = x_offset + (panel_width - text_width) / 2 - box[0]
        y = (bar_height - text_height) / 2 - box[1]
        draw.text((x, y), text, font=font, fill=(25, 25, 25))

    draw.line([(0, bar_height - 1), (width - 1, bar_height - 1)], fill=(190, 190, 190), width=1)
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Depth Anything V2')
    
    parser.add_argument('--img-path', type=str)
    parser.add_argument('--input-size', type=int, default=518)
    parser.add_argument('--outdir', type=str, default='./vis_depth')
    parser.add_argument('--device', type=str, default=None, help='device override, e.g. musa, cuda, mps, or cpu')
    
    parser.add_argument('--encoder', type=str, default='vitl', choices=['vits', 'vitb', 'vitl', 'vitg'])
    
    parser.add_argument('--pred-only', dest='pred_only', action='store_true', help='only display the prediction')
    parser.add_argument('--grayscale', dest='grayscale', action='store_true', help='do not apply colorful palette')
    
    args = parser.parse_args()
    
    DEVICE = resolve_device(args.device)
    
    model_configs = {
        'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
        'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
        'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
        'vitg': {'encoder': 'vitg', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]}
    }
    
    depth_anything = DepthAnythingV2(**model_configs[args.encoder])
    depth_anything.load_state_dict(torch.load(f'checkpoints/depth_anything_v2_{args.encoder}.pth', map_location='cpu'))
    depth_anything = depth_anything.to(DEVICE).eval()
    
    if os.path.isfile(args.img_path):
        if args.img_path.endswith('txt'):
            with open(args.img_path, 'r') as f:
                filenames = f.read().splitlines()
        else:
            filenames = [args.img_path]
    else:
        filenames = glob.glob(os.path.join(args.img_path, '**/*'), recursive=True)
    
    os.makedirs(args.outdir, exist_ok=True)
    
    cmap = matplotlib.colormaps.get_cmap('Spectral_r')
    
    for k, filename in enumerate(filenames):
        print(f'Progress {k+1}/{len(filenames)}: {filename}')
        
        raw_image = cv2.imread(filename)
        
        depth = depth_anything.infer_image(raw_image, args.input_size)
        
        depth = (depth - depth.min()) / (depth.max() - depth.min()) * 255.0
        depth = depth.astype(np.uint8)
        
        if args.grayscale:
            depth = np.repeat(depth[..., np.newaxis], 3, axis=-1)
        else:
            depth = (cmap(depth)[:, :, :3] * 255)[:, :, ::-1].astype(np.uint8)
        
        if args.pred_only:
            cv2.imwrite(os.path.join(args.outdir, os.path.splitext(os.path.basename(filename))[0] + '.png'), depth)
        else:
            combined_result = _add_title_bar(raw_image, depth, 50, DEVICE.type.upper())
            
            cv2.imwrite(os.path.join(args.outdir, os.path.splitext(os.path.basename(filename))[0] + '.png'), combined_result)
