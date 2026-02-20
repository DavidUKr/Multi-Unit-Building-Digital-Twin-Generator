import mtfsm_att as model
import torch
import torch.nn.functional as F
from torchvision import transforms
from torchmetrics import JaccardIndex
from scipy import ndimage
from acw_loss import ACW_loss
import os, re
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from networkx.readwrite import json_graph
import json

from dataset import FloorplanDataset
import graph as g


net = model.get_model()
net.eval()

test_epoch=10
test_image=21
models_folder=False

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

if models_folder:
    net_checkpoint = torch.load(f'../models/mtfsm_wd_10s.pth', map_location=device)
    # net.load_state_dict(net_checkpoint)
    net.load_state_dict(net_checkpoint['model_state_dict'])
else:
    net_checkpoint = torch.load(f'checkpoints/trained_model_ep{test_epoch}.pth', map_location=device)
    net.load_state_dict(net_checkpoint['model_state_dict'])

net.eval()

transform=transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    #for resnet pretrained
])

def find_png_by_index(search_dir, index= 14):
    
    number = str(index)
    pattern = rf'r_{number}_([0-9a-f]{{40}})\.png'
    
    if not os.path.exists(search_dir):
        print(f"Directory '{search_dir}' not found.")
        return None
    
    for filename in os.listdir(search_dir):
        match = re.match(pattern, filename)
        if match:
            filename = f"r_{number}_{match.group(1)}.png"
            path = os.path.join(search_dir, filename)
            
            # Check if original file exists in floorplans/
            if os.path.exists(path):
                try:
                    img = Image.open(path)
                    return path
                except Exception as e:
                    print(f"Error displaying image: {e}")
                    return path
            else:
                print(f"Original file {filename} not found in '{search_dir}'.")
                return None
    
    print(f"No resized PNG file found for number {number} in '{search_dir}'.")
    return None



def test():
    input_image_path=find_png_by_index('../train_data/mufp_10/val/JPEGImages', index=test_image)
    gt_path=find_png_by_index('../train_data/mufp_10/val/SegmentationClass', index=test_image)

    input_image = Image.open(input_image_path).convert('RGB')
    input_image = transform(input_image)
    input_image = input_image.unsqueeze(0)  # Shape: (1, 3, 1024, 1024)

    gt_image = Image.open(gt_path).convert('RGB')
    train_dataset= FloorplanDataset(dataset_dir="../train_data/mufp_10")
    gt_np= train_dataset.split_rgb_mask_per_class(gt_image)

    with torch.no_grad():
        wall_pred, room_pred, graph, room_loss = net(input_image)

    wall_mask = torch.argmax(wall_pred, dim=1).squeeze(0)  # Shape: (1024, 1024)
    room_mask = torch.argmax(room_pred, dim=1).squeeze(0)

    combined_mask=room_mask.clone()
    wall_filtered_mask=room_mask.clone()
    #shift room class values
    non_zero_px=(combined_mask !=0)
    combined_mask[non_zero_px]+=3
    

    for i in range(1,4): # without 0 - background
        wall_class_pixels= (wall_mask == i)
        combined_mask[wall_class_pixels]=i
        #filter out only walls
        if i==1:
            wall_filtered_mask[wall_class_pixels]=0

    sep_masks=F.one_hot(combined_mask, num_classes=10)
    sep_masks=sep_masks.permute(2,0,1)
    

    print("Values")
    print("wall", np.unique(wall_mask))
    print("room", np.unique(room_mask))
    print("combined", np.unique(combined_mask))

    fig, axes = plt.subplots(2, 3, figsize=(21, 14))
    axes=axes.flatten()
    show_image = input_image.permute(0, 2, 3, 1).squeeze(0).cpu().numpy()  # Shape: (1024, 1024, 3)
    show_image=show_image* np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
    axes[0].imshow(show_image)
    axes[0].set_title('Input Image')
    axes[0].axis('off')

    axes[1].imshow(wall_mask.cpu().numpy(), cmap='jet', vmin=0, vmax=3)  # Specify vmin/vmax for clarity
    axes[1].set_title('Structural Elements (Wall Mask)')
    axes[1].axis('off')

    axes[2].imshow(wall_filtered_mask.cpu().numpy(), cmap='jet')
    axes[2].set_title('Functional Spaces (Room Mask)')
    axes[2].axis('off')

    axes[3].imshow(combined_mask.cpu().numpy(), cmap='jet')
    axes[3].set_title('Connnection Graph')
    axes[3].axis('off')
    #draw graph on top
    g.draw(axes[4], wall_filtered_mask, sep_masks[2], axes[3], include_doors=False) #only doors from sep_masks

    axes[4].imshow(combined_mask.cpu().numpy(), cmap='jet')  # Specify vmin/vmax for 7 classes
    axes[4].set_title('Combined Mask')
    axes[4].axis('off')

    axes[5].imshow(gt_np, cmap='jet') 
    axes[5].set_title('Ground Truth')
    axes[5].axis('off')
    
    plt.tight_layout()
    plt.savefig('output/pred.png', format='png', dpi=300, bbox_inches='tight')
    plt.show()

    # fig, axes = plt.subplots(2, 3, figsize=(21, 14))
    # axes=axes.flatten()
    # show_image = input_image.permute(0, 2, 3, 1).squeeze(0).cpu().numpy()  # Shape: (1024, 1024, 3)
    # show_image=show_image* np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
    # axes[0].imshow(show_image)
    # axes[0].set_title('Input Image')
    # axes[0].axis('off')

    # axes[1].imshow(wall_mask.cpu().numpy(), cmap='jet', vmin=0, vmax=3)  # Specify vmin/vmax for clarity
    # axes[1].set_title('Structural Elements (Wall Mask)')
    # axes[1].axis('off')

    # axes[2].imshow(room_mask.cpu().numpy(), cmap='jet', vmin=0, vmax=6)  # Specify vmin/vmax for 7 classes
    # axes[2].set_title('Functional Spaces (Room Mask)')
    # axes[2].axis('off')

    # axes[3].imshow(wall_filtered_mask.cpu().numpy(), cmap='jet') 
    # axes[3].set_title('Connnection Graph')
    # axes[3].axis('off')
    # #draw graph on top
    # g.draw(axes[4], wall_filtered_mask, sep_masks[2], axes[1]) #only doors from sep_masks

    # axes[4].imshow(combined_mask.cpu().numpy(), cmap='jet')  # Specify vmin/vmax for 7 classes
    # axes[4].set_title('Combined Mask')
    # axes[4].axis('off')

    # axes[5].imshow(gt_np, cmap='jet') 
    # axes[5].set_title('Ground Truth')
    # axes[5].axis('off')
    
    # plt.tight_layout()
    # plt.savefig('output/pred.png', format='png', dpi=300, bbox_inches='tight')
    # plt.show()

    # fig, axes = plt.subplots(2,5, figsize=(20, 10))
    # axes=axes.flatten()

    # classes=['background', 'wall', 'doorway', 'window', 
    #          'appartment_unit', 'hallway', 'elevator', 
    #          'stairwell', 'public_amenity', 'balcony']

    # for i in range(10):
    #     axes[i].imshow(sep_masks[i], cmap='jet')
    #     axes[i].set_title(f'{classes[i]}')
    #     axes[i].axis('off')
    
    # plt.tight_layout()
    # plt.show()

if __name__ == '__main__':
    test()
