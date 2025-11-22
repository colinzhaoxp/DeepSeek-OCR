import os
import torch

import json

from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader


class FormalGeo7K(Dataset):
    def __init__(self, data_dir, transform=None):
        self.data_dir = data_dir
        self.image_dir = os.path.join(data_dir, 'diagrams')
        self.problems_dir = os.path.join(data_dir, 'problems')

        self.transform = transform
        self.problems_files = sorted([f for f in os.listdir(self.problems_dir) if f.endswith('.json')], key=lambda x: int(x.split('.')[0]))
        self.image_files = {os.path.basename(f):f for f in os.listdir(self.image_dir) if f.endswith(('.png', '.jpg', '.jpeg'))}

    def __len__(self):
        return len(self.problems_files)

    def __getitem__(self, idx):
        with open(os.path.join(self.problems_dir, self.problems_files[idx]), 'r') as f:
            problem = json.load(f)

        # 获取problem_img字段
        img_name = problem['problem_img']
        img_path = os.path.join(self.image_dir, img_name)
        
        return problem, img_path
    

class FormalGeo7KImage(FormalGeo7K):
    def __init__(self, data_dir, combined_dir, transform=None):
        super().__init__(data_dir, transform)
        self.combined_dir = combined_dir

        self.combined_files = {os.path.basename(f):f for f in os.listdir(self.combined_dir) if f.endswith(('.png', '.jpg', '.jpeg'))}

    def __getitem__(self, idx):
        problem, ori_img_path = super().__getitem__(idx)
        
        combined_img_name = os.path.basename(ori_img_path)
        combined_img_path = os.path.join(self.combined_dir, combined_img_name)

        return problem, combined_img_path
    

if __name__ == "__main__":
    data_dir = './formalgeo7k_v1'
    transform = transforms.Compose([
        transforms.Resize((640, 640)),
        transforms.ToTensor(),
    ])
    
    # dataset = FormalGeo7K(data_dir, transform=transform)
    # dataloader = DataLoader(dataset, batch_size=4, shuffle=True)

    dataset = FormalGeo7KImage(data_dir, combined_dir='./combined_output', transform=transform)
    
    i = 0
    for problem, img_path in dataset:
        # print(problem)
        print(img_path)

        i += 1
        if i >= 10:
            break