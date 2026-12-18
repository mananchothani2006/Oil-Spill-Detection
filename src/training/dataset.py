import os
import json
import torch
import cv2
import numpy as np
from PIL import Image
from skimage.io import imread
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

from logger_utils import load_dict_from_json


class M4DSAROilSpillDataset(Dataset):
    def __init__(
        self,
        dir_data,
        list_images,
        which_set="train",
        file_stats_json="image_stats.json",
    ):
        self.dir_data = dir_data
        self.which_set = which_set
        self.file_stats_json = file_stats_json
        try:
            self.dict_stats = load_dict_from_json(self.file_stats_json)
        except:
            dir_json = os.path.dirname(os.path.realpath(__file__))
            self.dict_stats = load_dict_from_json(
                os.path.join(dir_json, self.file_stats_json)
            )
        self._dir_images = os.path.join(self.dir_data, "images")
        self._dir_labels = os.path.join(self.dir_data, "labels_1D")

        self._list_images = sorted(list_images)
        self._list_labels = [f.replace(".jpg", ".png") for f in self._list_images]

        self._image_transform = transforms.Compose(
            [
                transforms.ToPILImage(),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[
                        self.dict_stats["mean"],
                        self.dict_stats["mean"],
                        self.dict_stats["mean"],
                    ],
                    std=[
                        self.dict_stats["std"],
                        self.dict_stats["std"],
                        self.dict_stats["std"],
                    ],
                ),
            ]
        )

        # FIXED: Split augmentations into Geometry (applied to both) and Color (applied to image only)
        if self.which_set == "train":
            # Applied to the stacked 4-channel tensor
            self._geometry_transform = transforms.Compose(
                [
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomVerticalFlip(p=0.5),
                    transforms.RandomRotation(degrees=15),
                    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
                ]
            )
            
            # Applied ONLY to the 3-channel RGB image tensor
            self._color_transform = transforms.ColorJitter(brightness=0.2, contrast=0.2)
        else:
            self._geometry_transform = None
            self._color_transform = None

    def __len__(self):
        return len(self._list_images)

    def __getitem__(self, idx):
        file_image = os.path.join(self._dir_images, self._list_images[idx])
        file_label = os.path.join(self._dir_labels, self._list_labels[idx])

        image = imread(file_image)
        label = imread(file_label)

        # ==========================================
        # 1. SHAPE SANITIZATION
        # ==========================================
        # Drop alpha channel if RGBA
        if len(image.shape) == 3 and image.shape[2] == 4:
            image = image[:, :, :3]
        # Convert Grayscale to RGB
        elif len(image.shape) == 2:
            image = np.stack((image,)*3, axis=-1)
            
        # Force label to 2D (Drop RGB color channels if they exist)
        if len(label.shape) == 3:
            label = label[:, :, 0]
        # ==========================================

        # Target size (384x384)
        target_size = (512, 512)
        
        # Resize image smoothly
        image = cv2.resize(image, target_size, interpolation=cv2.INTER_LINEAR)
        # CRITICAL: Resize labels using NEAREST to preserve index integers
        label = cv2.resize(label, target_size, interpolation=cv2.INTER_NEAREST)

        if self.which_set == "train" and self._geometry_transform is not None:
            image_tensor = torch.from_numpy(image)
            label_tensor = torch.from_numpy(label)
            label_tensor = torch.unsqueeze(label_tensor, dim=-1)
            
            # 1. Stack and apply GEOMETRY transforms
            stacked = torch.cat([image_tensor, label_tensor], dim=-1)
            stacked = torch.permute(stacked, [2, 0, 1]) # [C, H, W]
            stacked_transformed = self._geometry_transform(stacked)
            
            # Unstack
            stacked_arr = stacked_transformed.numpy()
            stacked_arr = np.transpose(stacked_arr, (1, 2, 0)) # [H, W, C]
            
            # Re-split image and label
            image = stacked_arr[:, :, :-1].astype(np.uint8)
            label = stacked_arr[:, :, -1].astype(np.uint8)

            # 2. Apply COLOR transforms ONLY to the image
            # ColorJitter expects a PIL Image or a [C, H, W] tensor
            image_tensor_for_color = transforms.ToTensor()(image) # converts to [C, H, W] and normalizes to 0-1
            image_tensor_colored = self._color_transform(image_tensor_for_color)
            
            # Convert back to numpy array in [H, W, C] format, scaled back to 0-255 for the final transform pipeline
            image = (image_tensor_colored.permute(1, 2, 0).numpy() * 255).astype(np.uint8)

        image = self._image_transform(image)
        return image, label


def get_dataloaders_for_training(
    dir_dataset, batch_size, random_state=None, num_workers=4
):
    list_images = sorted(
        [
            f
            for f in os.listdir(os.path.join(dir_dataset, "train", "images"))
            if f.endswith(".jpg")
        ]
    )
    list_train_images, list_valid_images = train_test_split(
        list_images,
        test_size=0.05,
        shuffle=True,
        random_state=random_state,
    )
    print("dataset information")
    print(f"number of train samples: {len(list_train_images)}")
    print(f"number of validation samples: {len(list_valid_images)}")

    train_dataset = M4DSAROilSpillDataset(
        os.path.join(dir_dataset, "train"), list_train_images, which_set="train"
    )
    
    train_dataset_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, drop_last=True
    )

    valid_dataset = M4DSAROilSpillDataset(
        os.path.join(dir_dataset, "train"), list_valid_images, which_set="valid"
    )
    valid_dataset_loader = DataLoader(
        valid_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    return train_dataset_loader, valid_dataset_loader


def get_dataloader_for_inference(dir_dataset, batch_size=1, num_workers=4):
    list_inference_images = sorted(
        [
            f
            for f in os.listdir(os.path.join(dir_dataset, "test", "images"))
            if f.endswith(".jpg")
        ]
    )

    inference_dataset = M4DSAROilSpillDataset(
        os.path.join(dir_dataset, "test"), list_inference_images, which_set="test"
    )
    inference_dataset_loader = DataLoader(
        inference_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    return inference_dataset_loader, list_inference_images