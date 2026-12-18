import os
import sys
import time
import math
import argparse
import datetime
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

from metrics import *
from seg_models import *
from dataset import get_dataloaders_for_training
from logger_utils import CSVWriter, write_dict_to_json

from torch.optim.lr_scheduler import _LRScheduler
from torch.cuda.amp import autocast, GradScaler
import os
import ssl
ssl._create_default_https_context = ssl._create_unverified_context

class PolynomialLR(_LRScheduler):
    def __init__(self, optimizer, max_epochs, power=0.9, last_epoch=-1, min_lr=1e-6):
        self.power = power
        self.max_epochs = max_epochs
        self.min_lr = min_lr
        super(PolynomialLR, self).__init__(optimizer, last_epoch)

    def get_lr(self):
        return [
            max(
                base_lr * (1 - self.last_epoch / self.max_epochs) ** self.power,
                self.min_lr,
            )
            for base_lr in self.base_lrs
        ]

# --- CUSTOM LOSS FUNCTIONS ---

class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, logits, true_labels):
        probs = F.softmax(logits, dim=1)
        num_classes = probs.shape[1]
        true_one_hot = F.one_hot(true_labels, num_classes).permute(0, 3, 1, 2).float()
        
        intersection = torch.sum(probs * true_one_hot, dim=(0, 2, 3))
        cardinality = torch.sum(probs + true_one_hot, dim=(0, 2, 3))
        
        dice_score = (2. * intersection + self.smooth) / (cardinality + self.smooth)
        return 1. - torch.mean(dice_score)

class FocalTverskyLoss(nn.Module):
    def __init__(self, alpha=0.7, beta=0.3, gamma=0.75, smooth=1e-6):
        super(FocalTverskyLoss, self).__init__()
        self.alpha = alpha 
        self.beta = beta   
        self.gamma = gamma
        self.smooth = smooth

    def forward(self, logits, true_labels):
        probs = F.softmax(logits, dim=1)
        num_classes = probs.shape[1]
        true_one_hot = F.one_hot(true_labels, num_classes).permute(0, 3, 1, 2).float()

        tp = torch.sum(probs * true_one_hot, dim=(0, 2, 3))
        fp = torch.sum(probs * (1 - true_one_hot), dim=(0, 2, 3))
        fn = torch.sum((1 - probs) * true_one_hot, dim=(0, 2, 3))

        tversky_index = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        return torch.mean(torch.pow((1 - tversky_index), self.gamma))

class BoundaryLoss(nn.Module):
    def __init__(self):
        super(BoundaryLoss, self).__init__()

    def forward(self, logits, true_labels):
        probs = F.softmax(logits, dim=1)
        num_classes = probs.shape[1]
        true_one_hot = F.one_hot(true_labels, num_classes).permute(0, 3, 1, 2).float()
        
        gt_dil = F.max_pool2d(true_one_hot, kernel_size=3, stride=1, padding=1)
        gt_ero = -F.max_pool2d(-true_one_hot, kernel_size=3, stride=1, padding=1)
        gt_boundary = gt_dil - gt_ero
        
        pred_dil = F.max_pool2d(probs, kernel_size=3, stride=1, padding=1)
        pred_ero = -F.max_pool2d(-probs, kernel_size=3, stride=1, padding=1)
        pred_boundary = pred_dil - pred_ero
        
        return F.mse_loss(pred_boundary, gt_boundary)

class ProfessorLoss(nn.Module):
    def __init__(self):
        super(ProfessorLoss, self).__init__()
        self.dice = DiceLoss()
        self.focal_tversky = FocalTverskyLoss(alpha=0.7, beta=0.3, gamma=0.75)
        self.boundary = BoundaryLoss()

    def forward(self, logits, targets):
        l_dice = self.dice(logits, targets)
        l_ft = self.focal_tversky(logits, targets)
        l_bound = self.boundary(logits, targets)
        return (0.5 * l_dice) + (0.3 * l_ft) + (0.2 * l_bound)

# --- UPDATED LOOPS ---

def validation_loop(dataset_loader, model, criterion, device):
    model.eval()
    num_batches = len(dataset_loader)
    valid_loss, valid_acc = 0, 0

    all_class_iou = []
    all_class_f1 = []
    all_class_recall = []

    with torch.no_grad():
        for image, label in dataset_loader:
            image = image.to(device, dtype=torch.float)
            label = label.to(device, dtype=torch.long)

            pred_logits = model(image)
            valid_loss += criterion(pred_logits, label)

            pred_probs = F.softmax(pred_logits, dim=1)
            pred_label = torch.argmax(pred_probs, dim=1)

            valid_acc += compute_mean_pixel_acc(label, pred_label)
            
            all_class_iou.append(compute_class_IOU(label, pred_label))
            all_class_f1.append(compute_class_F1(label, pred_label))
            all_class_recall.append(compute_class_Recall(label, pred_label))

    valid_loss /= num_batches
    valid_acc /= num_batches

    mean_class_iou = np.nanmean(np.array(all_class_iou), axis=0)
    mean_class_f1 = np.nanmean(np.array(all_class_f1), axis=0)
    mean_class_recall = np.nanmean(np.array(all_class_recall), axis=0)

    mIOU = np.nanmean(mean_class_iou)
    mF1 = np.nanmean(mean_class_f1)
    mRecall = np.nanmean(mean_class_recall)

    return valid_loss, valid_acc, mIOU, mean_class_iou, mF1, mean_class_f1, mRecall, mean_class_recall

def train_loop(dataset_loader, model, criterion, optimizer, device, accumulation_steps=1):
    model.train()
    num_batches = len(dataset_loader)
    train_loss = 0
    optimizer.zero_grad()
    
    scaler = GradScaler()

    for i, (image, label) in enumerate(dataset_loader):
        image = image.to(device, dtype=torch.float)
        label = label.to(device, dtype=torch.long)

        with autocast():
            pred_logits = model(image)
            # Divide loss by accumulation_steps to normalize gradients
            loss = criterion(pred_logits, label) / accumulation_steps
            
        scaler.scale(loss).backward()

        # Step optimizer only when accumulation target is reached, or at the last batch
        if (i + 1) % accumulation_steps == 0 or (i + 1) == num_batches:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        # Re-multiply to log the true loss value per batch
        train_loss += (loss.item() * accumulation_steps)

    return train_loss / num_batches

def batch_train(FLAGS):
    dir_path = os.path.join(FLAGS.dir_model, FLAGS.which_model)
    if not os.path.isdir(dir_path):
        os.makedirs(dir_path)
        print(f"created directory : {dir_path}")
    
    csv_writer = CSVWriter(
        file_name=os.path.join(dir_path, f"train_metrics_{FLAGS.loss_type}.csv"),
        column_names=["epoch", "train_loss", "valid_loss", "valid_acc", "valid_IOU", "valid_F1", "valid_Recall"],
    )

    os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_dataset_loader, valid_dataset_loader = get_dataloaders_for_training(
        FLAGS.dir_dataset, FLAGS.batch_size, random_state=FLAGS.random_state
    )

    # --- MODEL SELECTION ---
    if FLAGS.which_model == "resnet_18_deeplab_v3+":
        oil_spill_seg_model = ResNet18DeepLabV3Plus(num_classes=FLAGS.num_classes, pretrained=bool(FLAGS.pretrained))
    elif FLAGS.which_model == "resnet_34_deeplab_v3+":
        oil_spill_seg_model = ResNet34DeepLabV3Plus(num_classes=FLAGS.num_classes, pretrained=bool(FLAGS.pretrained))
    elif FLAGS.which_model == "resnet_50_deeplab_v3+":
        oil_spill_seg_model = ResNet50DeepLabV3Plus(num_classes=FLAGS.num_classes, pretrained=bool(FLAGS.pretrained))
    elif FLAGS.which_model == "resnet_101_deeplab_v3+":
        oil_spill_seg_model = ResNet101DeepLabV3Plus(num_classes=FLAGS.num_classes, pretrained=bool(FLAGS.pretrained))
    elif FLAGS.which_model == "efficientnet_v2_s_deeplab_v3":
        oil_spill_seg_model = EfficientNetSDeepLabV3(num_classes=FLAGS.num_classes, pretrained=bool(FLAGS.pretrained))
    elif FLAGS.which_model == "efficientnet_v2_s_deeplab_v3_plus":
        oil_spill_seg_model = EfficientNetSDeepLabV3Plus(num_classes=FLAGS.num_classes, pretrained=bool(FLAGS.pretrained))
    elif FLAGS.which_model == "efficientnet_v2_m_deeplab_v3":
        oil_spill_seg_model = EfficientNetMDeepLabV3(num_classes=FLAGS.num_classes, pretrained=bool(FLAGS.pretrained))
    elif FLAGS.which_model == "efficientnet_v2_l_deeplab_v3":
        oil_spill_seg_model = EfficientNetLDeepLabV3(num_classes=FLAGS.num_classes, pretrained=bool(FLAGS.pretrained))
    else:
        print("model not yet implemented, so exiting")
        sys.exit(0)
        
    oil_spill_seg_model.to(device)

    # --- OPTIMIZER ---
    optimizer = torch.optim.AdamW(
        oil_spill_seg_model.parameters(), 
        lr=1e-4, 
        weight_decay=1e-4
    )

    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=1e-6
    )

    class_weights = torch.tensor([0.1, 2.0, 2.0, 10.0, 1.0], dtype=torch.float).to(device)
    dice_fn = DiceLoss()
    
    if FLAGS.loss_type == "focal_dice":
        criterion = ProfessorLoss()
        print("\nUsing Loss: Professor's Custom Loss (Focal Tversky + Dice + Boundary)\n")
    elif FLAGS.loss_type == "wce_dice":
        wce_fn = nn.CrossEntropyLoss(weight=class_weights)
        criterion = lambda logits, labels: wce_fn(logits, labels) + dice_fn(logits, labels)
        print("\nUsing Loss: Weighted Cross Entropy + Dice Loss\n")
    else:
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        print("\nUsing Loss: Weighted Cross Entropy\n")

    best_mIOU = 0.0

    # Add print statement to confirm accumulation is active
    print(f"Training with Batch Size: {FLAGS.batch_size}, Accumulation Steps: {FLAGS.accumulation_steps}")
    print(f"Effective Global Batch Size: {FLAGS.batch_size * FLAGS.accumulation_steps}\n")

    for epoch in range(1, FLAGS.num_epochs + 1):
        t_1 = time.time()
        
        # Pass the argparse flag directly into the train loop
        train_loss = train_loop(
            train_dataset_loader, 
            oil_spill_seg_model, 
            criterion, 
            optimizer, 
            device, 
            accumulation_steps=FLAGS.accumulation_steps
        )
        t_2 = time.time()
        
        print("-" * 100)
        print(f"Epoch : {epoch}/{FLAGS.num_epochs}, time: {(t_2-t_1):.2f} sec., train loss: {train_loss:.5f}")
        
        valid_loss, valid_acc, mIOU, class_iou, mF1, class_f1, mRecall, class_recall = validation_loop(
            valid_dataset_loader, oil_spill_seg_model, criterion, device
        )
        
        print(f"Valid Loss: {valid_loss:.5f} | Acc: {valid_acc:.5f}")
        print(f"Mean IOU: {mIOU:.5f}    | Mean F1: {mF1:.5f}    | Mean Recall: {mRecall:.5f}")
        print(f"Per-Class IOU    : {np.round(class_iou * 100, 2)}")
        print(f"Per-Class F1     : {np.round(class_f1 * 100, 2)}")
        print(f"Per-Class Recall : {np.round(class_recall * 100, 2)}")
        
        csv_writer.write_row([
            epoch, 
            round(train_loss, 5), 
            round(valid_loss.item(), 5), 
            round(valid_acc, 5), 
            round(mIOU, 5), 
            round(mF1, 5),
            round(mRecall, 5)
        ])
        
        if mIOU > best_mIOU:
            best_mIOU = mIOU
            torch.save(oil_spill_seg_model.state_dict(), os.path.join(dir_path, f"best_model_{FLAGS.loss_type}.pt"))
            print(f"*** New best model saved! (mIOU: {mIOU:.5f}) ***")

        lr_scheduler.step()
            
    print("Training complete!!!!")
    csv_writer.close()
    return

def main():
    dir_dataset = (
        "/home/manan/Projects/testing/deep-encoder-decoder/HTSM_Oil_Spill_Segmentation/dataset"
    )
    learning_rate = 1e-2
    weight_decay = 1e-4
    which_optimizer = "sgd"
    num_epochs = 50
    batch_size = 2
    num_classes = 5
    which_model = "efficientnet_v2_s_deeplab_v3"
    dir_model = os.getcwd()
    list_model_choices = [
        "resnet_18_deeplab_v3+",
        "resnet_34_deeplab_v3+",
        "resnet_50_deeplab_v3+",
        "resnet_101_deeplab_v3+",
        "efficientnet_v2_s_deeplab_v3_plus",
        "efficientnet_v2_m_deeplab_v3",
        "efficientnet_v2_l_deeplab_v3",
    ]

    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument("--dir_dataset", default=dir_dataset, type=str, help="full directory path to the dataset")
    parser.add_argument("--pretrained", default=1, type=int, choices=[0, 1], help="use pretrained encoder (1:True, 0:False)")
    parser.add_argument("--random_state", default=3, type=int, help="random state to be used to split dataset into train and validation sets")
    parser.add_argument("--which_optimizer", default=which_optimizer, type=str, choices=["sgd", "adamw"], help="optimizer to be used for learning")
    parser.add_argument("--learning_rate", default=learning_rate, type=float, help="learning rate (1e-4 for AdamW and 1e-2 for SGD)")
    parser.add_argument("--weight_decay", default=weight_decay, type=float, help="weight decay")
    parser.add_argument("--num_epochs", default=num_epochs, type=int, help="number of epochs to train")
    
    # Updated Base Batch Size
    parser.add_argument("--batch_size", default=batch_size, type=int, help="number of physical samples in a single GPU pass")
    
    # NEW ARGUMENT: Accumulation Steps
    parser.add_argument("--accumulation_steps", default=1, type=int, help="number of steps to accumulate gradients before stepping the optimizer")

    parser.add_argument("--num_classes", default=num_classes, type=int, help="number of semantic classes in the dataset")
    parser.add_argument("--which_model", default=which_model, type=str, choices=list_model_choices, help="which model to train")
    parser.add_argument("--dir_model", default=dir_model, type=str, help="base directory where to save the directory with trained checkpoint model files")
    parser.add_argument("--loss_type", default="wce_dice", type=str, choices=["wce_dice", "focal_dice", "wce"], help="Which loss function combination to use")
    
    FLAGS, unparsed = parser.parse_known_args()
    batch_train(FLAGS)
    return

if __name__ == "__main__":
    main()