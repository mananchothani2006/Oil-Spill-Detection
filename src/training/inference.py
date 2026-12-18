import os
import sys
import torch
import warnings
import numpy as np
from skimage.io import imsave
import torch.nn.functional as F
import argparse

from metrics import *
from seg_models import *
from dataset import get_dataloader_for_inference

def create_directory(dir_path):
    if not os.path.isdir(dir_path):
        os.makedirs(dir_path)
        print(f"Created directory: {dir_path}")

def inference_loop(
    dataset_loader,
    list_images,
    model,
    dir_labels,
    dir_masks,
    num_classes,
    device,
    image_format=".png",
):
    model.eval()
    num_batches = len(dataset_loader)
    
    # Initialize trackers
    infer_acc = 0
    global_hist = np.zeros((num_classes, num_classes))

    # Original color mapping
    dict_label_to_color_mapping = {
        0: np.array([0, 0, 0]),       # Sea
        1: np.array([0, 255, 255]),   # Oil
        2: np.array([255, 0, 0]),     # Look-alike
        3: np.array([153, 76, 0]),    # Ship
        4: np.array([0, 153, 0]),     # Land
    }

    print(f"Running inference on {len(list_images)} images...")
    
    with torch.no_grad():
        for cur_file_index, (image, label) in enumerate(dataset_loader):
            image = image.to(device, dtype=torch.float)
            label = label.to(device, dtype=torch.long)

            pred_logits = model(image)
            pred_probs = F.softmax(pred_logits, dim=1)
            pred_label = torch.argmax(pred_probs, dim=1)

            # Metrics
            infer_acc += compute_mean_pixel_acc(label, pred_label)
            
            # --- Global Confusion Matrix Update ---
            lbl_flat = label.cpu().numpy().flatten()
            pr_flat = pred_label.cpu().numpy().flatten()
            mask = (lbl_flat >= 0) & (lbl_flat < num_classes)
            hist = np.bincount(
                num_classes * lbl_flat[mask].astype(int) + pr_flat[mask],
                minlength=num_classes ** 2
            ).reshape(num_classes, num_classes)
            global_hist += hist

            # Prepare for saving
            pred_label_arr = pred_label.squeeze().cpu().numpy().astype(np.uint8)
            
            pred_mask_arr = np.zeros((pred_label_arr.shape[0], pred_label_arr.shape[1], 3), dtype=np.uint8)
            for sem_class, color in dict_label_to_color_mapping.items():
                pred_mask_arr[pred_label_arr == sem_class] = color

            base_name = list_images[cur_file_index].replace(".jpg", image_format)
            file_pred_label = os.path.join(dir_labels, base_name)
            file_pred_mask = os.path.join(dir_masks, base_name)

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                imsave(file_pred_label, pred_label_arr)
                imsave(file_pred_mask, pred_mask_arr)

            if (cur_file_index + 1) % 10 == 0:
                print(f"Processed {cur_file_index + 1}/{len(list_images)}...")

    infer_acc /= num_batches

    # --- Calculate Global Metrics from Confusion Matrix ---
    tp = np.diag(global_hist)
    fp = global_hist.sum(axis=0) - tp
    fn = global_hist.sum(axis=1) - tp

    union = tp + fp + fn
    actual_positives = tp + fn
    denominator_f1 = 2 * tp + fp + fn

    # Safely handle divide-by-zero if a class is entirely missing
    with np.errstate(divide='ignore', invalid='ignore'):
        infer_per_class_IOU = np.where(union == 0, np.nan, tp / union)
        infer_per_class_Recall = np.where(actual_positives == 0, np.nan, tp / actual_positives)
        infer_per_class_F1 = np.where(denominator_f1 == 0, np.nan, (2 * tp) / denominator_f1)

    return infer_acc, infer_per_class_IOU, infer_per_class_F1, infer_per_class_Recall

def run_inference(FLAGS):
    inference_dataset_loader, list_inference_images = get_dataloader_for_inference(
        FLAGS.dir_dataset
    )
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # FIXED: The pipeline is now fully aware of the Plus architecture
    if FLAGS.which_model == "resnet_18_deeplab_v3+":
        model = ResNet18DeepLabV3Plus(num_classes=FLAGS.num_classes, pretrained=False)
    elif FLAGS.which_model == "efficientnet_v2_s_deeplab_v3":
        model = EfficientNetSDeepLabV3(num_classes=FLAGS.num_classes, pretrained=False)
    elif FLAGS.which_model == "efficientnet_v2_s_deeplab_v3_plus":
        model = EfficientNetSDeepLabV3Plus(num_classes=FLAGS.num_classes, pretrained=False)
    else:
        print(f"Model {FLAGS.which_model} not supported in inference script yet.")
        sys.exit(0)

    print(f"Loading weights from: {FLAGS.file_model_weights}")
    model.load_state_dict(torch.load(FLAGS.file_model_weights, map_location=device))
    model.to(device)

    dir_labels = os.path.join(FLAGS.dir_out, "labels")
    dir_masks = os.path.join(FLAGS.dir_out, "masks")
    create_directory(dir_labels)
    create_directory(dir_masks)

    infer_acc, infer_per_class_IOU, infer_per_class_F1, infer_per_class_Recall = inference_loop(
        inference_dataset_loader,
        list_inference_images,
        model,
        dir_labels,
        dir_masks,
        FLAGS.num_classes,
        device,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mIOU = np.nanmean(infer_per_class_IOU)
        mF1 = np.nanmean(infer_per_class_F1)
        mRecall = np.nanmean(infer_per_class_Recall)

    # Print Dashboard
    print("\n==================================================")
    print("Inference Test Set Metrics")
    print(f"Accuracy         : {infer_acc * 100:.3f} %")
    print(f"Mean IOU         : {mIOU * 100:.3f} %")
    print(f"Mean F1          : {mF1 * 100:.3f} %")
    print(f"Mean Recall      : {mRecall * 100:.3f} %")
    print("--------------------------------------------------")
    print(f"Per-Class IOU    : {np.round(infer_per_class_IOU * 100, 2)}")
    print(f"Per-Class F1     : {np.round(infer_per_class_F1 * 100, 2)}")
    print(f"Per-Class Recall : {np.round(infer_per_class_Recall * 100, 2)}")
    print("==================================================\n")

def main():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--dir_dataset", default="./dataset", type=str)
    parser.add_argument("--num_classes", default=5, type=int)
    parser.add_argument("--which_model", default="efficientnet_v2_s_deeplab_v3", type=str)
    parser.add_argument("--file_model_weights", default="./best_model.pt", type=str)
    parser.add_argument("--dir_out", default="./predictions", type=str) 
    parser.add_argument("--pretrained", default=0, type=int)

    FLAGS, _ = parser.parse_known_args()
    run_inference(FLAGS)

if __name__ == "__main__":
    main()