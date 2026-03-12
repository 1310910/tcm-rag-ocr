import os
import matplotlib.pyplot as plt

def batch_process_images(image_dir, gt_json_path, output_dir):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Load ground truth mask
    gt_mask = load_ground_truth_from_json(gt_json_path, (1024, 1024))  # Ensure this matches the size of your images

    iou_scores = []
    dice_scores = []

    for file_name in os.listdir(image_dir):
        if file_name.lower().endswith(('.png', '.jpg', '.bmp')):
            file_path = os.path.join(image_dir, file_name)
            img_np = io.imread(file_path)
            if len(img_np.shape) == 2:
                img_np = np.repeat(img_np[:, :, None], 3, axis=-1)

            H, W, _ = img_np.shape
            img_1024 = transform.resize(img_np, (1024, 1024), order=3, preserve_range=True, anti_aliasing=True).astype(np.uint8)
            img_1024 = (img_1024 - img_1024.min()) / np.clip(img_1024.max() - img_1024.min(), a_min=1e-8, a_max=None)
            img_1024_tensor = torch.tensor(img_1024).float().permute(2, 0, 1).unsqueeze(0).to(device)

            embedding = medsam_model.image_encoder(img_1024_tensor)

            # Define a region of interest (ROI) for your segmentation or use full image
            box_np = np.array([[0, 0, W, H]])  # full image
            box_1024 = box_np / np.array([W, H, W, H]) * 1024
            sam_mask = medsam_inference(medsam_model, embedding, box_1024, H, W)

            pred_mask = sam_mask
            pred_mask = pred_mask > 0

            # Compute metrics
            iou_score = compute_iou(pred_mask, gt_mask)
            dice_score = compute_dice(pred_mask, gt_mask)
            iou_scores.append(iou_score)
            dice_scores.append(dice_score)

            # Save mask
            output_mask_path = os.path.join(output_dir, file_name.replace('.jpg', '_mask.png').replace('.png', '_mask.png').replace('.bmp', '_mask.png'))
            io.imsave(output_mask_path, (pred_mask * 255).astype(np.uint8))  # Save binary mask

    # Compute mIoU and mDice
    mIoU = np.mean(iou_scores)
    mDice = np.mean(dice_scores)

    print(f"Mean IoU: {mIoU:.4f}")
    print(f"Mean Dice Score: {mDice:.4f}")

    # Plot IoU and Dice scores
    plt.figure()
    plt.plot(iou_scores, label='IoU')
    plt.plot(dice_scores, label='Dice')
    plt.xlabel('Image Index')
    plt.ylabel('Score')
    plt.title('IoU and Dice Scores')
    plt.legend()
    plt.savefig(os.path.join(output_dir, 'metrics_plot.png'))
    plt.show()

# Usage example
batch_process_images('path_to_images', 'D:/LM/FGLM/RRight.json', 'path_to_output_masks')
