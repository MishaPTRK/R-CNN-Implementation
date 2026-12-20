import time
import cv2
import torch
import torch.nn as nn
from torchvision import models, transforms
from torchvision.ops import roi_pool
from PIL import Image

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
weights = models.ResNet18_Weights.DEFAULT
full_model = models.resnet18(weights=weights).to(device)
full_model.eval()

class_names = weights.meta["categories"]

backbone = nn.Sequential(*list(full_model.children())[:-2]).to(device)
fc_head = full_model.fc.to(device)

img_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),])


def get_region_proposals(img_bgr, max_proposals=200):
    ss = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
    ss.setBaseImage(img_bgr)
    ss.switchToSelectiveSearchFast()
    rects = ss.process()
    return rects[:max_proposals]


def run_fast_rcnn(image_path, threshold=0.5, nms_threshold=0.3, max_proposals=200):
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Не вдалося відкрити файл: {image_path}")

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h_img, w_img = img_rgb.shape[:2]

    t0 = time.perf_counter()
    rects = get_region_proposals(img_bgr, max_proposals=max_proposals)
    t_ss = time.perf_counter() - t0

    valid_rects = []
    for (x, y, w, h) in rects:
        if w < 30 or h < 30 or w > w_img * 0.95 or h > h_img * 0.95:
            continue
        valid_rects.append([x, y, w, h])

    if not valid_rects:
        print("Не знайдено валідних регіонів.")
        return img_bgr

    t1 = time.perf_counter()
    input_tensor = img_transform(Image.fromarray(img_rgb)).unsqueeze(0).to(device)

    with torch.no_grad():
        feature_map = backbone(input_tensor)
        rois = torch.tensor([[0, x, y, x + w, y + h] for (x, y, w, h) in valid_rects],dtype=torch.float32,device=device,)

        spatial_scale = feature_map.shape[-1] / w_img

        pooled = roi_pool(feature_map, rois, output_size=(1, 1), spatial_scale=spatial_scale)
        features = pooled.flatten(1)
        logits = fc_head(features)
        probs = torch.softmax(logits, dim=1)
        max_probs, preds = torch.max(probs, dim=1)

    t_cnn = time.perf_counter() - t1
    print(f"Selective Search: {t_ss:.3f}s CNN + RoI Pool + Head: {t_cnn:.3f}s")


    boxes, scores, class_ids = [], [], []
    for (x, y, w, h), prob, cls_id in zip(
        valid_rects, max_probs.cpu().numpy(), preds.cpu().numpy()
    ):
        if prob >= threshold:
            boxes.append([x, y, w, h])
            scores.append(float(prob))
            class_ids.append(int(cls_id))

    if not boxes:
        print("nothing is found higher then threshold.")
        return img_bgr


    indices = cv2.dnn.NMSBoxes(boxes, scores, threshold, nms_threshold)
    result_img = img_bgr.copy()

    if len(indices) > 0:
        for idx in indices.flatten():
            x, y, w, h = boxes[idx]
            label = f"{class_names[class_ids[idx]]}: {scores[idx]:.2f}"
            cv2.rectangle(result_img, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(result_img,label,(x, max(y - 10, 15)),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0, 255, 0),2,)


    return result_img


if __name__ == "__main__":
    out = run_fast_rcnn("ImgForTest/img1.jpg", threshold=0.3, nms_threshold=0.3)
    cv2.imshow("Fast R-CNN Result", out)
    cv2.waitKey(0)
    cv2.destroyAllWindows()