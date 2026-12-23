import time
import cv2
import torch
import torch.nn as nn
from torchvision import models, transforms
from torchvision.ops import roi_pool, nms
from PIL import Image

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

weights = models.ResNet18_Weights.DEFAULT
full_model = models.resnet18(weights=weights).to(device)
full_model.eval()

class_names = weights.meta["categories"]
backbone = nn.Sequential(*list(full_model.children())[:-2]).to(device)
fc_head = full_model.fc.to(device)


class SimpleRPN(nn.Module):
    def __init__(self, in_channels=512, num_anchors=9):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, 512, kernel_size=3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.cls_logits = nn.Conv2d(512, num_anchors, kernel_size=1)
        self.bbox_pred = nn.Conv2d(512, num_anchors * 4, kernel_size=1)

    def forward(self, feature_map):
        t = self.relu(self.conv(feature_map))
        objectness = self.cls_logits(t)
        bbox_deltas = self.bbox_pred(t)
        return objectness, bbox_deltas


def generate_anchors(feat_h, feat_w, stride=32, sizes=(64, 128, 256), ratios=(0.5, 1.0, 2.0)):
    base_anchors = []
    for s in sizes:
        for r in ratios:
            w = s * (r ** 0.5)
            h = s / (r ** 0.5)
            base_anchors.append([-w / 2, -h / 2, w / 2, h / 2])
    base_anchors = torch.tensor(base_anchors, dtype=torch.float32, device=device)

    shift_x = (torch.arange(feat_w, device=device) + 0.5) * stride
    shift_y = (torch.arange(feat_h, device=device) + 0.5) * stride
    shift_y, shift_x = torch.meshgrid(shift_y, shift_x, indexing="ij")
    shifts = torch.stack((shift_x, shift_y, shift_x, shift_y), dim=-1).reshape(-1, 4)

    anchors = (shifts[:, None, :] + base_anchors[None, :, :]).reshape(-1, 4)
    return anchors


def apply_deltas_to_anchors(anchors, deltas):
    w = anchors[:, 2] - anchors[:, 0]
    h = anchors[:, 3] - anchors[:, 1]
    cx = anchors[:, 0] + 0.5 * w
    cy = anchors[:, 1] + 0.5 * h

    dx, dy, dw, dh = deltas[:, 0], deltas[:, 1], deltas[:, 2], deltas[:, 3]
    pred_cx = cx + dx * w
    pred_cy = cy + dy * h
    pred_w = w * torch.exp(torch.clamp(dw, max=4.0))
    pred_h = h * torch.exp(torch.clamp(dh, max=4.0))

    x1 = pred_cx - 0.5 * pred_w
    y1 = pred_cy - 0.5 * pred_h
    x2 = pred_cx + 0.5 * pred_w
    y2 = pred_cy + 0.5 * pred_h
    return torch.stack((x1, y1, x2, y2), dim=-1)


rpn = SimpleRPN(in_channels=512, num_anchors=9).to(device)
rpn.eval()

img_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def run_faster_rcnn(image_path, rpn_top_k=10, threshold=0.3, nms_threshold=0.3):
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Не вдалося відкрити файл: {image_path}")

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h_img, w_img = img_rgb.shape[:2]

    input_tensor = img_transform(Image.fromarray(img_rgb)).unsqueeze(0).to(device)

    t0 = time.perf_counter()
    with torch.no_grad():
        feature_map = backbone(input_tensor)
        _, _, feat_h, feat_w = feature_map.shape

        objectness, bbox_deltas = rpn(feature_map)
        obj_scores = torch.sigmoid(objectness.permute(0, 2, 3, 1).reshape(-1))
        deltas = bbox_deltas.permute(0, 2, 3, 1).reshape(-1, 4)

        anchors = generate_anchors(feat_h, feat_w, stride=32)
        proposals = apply_deltas_to_anchors(anchors, deltas)

        proposals[:, 0::2].clamp_(0, w_img)
        proposals[:, 1::2].clamp_(0, h_img)

        keep = nms(proposals, obj_scores, iou_threshold=0.7)[:rpn_top_k]
        proposals = proposals[keep]

        batch_indices = torch.zeros((proposals.shape[0], 1), device=device)
        rois = torch.cat([batch_indices, proposals], dim=1)

        spatial_scale = feat_w / w_img
        pooled = roi_pool(feature_map, rois, output_size=(1, 1), spatial_scale=spatial_scale)
        features = pooled.flatten(1)

        logits = fc_head(features)
        probs = torch.softmax(logits, dim=1)
        max_probs, preds = torch.max(probs, dim=1)

    t_total = time.perf_counter() - t0
    print(f"Faster R-CNN: {t_total:.3f}s")

    boxes, scores, class_ids = [], [], []
    for box, prob, cls_id in zip(proposals.cpu().numpy(), max_probs.cpu().numpy(), preds.cpu().numpy()):
        if prob >= threshold:
            x1, y1, x2, y2 = box
            boxes.append([int(x1), int(y1), int(x2 - x1), int(y2 - y1)])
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
            cv2.putText(result_img, label, (x, max(y - 10, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    return result_img


if __name__ == "__main__":
    out = run_faster_rcnn("ImgForTest/img1.jpg", rpn_top_k=10, threshold=0.3, nms_threshold=0.3)
    cv2.imshow("Faster R-CNN Result", out)
    cv2.waitKey(0)
    cv2.destroyAllWindows()