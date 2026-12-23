from unittest import result

import cv2
import numpy as np
import torch
from networkx.algorithms.shortest_paths import weighted
from torchvision import models, transforms
from PIL import Image


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
weights = models.ResNet18_Weights.DEFAULT
model = models.resnet18(weights=weights).to(device)
model.eval()

class_names = weights.meta["categories"]
preproces = weights.transforms()

def get_region_propasal(img, max_proposal = 200):
    ss = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
    ss.setBaseImage(img)
    ss.switchToSelectiveSearchFast()
    rects = ss.process()

    rects = rects[:max_proposal]
    return rects[:max_proposal]


def run_rcnn(image_path, threshold=0.5, nms_treshold=0.3, max_proposal=20):
    img = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h_img, w_img = img_rgb.shape[:2]

    rects = get_region_propasal(img_rgb, max_proposal)

    valid_rects = []
    crops = []

    for (x,y,w,h) in rects:
        if w<30 or h<30 or w>w_img*0.95 or h>h_img*0.95:
            continue

        crop = img_rgb[y:y+h, x:x+w]
        crop_pil = Image.fromarray(crop)
        crops.append(preproces(crop_pil))
        valid_rects.append([x,y,w,h])

        img = cv2.rectangle(img,(x,y),(x+w,y+h),(0,0,0),2)

    if not crops:
        print("no valid rect")
        return img_rgb

    batch_size = 32
    boxes, scores, class_id = [], [], []

    with torch.no_grad():
        for i in range(0, len(crops), batch_size):
            batch_tensor = torch.stack(crops[i:i+batch_size]).to(device)
            logits = model(batch_tensor)
            probs = torch.softmax(logits, dim=1)
            max_probs, preds = torch.max(probs, 1)

            for j, (prob, cls_id) in enumerate(zip(max_probs.cpu().numpy(), preds.cpu().numpy())):
                if prob >= threshold:
                    x,y,w,h = valid_rects[i+j]
                    boxes.append([x,y,w,h])
                    scores.append(prob)
                    class_id.append(cls_id)

            if not boxes:
                print("Nothing is found higher than threshold")
                return img_rgb

            indices = cv2.dnn.NMSBoxes(boxes, scores, threshold, nms_treshold)
            result_img = img.copy()
            if len(indices)>0:
                for id in indices.flatten():
                    x,y,w,h = boxes[id]
                    label = f"{class_names[class_id[id]]}: {scores[id]:.2f}"
                    cv2.rectangle(result_img,(x,y),(x+w,y+h),(0,255,0),2)
                    cv2.putText(result_img, label, (x, max(y - 10, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            return result_img



if __name__ == "__main__":
    out = run_rcnn("test1.png", threshold=0.5, nms_treshold=0.3)
    cv2.imshow("R_CNN Result", out)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

