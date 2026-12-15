import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


def make_head(dim=512, out=256):
    return torch.nn.Sequential(torch.nn.Linear(dim, dim), torch.nn.ReLU(), torch.nn.Linear(dim, out))


class Embedder:
    def __init__(self, device, model_id="openai/clip-vit-base-patch32", head=None):
        self.device = device
        self.processor = CLIPProcessor.from_pretrained(model_id)
        self.model = CLIPModel.from_pretrained(model_id).to(device)
        self.head = None
        if head:
            # basketball head
            self.head = make_head().to(device)
            self.head.load_state_dict(torch.load(head, map_location=device))
            self.head.eval()

    @torch.no_grad()
    def features(self, frame, boxes):
        h, w = frame.shape[:2]
        crops = []
        for x1, y1, x2, y2 in boxes:
            # clip to frame, at least 1 px
            x1, y1 = min(max(int(x1), 0), w - 1), min(max(int(y1), 0), h - 1)
            x2, y2 = max(min(int(x2), w), x1 + 1), max(min(int(y2), h), y1 + 1)
            crops.append(Image.fromarray(frame[y1:y2, x1:x2]))
        inputs = self.processor(images=crops, return_tensors="pt").to(self.device)
        feat = self.model.get_image_features(**inputs)
        if not torch.is_tensor(feat):
            feat = feat.pooler_output
        return feat

    @torch.no_grad()
    def __call__(self, frame, box):
        feat = self.features(frame, [box])
        if self.head is not None:
            feat = self.head(feat)
        return torch.nn.functional.normalize(feat, dim=-1)[0].cpu()
