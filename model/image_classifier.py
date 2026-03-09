import torch
from torchvision import models, transforms

with open('data/imagenet1000_clsidx_to_labels.txt') as f:
    labels = [line for line in f.readlines()]

class ImageClassifier:
    def __init__(self):
        self.vit = models.vit_b_16(weights = 'DEFAULT') 
        self.preprocess = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean = [0.485, 0.456, 0.406],
                std = [0.229, 0.224, 0.225]
            )
        ])
        self.labels = labels
    
    def predict(self, image, top_k=5):
        image_t = self.preprocess(image)
        batch = torch.unsqueeze(image_t, dim=0)
        logits = self.vit(batch)[0]
        proba = torch.nn.functional.softmax(logits, dim=0) * 100
        proba_sorted, indices = torch.sort(proba, descending=True)
        predictions = []
        for i in range(top_k):
            predictions.append([labels[indices[i]], proba_sorted[i].item()])
        return predictions
        
        
        